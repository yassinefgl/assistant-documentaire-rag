"""Tests du reranking par cross-encoder (phase 3, étape 5).

Aucun modèle téléchargé : un faux scorer déterministe note les passages
selon leur contenu. On teste la mécanique qui compte pour la brique :
un bon document hors du top-5 hybride peut revenir dans le top-5 final
via les candidats élargis, l'ordre final suit le score cross-encoder
(à égalité, l'ordre hybride), les scores sont réutilisés par le gate de
répondabilité sans deuxième inférence, et les entrées invalides sont
rejetées. Les métriques réelles sont mesurées par scripts/evaluate.py
avec le vrai modèle, dans docs/evaluation.md.
"""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import ask as ask_cli  # noqa: E402
import search as search_cli  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from rag_assistant.api import create_app  # noqa: E402
from rag_assistant.documents import Chunk  # noqa: E402
from rag_assistant.embeddings import HashingEmbedder  # noqa: E402
from rag_assistant.evaluation import EvalCase, evaluate  # noqa: E402
from rag_assistant.generation import answer_question  # noqa: E402
from rag_assistant.index import SearchResult, VectorIndex  # noqa: E402
from rag_assistant.reranking import rerank_results, search_with_reranking  # noqa: E402
from rag_assistant.retrieval import format_results, search_chunks  # noqa: E402


class _FakeScorer:
    """Faux cross-encoder : score selon un mot-clé, appels enregistrés."""

    def __init__(self, keyword="verrouillage", high=5.0, low=-5.0):
        self.keyword = keyword
        self.high = high
        self.low = low
        self.calls = []

    def score(self, question, passages):
        self.calls.append((question, list(passages)))
        return [self.high if self.keyword in p else self.low for p in passages]


def _result(score, source, text):
    return SearchResult(
        chunk=Chunk(source=source, page=1, index=0, text=text), score=score
    )


def _index(texts):
    """Petit index avec la baseline lexicale (aucun modèle)."""
    embedder = HashingEmbedder()
    chunks = [
        Chunk(source=source, page=1, index=0, text=text)
        for source, text in texts
    ]
    index = VectorIndex()
    index.add(chunks, embedder.embed([c.text for c in chunks]))
    return index, embedder


class TestRerankResults(unittest.TestCase):
    def test_promotes_candidate_outside_top5(self):
        # Le cas mesuré : bon document classé 7e par l'hybride, donc hors
        # du top-5 final sans reranking ; parmi 10 candidats, le
        # cross-encoder le fait revenir en tête.
        candidates = [
            _result(0.60 - i * 0.01, f"doc{i}.md", f"Passage voisin {i}.")
            for i in range(6)
        ] + [
            _result(
                0.40,
                "securite.md",
                "Le verrouillage automatique du poste après 10 minutes.",
            )
        ]
        reranked = rerank_results(
            "Verrouillage du poste ?", candidates, _FakeScorer(), k=5
        )
        self.assertEqual(len(reranked), 5)
        self.assertEqual(reranked[0].chunk.source, "securite.md")
        self.assertEqual(reranked[0].rerank_score, 5.0)
        # Les scores d'origine sont conservés (contexte cosinus inchangé).
        self.assertEqual(reranked[0].score, 0.40)

    def test_tie_keeps_hybrid_order(self):
        candidates = [
            _result(0.5, "a.md", "Premier passage."),
            _result(0.4, "b.md", "Deuxième passage."),
            _result(0.3, "c.md", "Troisième passage."),
        ]
        reranked = rerank_results(
            "Question ?", candidates, _FakeScorer(keyword="absent"), k=3
        )
        self.assertEqual(
            [r.chunk.source for r in reranked], ["a.md", "b.md", "c.md"]
        )

    def test_empty_candidates_no_model_call(self):
        scorer = _FakeScorer()
        self.assertEqual(rerank_results("Question ?", [], scorer), [])
        self.assertEqual(scorer.calls, [])

    def test_invalid_inputs_rejected(self):
        candidates = [_result(0.5, "a.md", "Passage.")]
        with self.assertRaises(ValueError):
            rerank_results("  ", candidates, _FakeScorer())
        with self.assertRaises(ValueError):
            rerank_results("Question ?", candidates, _FakeScorer(), k=0)

        class _BrokenScorer:
            def score(self, question, passages):
                return [1.0]  # un score pour deux candidats

        with self.assertRaises(ValueError):
            rerank_results(
                "Question ?",
                candidates + [_result(0.4, "b.md", "Autre.")],
                _BrokenScorer(),
            )

        class _NanScorer:
            def score(self, question, passages):
                return [float("nan")] * len(passages)

        with self.assertRaises(ValueError):
            rerank_results("Question ?", candidates, _NanScorer())

    def test_gate_reuses_rerank_scores_without_second_call(self):
        # Un seul passage du modèle : le gate de répondabilité réutilise
        # les rerank_score au lieu de re-noter les mêmes paires.
        candidates = [
            _result(0.60, "conges.md", "Les congés payés sont de 25 jours."),
            _result(
                0.40,
                "securite.md",
                "Le verrouillage automatique du poste après 10 minutes.",
            ),
        ]
        scorer = _FakeScorer()
        reranked = rerank_results("Verrouillage du poste ?", candidates, scorer)
        self.assertEqual(len(scorer.calls), 1)
        answer = answer_question(
            "Verrouillage du poste ?",
            reranked,
            answerability_scorer=scorer,
            answerability_threshold=0.0,
        )
        self.assertEqual(len(scorer.calls), 1)  # pas de deuxième inférence
        self.assertFalse(answer.refused)
        self.assertEqual(answer.answerability_score, 5.0)
        self.assertIn("verrouillage", answer.text)

    def test_format_results_shows_rerank_score(self):
        reranked = rerank_results(
            "Verrouillage ?",
            [_result(0.4, "securite.md", "Le verrouillage du poste.")],
            _FakeScorer(),
        )
        self.assertIn("reranking 5.000", format_results(reranked))


class TestSearchWithReranking(unittest.TestCase):
    def test_candidate_k_must_cover_k(self):
        index, embedder = _index([("a.md", "Les congés payés.")])
        with self.assertRaises(ValueError):
            search_with_reranking(
                index, embedder, "congés ?", _FakeScorer(), k=5, candidate_k=3
            )

    def test_wider_candidates_then_topk(self):
        # 8 documents : le bon est noyé lexicalement, le faux
        # cross-encoder le remonte depuis les candidats élargis.
        texts = [
            (f"doc{i}.md", f"Procédure interne numéro {i} du bureau.")
            for i in range(7)
        ] + [("securite.md", "Le verrouillage automatique du poste.")]
        index, embedder = _index(texts)
        scorer = _FakeScorer()
        results = search_with_reranking(
            index, embedder, "verrouillage du poste ?", scorer,
            k=5, candidate_k=10,
        )
        self.assertEqual(len(results), 5)
        self.assertEqual(results[0].chunk.source, "securite.md")
        # Le modèle a noté tous les candidats, pas seulement le top-5.
        self.assertEqual(len(scorer.calls[0][1]), 8)


class TestEvaluationApiCliWithReranking(unittest.TestCase):
    def _corpus(self):
        return _index(
            [
                ("conges.md", "Chaque salarié dispose de 25 jours de congés payés par an."),
                ("securite.md", "Le verrouillage automatique du poste après 10 minutes d'inactivité."),
                ("teletravail.md", "Le télétravail est autorisé deux jours par semaine."),
            ]
        )

    def test_evaluate_with_reranking(self):
        index, embedder = self._corpus()
        cases = [
            EvalCase(
                question="Verrouillage du poste après combien de temps ?",
                expected_source="securite.md",
                expected_page=1,
                expected_terms=("10 minutes",),
            ),
            EvalCase(
                question="Combien de jours de congés pour un déménagement ?",
                expected_source=None,
            ),
        ]
        scorer = _FakeScorer()
        metrics, results = evaluate(
            index,
            embedder,
            cases,
            answerability_scorer=scorer,
            answerability_threshold=0.0,
            rerank_scorer=scorer,
            candidate_k=10,
        )
        self.assertEqual(metrics.hit_at_1, 1.0)
        self.assertEqual(results[0].rank, 1)
        self.assertFalse(results[0].refused)
        # Un appel du modèle par question (reranking), gate réutilisé.
        self.assertEqual(len(scorer.calls), 2)

    def test_api_with_reranking_exposes_score(self):
        index, embedder = self._corpus()
        scorer = _FakeScorer()
        client = TestClient(
            create_app(
                index,
                embedder,
                answerability_scorer=scorer,
                answerability_threshold=0.0,
                rerank_scorer=scorer,
                candidate_k=10,
            )
        )
        response = client.post(
            "/ask", json={"question": "Verrouillage du poste ?"}
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertFalse(payload["refused"])
        self.assertEqual(payload["sources"][0]["document"], "securite.md")
        self.assertEqual(payload["sources"][0]["rerank_score"], 5.0)
        self.assertEqual(len(scorer.calls), 1)

    def test_cli_search_and_ask_with_reranking(self):
        index, embedder = self._corpus()
        with tempfile.TemporaryDirectory() as tmp:
            index.save(tmp)
            scorer = _FakeScorer()
            out = io.StringIO()
            with redirect_stdout(out):
                code = search_cli.main(
                    ["--index-dir", tmp, "--rerank", "verrouillage du poste ?"],
                    embedder=embedder,
                    rerank_scorer=scorer,
                )
            self.assertEqual(code, 0)
            self.assertIn("reranking 5.000", out.getvalue())
            self.assertIn("securite.md", out.getvalue().splitlines()[0])

            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = ask_cli.main(
                    [
                        "--index-dir", tmp,
                        "--rerank",
                        "--answerability-threshold", "0",
                        "verrouillage du poste ?",
                    ],
                    embedder=embedder,
                    answerability_scorer=scorer,
                )
            self.assertEqual(code, 0)
            self.assertIn("verrouillage", out.getvalue())
            # search (1 appel) + ask (1 appel, gate réutilisé).
            self.assertEqual(len(scorer.calls), 2)

    def test_without_reranking_unchanged(self):
        # Sans reranking, la recherche hybride ne porte aucun rerank_score.
        index, embedder = self._corpus()
        results = search_chunks(index, embedder, "congés payés ?", k=2)
        self.assertTrue(all(r.rerank_score is None for r in results))


if __name__ == "__main__":
    unittest.main()
