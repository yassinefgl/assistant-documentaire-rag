"""Tests du contrôle de répondabilité par modèle (phase 3, étape 4).

Comme les autres tests, aucun modèle n'est téléchargé : un faux scorer
déterministe note les passages selon leur contenu, ce qui permet de
tester la mécanique du gate (refuser un piège à cosinus élevé, accepter
une vraie question à cosinus bas, repli de contexte, calibration) sans
les 0,57 Go du vrai cross-encoder. Les métriques réelles sont mesurées
par scripts/evaluate.py avec le vrai modèle, dans docs/evaluation.md.
"""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import ask as ask_cli  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from rag_assistant.answerability import (  # noqa: E402
    FastEmbedAnswerabilityScorer,
    decide_answerability,
)
from rag_assistant.api import create_app  # noqa: E402
from rag_assistant.documents import Chunk, Page, chunk_document  # noqa: E402
from rag_assistant.embeddings import HashingEmbedder  # noqa: E402
from rag_assistant.evaluation import (  # noqa: E402
    CaseResult,
    EvalCase,
    calibrate_answerability_threshold,
    replay_answerability,
)
from rag_assistant.generation import Generation, answer_question  # noqa: E402
from rag_assistant.index import SearchResult, VectorIndex  # noqa: E402


def _result(score, source="conges.md", text=None):
    chunk = Chunk(
        source=source,
        page=1,
        index=0,
        text=text
        or "Chaque salarié dispose de 25 jours ouvrés de congés payés par an.",
    )
    return SearchResult(chunk=chunk, score=score)


class _FakeScorer:
    """Faux cross-encoder : score élevé si le passage contient le mot-clé."""

    def __init__(self, keyword="25 jours", high=5.0, low=-5.0):
        self.keyword = keyword
        self.high = high
        self.low = low
        self.calls = []

    def score(self, question, passages):
        self.calls.append((question, list(passages)))
        return [self.high if self.keyword in p else self.low for p in passages]


class _RecordingGenerator:
    def __init__(self):
        self.calls = []

    def generate(self, question, results):
        self.calls.append((question, list(results)))
        return Generation(text="Réponse de test.", used_results=tuple(results))


class TestDecideAnswerability(unittest.TestCase):
    def test_refuses_trap_with_high_cosine(self):
        # Piège proche du sujet : cosinus 0,630 (déménagement, mesuré sur
        # le jeu de test) mais aucun passage ne répond -> refus, là où
        # l'ancien gate cosinus répondait à tort.
        decision = decide_answerability(
            "Combien de jours de congés pour un déménagement ?",
            [_result(0.630), _result(0.40, source="teletravail.md",
                                     text="Le télétravail est autorisé.")],
            _FakeScorer(keyword="déménagement"),
            threshold=0.0,
        )
        self.assertFalse(decision.should_answer)
        self.assertEqual(decision.best_score, -5.0)
        self.assertEqual(decision.best_cosine, 0.630)
        self.assertEqual(decision.kept_results, ())
        self.assertIn("Je ne sais pas", decision.message)

    def test_accepts_valid_question_below_cosine_threshold(self):
        # Vraie question à cosinus 0,327 (parking vélo, refusée à tort par
        # l'ancien gate) : le cross-encoder valide, on répond.
        decision = decide_answerability(
            "Combien de places compte le parking vélo ?",
            [_result(0.327, source="acces-locaux.md",
                     text="Le parking vélo compte 40 places.")],
            _FakeScorer(keyword="parking vélo"),
            threshold=0.0,
        )
        self.assertTrue(decision.should_answer)
        self.assertEqual(decision.best_score, 5.0)
        self.assertEqual(len(decision.kept_results), 1)

    def test_context_fallback_never_zero_passage(self):
        # Gate passé mais aucun passage au cosinus >= 0,20 : le passage au
        # meilleur score cross-encoder devient le contexte, seul.
        weak = _result(0.10, source="a.md", text="Texte sans rapport.")
        answering = _result(0.15, source="b.md",
                            text="Le parking vélo compte 40 places.")
        decision = decide_answerability(
            "Parking vélo ?", [weak, answering],
            _FakeScorer(keyword="parking vélo"), threshold=0.0,
        )
        self.assertTrue(decision.should_answer)
        self.assertEqual(decision.kept_results, (answering,))

    def test_context_unchanged_when_cosine_passages_exist(self):
        # Contexte = passages au cosinus >= 0,20, comme l'ancien gate,
        # même si le meilleur score cross-encoder est ailleurs dans le top-k.
        first = _result(0.50, source="a.md", text="Texte voisin.")
        second = _result(0.25, source="b.md",
                         text="Le parking vélo compte 40 places.")
        dropped = _result(0.10, source="c.md", text="Hors sujet.")
        decision = decide_answerability(
            "Parking vélo ?", [first, second, dropped],
            _FakeScorer(keyword="parking vélo"), threshold=0.0,
        )
        self.assertEqual(decision.kept_results, (first, second))

    def test_no_results_refuses_without_calling_scorer(self):
        scorer = _FakeScorer()
        decision = decide_answerability("Question ?", [], scorer, threshold=0.0)
        self.assertFalse(decision.should_answer)
        self.assertIsNone(decision.best_score)
        self.assertEqual(scorer.calls, [])

    def test_wrong_number_of_scores_is_rejected(self):
        class _BrokenScorer:
            def score(self, question, passages):
                return [1.0]  # un seul score pour deux passages

        with self.assertRaises(ValueError):
            decide_answerability(
                "Question ?", [_result(0.5), _result(0.4)],
                _BrokenScorer(), threshold=0.0,
            )


class TestAnswerQuestionWithScorer(unittest.TestCase):
    def test_trap_refused_without_calling_generator(self):
        generator = _RecordingGenerator()
        answer = answer_question(
            "Combien de jours de congés pour un déménagement ?",
            [_result(0.630)],
            generator=generator,
            answerability_scorer=_FakeScorer(keyword="déménagement"),
            answerability_threshold=0.0,
        )
        self.assertTrue(answer.refused)
        self.assertEqual(answer.citations, ())
        self.assertEqual(answer.kept_results, ())
        self.assertEqual(generator.calls, [])
        # Transparence : score et seuil du gate exposés, cosinus conservé.
        self.assertEqual(answer.answerability_score, -5.0)
        self.assertEqual(answer.answerability_threshold, 0.0)
        self.assertEqual(answer.best_score, 0.630)

    def test_valid_low_cosine_answered_with_citation(self):
        answer = answer_question(
            "Combien de jours de congés payés par an ?",
            [_result(0.30)],  # sous le seuil cosinus 0,36
            answerability_scorer=_FakeScorer(keyword="25 jours"),
            answerability_threshold=0.0,
        )
        self.assertFalse(answer.refused)
        self.assertIn("25 jours ouvrés de congés payés", answer.text)
        self.assertEqual(answer.citations, ("[conges.md, p. 1]",))
        self.assertEqual(answer.answerability_score, 5.0)

    def test_without_scorer_cosine_gate_unchanged(self):
        answer = answer_question(
            "Combien de jours de congés payés par an ?", [_result(0.30)]
        )
        self.assertTrue(answer.refused)  # 0,30 < 0,36, ancien gate
        self.assertIsNone(answer.answerability_score)
        self.assertIsNone(answer.answerability_threshold)


class TestCalibrationAndReplay(unittest.TestCase):
    def _case_result(self, in_corpus, ce_score, answer_ok=True):
        return CaseResult(
            case=EvalCase(
                question="q", expected_source="doc.md" if in_corpus else None
            ),
            best_score=0.5,
            refused=False,
            rank=1 if in_corpus else None,
            answer_ok=answer_ok if in_corpus else None,
            citation_ok=True if in_corpus else None,
            top_source="doc.md",
            answerability_score=ce_score,
        )

    def test_calibration_separates_valid_and_traps(self):
        results = [
            self._case_result(True, 6.0),
            self._case_result(True, 2.0),
            self._case_result(False, -3.0),
            self._case_result(False, -8.0),
        ]
        threshold = calibrate_answerability_threshold(results)
        self.assertGreater(threshold, -3.0)
        self.assertLess(threshold, 2.0)

    def test_replay_at_threshold_without_rescoring(self):
        results = [
            self._case_result(True, 6.0),
            self._case_result(True, -1.0),   # refusée à tort au seuil 0
            self._case_result(False, -3.0),  # piège correctement refusé
            self._case_result(False, 4.0),   # piège répondu à tort
        ]
        metrics, replayed = replay_answerability(results, 0.0)
        self.assertEqual(metrics.false_refusals, 1)
        self.assertEqual(metrics.false_answers, 1)
        self.assertEqual(metrics.answerability_threshold, 0.0)
        # La question valide refusée ne compte plus comme réponse exacte.
        self.assertEqual(metrics.answer_accuracy, 0.5)
        self.assertEqual(
            [r.refused for r in replayed], [False, True, True, False]
        )


class TestFastEmbedScorerLazy(unittest.TestCase):
    def test_construction_does_not_load_model(self):
        scorer = FastEmbedAnswerabilityScorer()
        self.assertIsNone(scorer._model)

    def test_empty_passages_do_not_load_model(self):
        scorer = FastEmbedAnswerabilityScorer()
        self.assertEqual(scorer.score("Question ?", []), [])
        self.assertIsNone(scorer._model)

    def test_cache_dir_from_environment(self):
        with mock.patch.dict(os.environ, {"FASTEMBED_CACHE_PATH": "/app/.model-cache"}):
            scorer = FastEmbedAnswerabilityScorer()
        self.assertEqual(scorer.cache_dir, "/app/.model-cache")
        explicit = FastEmbedAnswerabilityScorer(cache_dir="/ailleurs")
        self.assertEqual(explicit.cache_dir, "/ailleurs")


class TestApiAndCliWithScorer(unittest.TestCase):
    def _index(self):
        chunks = [
            Chunk(
                source="conges.md", page=1, index=0,
                text="Chaque salarié dispose de 25 jours ouvrés de congés "
                "payés par an.",
            ),
            Chunk(
                source="frais.pdf", page=2, index=0,
                text="Les repas d'affaires sont remboursés jusqu'à 30 euros "
                "par personne.",
            ),
        ]
        embedder = HashingEmbedder()
        index = VectorIndex()
        index.add(chunks, embedder.embed([c.text for c in chunks]))
        return index, embedder

    def test_api_refuses_trap_and_exposes_scores(self):
        index, embedder = self._index()
        client = TestClient(
            create_app(
                index, embedder,
                answerability_scorer=_FakeScorer(keyword="déménagement"),
                answerability_threshold=0.0,
            )
        )
        data = client.post(
            "/ask",
            json={"question": "Combien de jours de congés pour un déménagement ?"},
        ).json()
        self.assertTrue(data["refused"])
        self.assertEqual(data["sources"], [])
        self.assertEqual(data["citations"], [])
        self.assertEqual(data["answerability_score"], -5.0)
        self.assertEqual(data["answerability_threshold"], 0.0)

    def test_api_answers_and_sources_are_kept_passages(self):
        index, embedder = self._index()
        client = TestClient(
            create_app(
                index, embedder,
                answerability_scorer=_FakeScorer(keyword="25 jours"),
                answerability_threshold=0.0,
            )
        )
        data = client.post(
            "/ask",
            json={"question": "Combien de jours de congés payés par an ?"},
        ).json()
        self.assertFalse(data["refused"])
        self.assertEqual(data["answerability_score"], 5.0)
        self.assertEqual(
            [s["document"] for s in data["sources"]], ["conges.md"]
        )

    def test_api_without_scorer_fields_are_null(self):
        index, embedder = self._index()
        client = TestClient(create_app(index, embedder))
        data = client.post(
            "/ask",
            json={"question": "Combien de jours de congés payés par an ?"},
        ).json()
        self.assertIsNone(data["answerability_score"])
        self.assertIsNone(data["answerability_threshold"])

    def test_cli_with_fake_scorer_and_flag(self):
        pages = [
            Page(source="conges.md", number=1,
                 text="Chaque salarié dispose de 25 jours de congés payés par an."),
        ]
        chunks = chunk_document(pages)
        embedder = HashingEmbedder()
        index = VectorIndex()
        index.add(chunks, embedder.embed([c.text for c in chunks]))
        with tempfile.TemporaryDirectory() as tmp:
            index.save(tmp)
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = ask_cli.main(
                    # --no-rerank : ce test isole le gate (étape 4) ;
                    # le reranking a ses propres tests (étape 5).
                    ["--index-dir", tmp, "--answerability", "--no-rerank",
                     "--answerability-threshold", "0",
                     "jours", "de", "congés", "payés"],
                    embedder=embedder,
                    answerability_scorer=_FakeScorer(keyword="25 jours"),
                )
        self.assertEqual(code, 0)
        self.assertIn("25 jours de congés payés", stdout.getvalue())
        self.assertIn("répondabilité", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
