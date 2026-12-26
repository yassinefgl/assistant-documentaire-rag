"""Tests de l'évaluation : métriques, calibration, chargement du jeu.

Comme les autres tests, ils utilisent la baseline lexicale
(`HashingEmbedder`) : pas de modèle à télécharger, résultats déterministes.
Les métriques réelles du projet sont mesurées par scripts/evaluate.py avec
le vrai modèle multilingue, et notées dans docs/evaluation.md.
"""

import json
import tempfile
import unittest
from pathlib import Path

from rag_assistant.documents import Chunk
from rag_assistant.embeddings import HashingEmbedder
from rag_assistant.evaluation import (
    CaseResult,
    EvalCase,
    calibrate_threshold,
    evaluate,
    format_report,
    load_dataset,
    split_dataset,
)
from rag_assistant.index import VectorIndex


def _index() -> tuple[VectorIndex, HashingEmbedder]:
    chunks = [
        Chunk(
            source="conges.md",
            page=1,
            index=0,
            text="Chaque salarié dispose de 25 jours de congés payés par an.",
        ),
        Chunk(
            source="frais.md",
            page=2,
            index=0,
            text="Les repas sont remboursés jusqu'à 30 euros par personne.",
        ),
    ]
    embedder = HashingEmbedder()
    index = VectorIndex()
    index.add(chunks, embedder.embed([chunk.text for chunk in chunks]))
    return index, embedder


class LoadDatasetTest(unittest.TestCase):
    def test_charge_questions_et_hors_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "question": "Combien de jours de congés ?",
                        "expected_source": "conges.md",
                        "expected_page": 1,
                        "expected_terms": ["25 jours"],
                    }
                )
                + "\n"
                + json.dumps(
                    {"question": "Capitale du Japon ?", "expected_source": None}
                )
                + "\n",
                encoding="utf-8",
            )
            cases = load_dataset(path)
        self.assertEqual(len(cases), 2)
        self.assertTrue(cases[0].in_corpus)
        self.assertEqual(cases[0].expected_terms, ("25 jours",))
        self.assertFalse(cases[1].in_corpus)

    def test_split_calibration_et_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.jsonl"
            path.write_text(
                json.dumps({"question": "q1 ?", "expected_source": "a.md",
                            "split": "calibration"}) + "\n"
                + json.dumps({"question": "q2 ?", "expected_source": None,
                              "split": "test"}) + "\n"
                + json.dumps({"question": "q3 ?", "expected_source": "a.md"}) + "\n",
                encoding="utf-8",
            )
            cases = load_dataset(path)
        calibration, test = split_dataset(cases)
        # Sans split explicite : calibration (anciens jeux compatibles).
        self.assertEqual([c.question for c in calibration], ["q1 ?", "q3 ?"])
        self.assertEqual([c.question for c in test], ["q2 ?"])

    def test_split_inconnu_rejete(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.jsonl"
            path.write_text(
                json.dumps({"question": "q ?", "expected_source": None,
                            "split": "validation"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_dataset(path)

    def test_ligne_invalide_rejetee(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.jsonl"
            path.write_text('{"pas": "une question"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(path)


class EvaluateTest(unittest.TestCase):
    def test_metriques_sur_petit_jeu(self):
        index, embedder = _index()
        cases = [
            EvalCase(
                question="Combien de jours de congés payés par an ?",
                expected_source="conges.md",
                expected_page=1,
                expected_terms=("25 jours",),
            ),
            EvalCase(
                question="Jusqu'à combien les repas sont-ils remboursés ?",
                expected_source="frais.md",
                expected_page=2,
                expected_terms=("30 euros",),
            ),
            EvalCase(question="Quelle est la capitale du Japon ?", expected_source=None),
        ]
        # Seuil bas : la baseline lexicale donne des scores plus faibles que
        # le vrai modèle, on teste la mécanique, pas la valeur du seuil.
        metrics, results = evaluate(index, embedder, cases, k=2, threshold=0.05)
        self.assertEqual(metrics.n_questions, 3)
        self.assertEqual(metrics.n_in_corpus, 2)
        self.assertEqual(metrics.n_out_of_corpus, 1)
        self.assertEqual(metrics.hit_at_k, 1.0)
        self.assertGreater(metrics.mrr, 0.0)
        self.assertEqual(len(results), 3)
        self.assertIsNone(results[2].rank)  # hors corpus : pas de rang

    def test_rapport_contient_chiffres_et_limites(self):
        index, embedder = _index()
        cases = [
            EvalCase(
                question="Combien de jours de congés payés par an ?",
                expected_source="conges.md",
                expected_page=1,
                expected_terms=("25 jours",),
            ),
            EvalCase(question="Capitale du Japon ?", expected_source=None),
        ]
        metrics, results = evaluate(index, embedder, cases, k=2, threshold=0.05)
        calibrated = calibrate_threshold(results)
        calibrated_metrics, _ = evaluate(
            index, embedder, cases, k=2, threshold=calibrated
        )
        report = format_report(
            metrics, results, 2, calibrated, calibrated_metrics, len(index)
        )
        self.assertIn("hit@1", report)
        self.assertIn("Calibration du seuil", report)
        self.assertIn("Combien de jours de congés", report)

    def test_rapport_mesure_test_seuils_geles(self):
        index, embedder = _index()
        calibration = [EvalCase(
            question="Combien de jours de congés payés par an ?",
            expected_source="conges.md", expected_page=1,
            expected_terms=("25 jours",), split="calibration")]
        test = [EvalCase(question="Capitale du Japon ?",
                         expected_source=None, split="test")]
        metrics, results = evaluate(index, embedder, calibration, k=2, threshold=0.05)
        test_metrics, test_results = evaluate(index, embedder, test, k=2, threshold=0.05)
        report = format_report(
            metrics, results, 2, 0.05, metrics, len(index),
            test_metrics=test_metrics, test_results=test_results,
        )
        self.assertIn("jeu de test, seuils gelés", report)
        self.assertIn("Test (mesure)", report)


class CalibrateThresholdTest(unittest.TestCase):
    def _result(self, in_corpus: bool, score: float) -> CaseResult:
        return CaseResult(
            case=EvalCase(
                question="q", expected_source="doc.md" if in_corpus else None
            ),
            best_score=score,
            refused=False,
            rank=1 if in_corpus else None,
            answer_ok=True if in_corpus else None,
            citation_ok=True if in_corpus else None,
            top_source="doc.md",
        )

    def test_seuil_separe_valides_et_hors_corpus(self):
        results = [
            self._result(True, 0.70),
            self._result(True, 0.40),
            self._result(False, 0.10),
            self._result(False, 0.05),
        ]
        threshold = calibrate_threshold(results)
        # Tout seuil entre 0,10 et 0,40 sépare parfaitement : le milieu.
        self.assertGreater(threshold, 0.10)
        self.assertLess(threshold, 0.40)

    def test_sans_scores_garde_le_defaut(self):
        from rag_assistant.refusal import DEFAULT_REFUSAL_THRESHOLD

        self.assertEqual(calibrate_threshold([]), DEFAULT_REFUSAL_THRESHOLD)


if __name__ == "__main__":
    unittest.main()
