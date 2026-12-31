"""Tests du jeu de test vierge v2 (étape 7) : format et rapport, sans modèle."""

import unittest
from pathlib import Path

from rag_assistant.evaluation import (
    CaseResult,
    EvalCase,
    Metrics,
    format_holdout_report,
    load_dataset,
)

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "eval" / "questions-test-v2.jsonl"


class HoldoutDatasetTest(unittest.TestCase):
    def test_dataset_shape(self) -> None:
        cases = load_dataset(DATASET)
        self.assertEqual(len(cases), 40)
        self.assertEqual(sum(1 for c in cases if c.in_corpus), 32)
        self.assertEqual(sum(1 for c in cases if not c.in_corpus), 8)
        self.assertTrue(all(c.split == "test" for c in cases))
        questions = [c.question for c in cases]
        self.assertEqual(len(set(questions)), 40)

    def test_no_overlap_with_v1_questions(self) -> None:
        v1 = {
            c.question
            for c in load_dataset(ROOT / "data" / "eval" / "questions.jsonl")
        }
        v2 = {c.question for c in load_dataset(DATASET)}
        self.assertEqual(v1 & v2, set())


class HoldoutReportTest(unittest.TestCase):
    def test_report_contains_metrics_and_hash(self) -> None:
        case = EvalCase(
            question="Question ?",
            expected_source="teletravail.md",
            expected_page=1,
            expected_terms=("2 jours",),
            split="test",
        )
        result = CaseResult(
            case=case,
            best_score=0.5,
            refused=False,
            rank=1,
            answer_ok=True,
            citation_ok=True,
            top_source="teletravail.md",
            answerability_score=1.234,
        )
        metrics = Metrics(
            threshold=0.36,
            context_threshold=0.20,
            n_questions=1,
            n_in_corpus=1,
            n_out_of_corpus=0,
            hit_at_1=1.0,
            hit_at_k=1.0,
            mrr=1.0,
            refusal_precision=0.0,
            refusal_recall=0.0,
            refusal_f1=0.0,
            false_answers=0,
            false_refusals=0,
            answer_accuracy=1.0,
            citation_accuracy=1.0,
            answerability_threshold=-3.443,
        )
        report = format_holdout_report(metrics, [result], 5, 18, "abc123")
        self.assertIn("abc123", report)
        self.assertIn("Test v2 vierge", report)
        self.assertIn("teletravail.md", report)


if __name__ == "__main__":
    unittest.main()
