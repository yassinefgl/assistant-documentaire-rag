import unittest

from rag_assistant.documents import Chunk
from rag_assistant.index import SearchResult
from rag_assistant.refusal import (
    DEFAULT_REFUSAL_THRESHOLD,
    decide_refusal,
)


def _result(score: float, source: str = "doc.md") -> SearchResult:
    chunk = Chunk(source=source, page=1, index=0, text="Texte de démo.")
    return SearchResult(chunk=chunk, score=score)


class TestDecideRefusal(unittest.TestCase):
    def test_answers_when_best_score_reaches_threshold(self):
        # 0,373 : score mesuré le 2026-12-19 pour une question valide.
        decision = decide_refusal([_result(0.373), _result(0.162)])
        self.assertTrue(decision.should_answer)
        self.assertEqual(decision.best_score, 0.373)
        self.assertIsNone(decision.message)
        # Seuls les passages au-dessus du seuil sont gardés.
        self.assertEqual(len(decision.kept_results), 1)

    def test_refuses_out_of_corpus_question(self):
        # 0,078 : score mesuré le 2026-12-19 pour « capitale du Japon ? ».
        decision = decide_refusal([_result(0.078), _result(0.05)])
        self.assertFalse(decision.should_answer)
        self.assertEqual(decision.best_score, 0.078)
        self.assertEqual(decision.kept_results, ())
        self.assertIn("Je ne sais pas", decision.message)

    def test_refuses_when_no_results(self):
        decision = decide_refusal([])
        self.assertFalse(decision.should_answer)
        self.assertIsNone(decision.best_score)
        self.assertIn("Je ne sais pas", decision.message)

    def test_score_exactly_at_threshold_is_kept(self):
        decision = decide_refusal([_result(DEFAULT_REFUSAL_THRESHOLD)])
        self.assertTrue(decision.should_answer)

    def test_threshold_is_configurable(self):
        results = [_result(0.30)]
        self.assertTrue(decide_refusal(results, threshold=0.25).should_answer)
        self.assertFalse(decide_refusal(results, threshold=0.40).should_answer)

    def test_invalid_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            decide_refusal([_result(0.5)], threshold=1.5)


if __name__ == "__main__":
    unittest.main()
