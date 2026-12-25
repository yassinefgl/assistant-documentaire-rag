import unittest

from rag_assistant.documents import Chunk
from rag_assistant.index import SearchResult
from rag_assistant.refusal import (
    DEFAULT_CONTEXT_THRESHOLD,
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
        # 0,162 est sous le seuil de contexte (0,20) : écarté du contexte.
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
        with self.assertRaises(ValueError):
            decide_refusal([_result(0.5)], context_threshold=1.5)

    def test_context_threshold_is_decoupled_from_refusal(self):
        # Phase 2, étape 2 : le bon document classé 2e à 0,254 (conjoint à
        # la mutuelle, mesuré) est sous le seuil de refus mais doit rester
        # dans le contexte une fois le refus passé par un autre passage.
        decision = decide_refusal(
            [_result(0.364, "parentalite.md"), _result(0.254, "mutuelle.md"),
             _result(0.114, "mobilite.md")]
        )
        self.assertTrue(decision.should_answer)
        self.assertEqual(
            [r.chunk.source for r in decision.kept_results],
            ["parentalite.md", "mutuelle.md"],
        )
        self.assertEqual(decision.context_threshold, DEFAULT_CONTEXT_THRESHOLD)

    def test_context_passages_do_not_override_refusal(self):
        # Un passage au-dessus du seuil de contexte mais sous le seuil de
        # refus ne suffit pas à répondre : le refus reste décidé sur 0,36.
        decision = decide_refusal([_result(0.30), _result(0.25)])
        self.assertFalse(decision.should_answer)
        self.assertEqual(decision.kept_results, ())

    def test_coupled_context_reproduces_old_behaviour(self):
        # context_threshold=threshold : l'ancien filtrage, pour la mesure
        # avant/après de l'évaluation.
        decision = decide_refusal(
            [_result(0.40), _result(0.25)],
            context_threshold=DEFAULT_REFUSAL_THRESHOLD,
        )
        self.assertTrue(decision.should_answer)
        self.assertEqual(len(decision.kept_results), 1)

    def test_context_never_stricter_than_refusal(self):
        # Refus abaissé (calibration/tests) : le contexte suit, sinon on
        # répondrait avec zéro passage à donner au générateur.
        decision = decide_refusal([_result(0.15)], threshold=0.10)
        self.assertTrue(decision.should_answer)
        self.assertEqual(decision.context_threshold, 0.10)
        self.assertEqual(len(decision.kept_results), 1)


if __name__ == "__main__":
    unittest.main()
