"""Tests de la vérification phrase par phrase (phase 3, étape 6).

Faux scorer déterministe, aucun modèle téléchargé : il note haut les
textes contenant le mot-clé, bas sinon. On teste la mécanique en ET
avec le gate passage (la phrase ne peut que refuser davantage), le
découpage en phrases, la calibration du seuil phrase et le rejeu des
métriques. Les chiffres réels sont dans docs/evaluation.md.
"""

import unittest

from rag_assistant.answerability import decide_answerability, split_sentences
from rag_assistant.documents import Chunk
from rag_assistant.evaluation import (
    CaseResult,
    EvalCase,
    calibrate_sentence_threshold,
    replay_answerability,
)
from rag_assistant.generation import Generation, answer_question
from rag_assistant.index import SearchResult

PASSAGE = (
    "Chaque salarié dispose de 25 jours ouvrés de congés payés par an. "
    "Les congés doivent être demandés quinze jours à l'avance."
)


def _result(score=0.63, text=PASSAGE):
    chunk = Chunk(source="conges.md", page=1, index=0, text=text)
    return SearchResult(chunk=chunk, score=score)


class _KeywordScorer:
    def __init__(self, keyword, high=5.0, low=-5.0):
        self.keyword = keyword
        self.high = high
        self.low = low
        self.calls = []

    def score(self, question, passages):
        self.calls.append(list(passages))
        return [self.high if self.keyword in p else self.low for p in passages]


class _RecordingGenerator:
    def __init__(self):
        self.calls = []

    def generate(self, question, results):
        self.calls.append(list(results))
        return Generation(text="Réponse.", used_results=tuple(results))


class TestSplitSentences(unittest.TestCase):
    def test_splits_and_drops_short_fragments(self):
        self.assertEqual(
            split_sentences("# Titre\n\n" + PASSAGE + " Court."),
            [
                "Titre\n\nChaque salarié dispose de 25 jours ouvrés de "
                "congés payés par an.",
                "Les congés doivent être demandés quinze jours à l'avance.",
            ],
        )

    def test_empty_text(self):
        self.assertEqual(split_sentences(""), [])


class TestSentenceGate(unittest.TestCase):
    def test_answers_when_a_sentence_matches(self):
        decision = decide_answerability(
            "Combien de jours de congés payés ?",
            [_result()],
            _KeywordScorer("25 jours"),
            threshold=0.0,
            sentence_threshold=0.0,
        )
        self.assertTrue(decision.should_answer)
        self.assertEqual(decision.sentence_score, 5.0)
        self.assertEqual(decision.sentence_threshold, 0.0)

    def test_refuses_when_no_sentence_matches(self):
        # Passage proche du sujet (gate passage passé grâce au mot-clé
        # présent dans le passage entier) mais aucune phrase ne contient
        # l'aspect demandé : ici le scorer phrase cherche « déménagement ».
        scorer = _KeywordScorer("congés")

        class _AspectScorer(_KeywordScorer):
            def score(self, question, passages):
                # Premier appel : passages entiers. Ensuite : phrases,
                # notées sur l'aspect précis de la question.
                if not self.calls:
                    return super().score(question, passages)
                self.calls.append(list(passages))
                return [5.0 if "déménagement" in p else -5.0 for p in passages]

        decision = decide_answerability(
            "Combien de jours de congés pour un déménagement ?",
            [_result()],
            _AspectScorer("congés"),
            threshold=0.0,
            sentence_threshold=0.0,
        )
        self.assertFalse(decision.should_answer)
        self.assertEqual(decision.sentence_score, -5.0)
        self.assertEqual(decision.kept_results, ())

    def test_sentence_gate_never_accepts_what_passage_gate_refuses(self):
        decision = decide_answerability(
            "Question hors corpus ?",
            [_result()],
            _KeywordScorer("25 jours"),
            threshold=10.0,  # gate passage refusé malgré la bonne phrase
            sentence_threshold=0.0,
        )
        self.assertFalse(decision.should_answer)

    def test_no_sentence_means_refusal(self):
        decision = decide_answerability(
            "Question ?",
            [_result(text="Court.")],
            _KeywordScorer("Court"),
            threshold=0.0,
            sentence_threshold=0.0,
        )
        self.assertFalse(decision.should_answer)
        self.assertIsNone(decision.sentence_score)

    def test_without_sentence_threshold_unchanged(self):
        decision = decide_answerability(
            "Combien de jours de congés payés ?",
            [_result()],
            _KeywordScorer("25 jours"),
            threshold=0.0,
        )
        self.assertTrue(decision.should_answer)
        self.assertIsNone(decision.sentence_score)
        self.assertIsNone(decision.sentence_threshold)

    def test_nan_sentence_threshold_rejected(self):
        with self.assertRaises(ValueError):
            decide_answerability(
                "Question ?",
                [_result()],
                _KeywordScorer("congés"),
                sentence_threshold=float("nan"),
            )

    def test_generator_not_called_on_sentence_refusal(self):
        generator = _RecordingGenerator()
        answer = answer_question(
            "Combien de jours de congés pour un déménagement ?",
            [_result()],
            generator=generator,
            answerability_scorer=_KeywordScorer("déménagement"),
            answerability_threshold=0.0,
            sentence_threshold=0.0,
        )
        self.assertTrue(answer.refused)
        self.assertEqual(generator.calls, [])
        self.assertEqual(answer.sentence_score, -5.0)


def _case_result(in_corpus, sentence_score, answerability_score=5.0):
    case = EvalCase(
        question="Question ?",
        expected_source="conges.md" if in_corpus else None,
    )
    return CaseResult(
        case=case,
        best_score=0.6,
        refused=False,
        rank=1 if in_corpus else None,
        answer_ok=True if in_corpus else None,
        citation_ok=True if in_corpus else None,
        top_source="conges.md",
        answerability_score=answerability_score,
        sentence_score=sentence_score,
    )


class TestSentenceCalibrationAndReplay(unittest.TestCase):
    def test_calibrate_sentence_threshold_separates(self):
        results = [
            _case_result(True, 2.0),
            _case_result(True, 1.0),
            _case_result(False, -1.0),
            _case_result(False, -2.0),
        ]
        threshold = calibrate_sentence_threshold(results)
        self.assertGreater(threshold, -1.0)
        self.assertLessEqual(threshold, 1.0)

    def test_replay_with_sentence_threshold(self):
        results = [_case_result(True, 2.0), _case_result(False, -1.0)]
        metrics, replayed = replay_answerability(
            results, 0.0, sentence_threshold=0.0
        )
        self.assertEqual(metrics.false_answers, 0)
        self.assertEqual(metrics.false_refusals, 0)
        self.assertEqual(metrics.sentence_threshold, 0.0)
        self.assertTrue(replayed[1].refused)
        self.assertFalse(replayed[0].refused)


if __name__ == "__main__":
    unittest.main()
