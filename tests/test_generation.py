import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import ask as ask_cli  # noqa: E402

from rag_assistant.documents import Chunk, Page, chunk_document  # noqa: E402
from rag_assistant.embeddings import HashingEmbedder  # noqa: E402
from rag_assistant.generation import (  # noqa: E402
    ExtractiveGenerator,
    Generation,
    answer_question,
    build_prompt,
)
from rag_assistant.index import SearchResult, VectorIndex  # noqa: E402


def _result(score, source="conges.md", page=1, text=None):
    chunk = Chunk(
        source=source,
        page=page,
        index=0,
        text=text
        or "Chaque salarié dispose de 25 jours ouvrés de congés payés par an. "
        "Le télétravail est autorisé deux jours par semaine.",
    )
    return SearchResult(chunk=chunk, score=score)


class _RecordingGenerator:
    """Faux générateur : note ce qu'on lui donne, pour vérifier le filtrage."""

    def __init__(self):
        self.calls = []

    def generate(self, question, results):
        self.calls.append((question, list(results)))
        return Generation(text="Réponse de test.", used_results=tuple(results))


class TestAnswerQuestion(unittest.TestCase):
    def test_answers_with_citation_from_kept_passage(self):
        answer = answer_question(
            "Combien de jours de congés payés par an ?", [_result(0.702)]
        )
        self.assertFalse(answer.refused)
        self.assertIn("25 jours ouvrés de congés payés", answer.text)
        self.assertIn("[conges.md, p. 1]", answer.text)
        self.assertEqual(answer.citations, ("[conges.md, p. 1]",))
        self.assertEqual(answer.best_score, 0.702)

    def test_refuses_out_of_corpus_without_calling_generator(self):
        # 0,078 : score mesuré le 2026-12-19 pour « capitale du Japon ? ».
        # Le générateur ne doit même pas être appelé : pas d'hallucination.
        generator = _RecordingGenerator()
        answer = answer_question(
            "Quelle est la capitale du Japon ?",
            [_result(0.078)],
            generator=generator,
        )
        self.assertTrue(answer.refused)
        self.assertIn("Je ne sais pas", answer.text)
        self.assertEqual(answer.citations, ())
        self.assertEqual(generator.calls, [])

    def test_generator_only_sees_passages_above_context_threshold(self):
        generator = _RecordingGenerator()
        kept = _result(0.373, source="frais.pdf", page=2)
        dropped = _result(0.162, source="conges.md", page=1)
        answer = answer_question(
            "Quel est le plafond repas ?",
            [kept, dropped],
            generator=generator,
        )
        self.assertFalse(answer.refused)
        self.assertEqual(generator.calls[0][1], [kept])
        # Les citations viennent du code, pas du générateur, et ne citent
        # que le passage gardé.
        self.assertEqual(answer.citations, ("[frais.pdf, p. 2]",))
        self.assertIn("Sources : [frais.pdf, p. 2]", answer.text)
        self.assertNotIn("[conges.md, p. 1]", answer.text)

    def test_generator_sees_context_passage_below_refusal_threshold(self):
        # Découplage phase 2 : 0,254 < seuil de refus 0,36, mais le refus
        # est passé par le premier passage, donc le générateur voit aussi
        # le second (c'est lui qui contient la réponse, cas mutuelle).
        generator = _RecordingGenerator()
        first = _result(0.364, source="parentalite.md", page=1)
        second = _result(0.254, source="mutuelle.md", page=1)
        answer = answer_question(
            "Puis-je ajouter mon conjoint à la mutuelle ?",
            [first, second],
            generator=generator,
        )
        self.assertFalse(answer.refused)
        self.assertEqual(generator.calls[0][1], [first, second])
        self.assertEqual(answer.context_threshold, 0.20)

    def test_empty_question_is_rejected(self):
        with self.assertRaises(ValueError):
            answer_question("   ", [_result(0.9)])


class TestExtractiveGenerator(unittest.TestCase):
    def test_picks_sentence_matching_question_not_first_sentence(self):
        text = ExtractiveGenerator().generate(
            "Combien de jours de télétravail par semaine ?", [_result(0.5)]
        ).text
        self.assertIn("télétravail est autorisé deux jours", text)
        self.assertNotIn("25 jours ouvrés", text)

    def test_accents_and_case_do_not_matter(self):
        text = ExtractiveGenerator().generate(
            "CONGES PAYES", [_result(0.5)]
        ).text
        self.assertIn("25 jours ouvrés de congés payés", text)


    def test_drops_neighbour_passage_with_weak_overlap(self):
        # Mesuré le 2026-12-20 : pour la question congés, les passages
        # voisins (0,397 et 0,343) passent le seuil de refus mais leurs
        # phrases ne répondent pas à la question.
        neighbour = _result(
            0.397, source="frais.pdf", page=1,
            text="Le remboursement est effectué sous 15 jours.",
        )
        generation = ExtractiveGenerator().generate(
            "Combien de jours de congés payés par an ?",
            [_result(0.702), neighbour],
        )
        self.assertIn("25 jours ouvrés", generation.text)
        self.assertNotIn("remboursement", generation.text)
        self.assertEqual(len(generation.used_results), 1)


class TestBuildPrompt(unittest.TestCase):
    def test_prompt_is_strict_and_contains_only_given_passages(self):
        prompt = build_prompt(
            "Combien de jours de congés ?", [_result(0.702)]
        )
        self.assertIn("uniquement à partir des passages", prompt)
        self.assertIn("[conges.md, p. 1]", prompt)
        self.assertIn("25 jours ouvrés", prompt)
        self.assertIn("Je ne sais pas", prompt)
        self.assertIn("Combien de jours de congés ?", prompt)


class TestAskCli(unittest.TestCase):
    def _sample_index(self):
        pages = [
            Page(source="conges.md", number=1,
                 text="Chaque salarié dispose de 25 jours de congés payés par an."),
            Page(source="frais.pdf", number=2,
                 text="Les notes de frais sont remboursées sous 15 jours."),
        ]
        chunks = chunk_document(pages)
        embedder = HashingEmbedder()
        index = VectorIndex()
        index.add(chunks, embedder.embed([c.text for c in chunks]))
        return index, embedder

    def test_cli_answers_with_citation(self):
        index, embedder = self._sample_index()
        with tempfile.TemporaryDirectory() as tmp:
            index.save(tmp)
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                # Seuil bas : la baseline lexicale des tests ne produit pas
                # les mêmes scores que le modèle multilingue réel.
                code = ask_cli.main(
                    # --no-answerability --no-rerank : ces tests jugent
                    # l'ancien gate cosinus, sans télécharger le
                    # cross-encoder.
                    ["--index-dir", tmp, "--threshold", "0.01",
                     "--no-answerability", "--no-rerank",
                     "jours", "de", "congés", "payés"],
                    embedder=embedder,
                )
        self.assertEqual(code, 0)
        self.assertIn("25 jours de congés payés", stdout.getvalue())
        self.assertIn("[conges.md, p. 1]", stdout.getvalue())

    def test_cli_refuses_when_threshold_not_reached(self):
        index, embedder = self._sample_index()
        with tempfile.TemporaryDirectory() as tmp:
            index.save(tmp)
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = ask_cli.main(
                    ["--index-dir", tmp, "--threshold", "0.99",
                     "--no-answerability", "--no-rerank",
                     "jours", "de", "congés"],
                    embedder=embedder,
                )
        self.assertEqual(code, 0)
        self.assertIn("Je ne sais pas", stdout.getvalue())

    def test_cli_missing_index_explains_how_to_build_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = ask_cli.main(
                    ["--index-dir", tmp, "congés"], embedder=HashingEmbedder()
                )
        self.assertEqual(code, 2)
        self.assertIn("build_index.py", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
