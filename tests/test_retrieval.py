import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import search as search_cli  # noqa: E402

from rag_assistant.documents import Page, chunk_document  # noqa: E402
from rag_assistant.embeddings import HashingEmbedder  # noqa: E402
from rag_assistant.index import VectorIndex  # noqa: E402
from rag_assistant.retrieval import format_results, search_chunks  # noqa: E402


def _sample_index():
    pages = [
        Page(source="conges.md", number=1,
             text="Chaque salarié dispose de 25 jours de congés payés par an."),
        Page(source="frais.pdf", number=2,
             text="Les notes de frais sont remboursées sous 15 jours."),
        Page(source="teletravail.md", number=1,
             text="Le télétravail est autorisé deux jours par semaine."),
    ]
    chunks = chunk_document(pages)
    embedder = HashingEmbedder()
    index = VectorIndex()
    index.add(chunks, embedder.embed([c.text for c in chunks]))
    return index, embedder


class TestSearchChunks(unittest.TestCase):
    def test_ranks_relevant_chunk_first_with_scores(self):
        index, embedder = _sample_index()
        results = search_chunks(
            index, embedder, "Combien de jours de congés payés ?", k=2
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].chunk.source, "conges.md")
        self.assertGreater(results[0].score, results[1].score)
        self.assertLessEqual(results[0].score, 1.0)

    def test_k_larger_than_index_returns_everything(self):
        index, embedder = _sample_index()
        results = search_chunks(index, embedder, "congés", k=10)
        self.assertEqual(len(results), 3)

    def test_empty_question_and_invalid_k_are_rejected(self):
        index, embedder = _sample_index()
        with self.assertRaises(ValueError):
            search_chunks(index, embedder, "   ")
        with self.assertRaises(ValueError):
            search_chunks(index, embedder, "congés", k=0)


class TestFormatResults(unittest.TestCase):
    def test_shows_rank_score_citation_and_text(self):
        index, embedder = _sample_index()
        results = search_chunks(index, embedder, "notes de frais remboursées", k=1)
        output = format_results(results)
        self.assertIn("1. score ", output)
        self.assertIn("[frais.pdf, p. 2]", output)
        self.assertIn("remboursées sous 15 jours", output)

    def test_truncates_long_extracts_and_handles_empty(self):
        index, embedder = _sample_index()
        results = search_chunks(index, embedder, "congés", k=1)
        self.assertIn("…", format_results(results, max_chars=10))
        self.assertIn("Aucun passage", format_results([]))


class TestSearchCli(unittest.TestCase):
    def test_cli_prints_ranked_results(self):
        index, embedder = _sample_index()
        with tempfile.TemporaryDirectory() as tmp:
            index.save(tmp)
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = search_cli.main(
                    # --no-rerank : ce test juge la recherche hybride,
                    # sans télécharger le cross-encoder (étape 5).
                    ["--index-dir", tmp, "--k", "2", "--no-rerank",
                     "jours", "de", "congés"],
                    embedder=embedder,
                )
        self.assertEqual(code, 0)
        output = stdout.getvalue()
        self.assertIn("1. score ", output)
        self.assertIn("[conges.md, p. 1]", output)

    def test_cli_missing_index_explains_how_to_build_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = search_cli.main(
                    ["--index-dir", tmp, "congés"], embedder=HashingEmbedder()
                )
        self.assertEqual(code, 2)
        self.assertIn("build_index.py", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
