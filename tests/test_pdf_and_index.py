import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from make_sample_pdf import build_pdf  # noqa: E402

from rag_assistant.documents import chunk_document, load_document, load_pdf_document
from rag_assistant.embeddings import HashingEmbedder
from rag_assistant.index import VectorIndex


class TestLoadPdf(unittest.TestCase):
    def test_extracts_pages_with_numbers(self):
        pdf = build_pdf(
            [
                ["Premiere page sur les conges payes."],
                ["Deuxieme page sur les notes de frais."],
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "procedure.pdf"
            path.write_bytes(pdf)
            pages = load_pdf_document(path)
        self.assertEqual([page.number for page in pages], [1, 2])
        self.assertIn("conges", pages[0].text)
        self.assertIn("notes de frais", pages[1].text)
        chunks = chunk_document(pages)
        self.assertEqual(chunks[1].citation, "[procedure.pdf, p. 2]")

    def test_load_document_dispatches_by_extension(self):
        with self.assertRaises(ValueError):
            load_document("document.docx")
        with self.assertRaises(ValueError):
            load_pdf_document("document.md")


class TestHashingEmbedder(unittest.TestCase):
    def test_deterministic_and_normalized(self):
        embedder = HashingEmbedder(dim=64)
        vectors = embedder.embed(["les congés payés", "les congés payés", ""])
        self.assertEqual(vectors.shape, (3, 64))
        np.testing.assert_allclose(vectors[0], vectors[1])
        self.assertAlmostEqual(float(np.linalg.norm(vectors[0])), 1.0)
        self.assertEqual(float(np.linalg.norm(vectors[2])), 0.0)


class TestVectorIndex(unittest.TestCase):
    def _index_with_sample_chunks(self):
        from rag_assistant.documents import Page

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

    def test_search_ranks_matching_chunk_first(self):
        index, embedder = self._index_with_sample_chunks()
        question = embedder.embed(["Combien de jours de congés payés ?"])[0]
        results = index.search(question, k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].chunk.source, "conges.md")
        self.assertGreater(results[0].score, results[1].score)

    def test_search_empty_index_and_invalid_k(self):
        index = VectorIndex()
        self.assertEqual(index.search(np.zeros(384)), [])
        with self.assertRaises(ValueError):
            index.search(np.zeros(384), k=0)

    def test_dimension_mismatch_is_rejected(self):
        index, embedder = self._index_with_sample_chunks()
        with self.assertRaises(ValueError):
            index.search(np.zeros(10))
        chunks = index.search(embedder.embed(["congés"])[0], k=1)
        with self.assertRaises(ValueError):
            index.add([chunks[0].chunk], np.zeros((1, 10)))

    def test_save_and_load_roundtrip(self):
        index, embedder = self._index_with_sample_chunks()
        question = embedder.embed(["notes de frais remboursées"])[0]
        before = index.search(question, k=1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            index.save(tmp)
            loaded = VectorIndex.load(tmp)
        self.assertEqual(len(loaded), len(index))
        after = loaded.search(question, k=1)[0]
        self.assertEqual(after.chunk, before.chunk)
        self.assertAlmostEqual(after.score, before.score)


if __name__ == "__main__":
    unittest.main()
