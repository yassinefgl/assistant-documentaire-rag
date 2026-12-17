import tempfile
import unittest
from pathlib import Path

from rag_assistant.documents import Page, chunk_document, chunk_page, load_text_document


class TestChunkPage(unittest.TestCase):
    def test_short_page_gives_one_chunk(self):
        page = Page(source="doc.md", number=1, text="Bonjour le monde")
        chunks = chunk_page(page, max_words=180, overlap_words=30)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "Bonjour le monde")
        self.assertEqual(chunks[0].citation, "[doc.md, p. 1]")

    def test_long_page_is_split_with_overlap(self):
        words = [f"mot{i}" for i in range(100)]
        page = Page(source="doc.md", number=2, text=" ".join(words))
        chunks = chunk_page(page, max_words=40, overlap_words=10)
        # pas de 30 mots : départs à 0, 30, 60 -> 3 chunks
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(len(c.text.split()) <= 40 for c in chunks))
        # le chevauchement : la fin du chunk 0 se retrouve au début du chunk 1
        self.assertEqual(chunks[0].text.split()[-10:], chunks[1].text.split()[:10])
        # aucun mot perdu
        seen = set()
        for chunk in chunks:
            seen.update(chunk.text.split())
        self.assertEqual(seen, set(words))

    def test_empty_page_gives_no_chunk(self):
        page = Page(source="doc.md", number=1, text="   ")
        self.assertEqual(chunk_page(page), [])

    def test_invalid_overlap_is_rejected(self):
        page = Page(source="doc.md", number=1, text="texte")
        with self.assertRaises(ValueError):
            chunk_page(page, max_words=10, overlap_words=10)


class TestLoadTextDocument(unittest.TestCase):
    def test_loads_markdown_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "procedure.md"
            path.write_text("# Congés\n\n25 jours par an.", encoding="utf-8")
            pages = load_text_document(path)
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0].source, "procedure.md")
        chunks = chunk_document(pages)
        self.assertEqual(chunks[0].citation, "[procedure.md, p. 1]")

    def test_rejects_unknown_format(self):
        with self.assertRaises(ValueError):
            load_text_document("document.docx")


if __name__ == "__main__":
    unittest.main()
