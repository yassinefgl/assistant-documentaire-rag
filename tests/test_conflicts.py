"""Versions contradictoires d'un même document (conflicts.py).

Expérience du 2026-12-28 : politique de télétravail fictive en v1
(2 jours/semaine, 2024-2025) et v2 (3 jours/semaine, depuis 2026).
Avant la brique, les deux phrases contradictoires étaient juxtaposées
sans avertissement ; après, la réponse commence par un avertissement
citant les deux versions et leurs validités. Aucun modèle téléchargé :
les résultats de recherche sont construits à la main, comme dans les
autres tests.
"""

import unittest
from pathlib import Path

from rag_assistant.conflicts import detect_version_conflicts
from rag_assistant.documents import Chunk, chunk_document, load_document
from rag_assistant.generation import answer_question
from rag_assistant.index import SearchResult

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "experiments" / "versions-contradictoires"
QUESTION = "Combien de jours de télétravail sont autorisés par semaine ?"


def _result(source, text, score=0.78):
    return SearchResult(
        chunk=Chunk(source=source, page=1, index=0, text=text), score=score
    )


def _experiment_results():
    """Les deux versions réelles du corpus d'expérience, chunkées."""
    results = []
    for name in ("politique-teletravail-v2.md", "politique-teletravail-v1.md"):
        chunks = chunk_document(load_document(CORPUS / name))
        results.append(
            SearchResult(chunk=chunks[0], score=0.778 if "v2" in name else 0.775)
        )
    return results


class TestDetectVersionConflicts(unittest.TestCase):
    def test_two_versions_of_same_document_conflict(self):
        conflicts = detect_version_conflicts(_experiment_results())
        self.assertEqual(len(conflicts), 1)
        conflict = conflicts[0]
        self.assertEqual(conflict.document, "politique-teletravail")
        self.assertEqual(
            [version for version, _, _ in conflict.versions], ["1", "2"]
        )
        self.assertIn("2024-01-01 au 2025-12-31", conflict.warning)
        self.assertIn("depuis le 2026-01-01", conflict.warning)
        self.assertIn("[politique-teletravail-v1.md, p. 1]", conflict.warning)
        self.assertIn("[politique-teletravail-v2.md, p. 1]", conflict.warning)

    def test_single_version_no_conflict(self):
        self.assertEqual(
            detect_version_conflicts(_experiment_results()[:1]), ()
        )

    def test_same_version_twice_no_conflict(self):
        results = _experiment_results()[:1] * 2
        self.assertEqual(detect_version_conflicts(results), ())

    def test_without_metadata_no_conflict(self):
        # Limite assumée : sans métadonnées Document/Version, la
        # détection ne voit rien, même si les textes se contredisent.
        results = [
            _result("a.md", "Le télétravail est autorisé 2 jours par semaine."),
            _result("b.md", "Le télétravail est autorisé 3 jours par semaine."),
        ]
        self.assertEqual(detect_version_conflicts(results), ())

    def test_different_documents_no_conflict(self):
        results = [
            _result(
                "a.md",
                "Document : politique-teletravail Version : 1 "
                "Validité : en vigueur depuis le 2024-01-01 Texte.",
            ),
            _result(
                "b.md",
                "Document : politique-conges Version : 2 "
                "Validité : en vigueur depuis le 2026-01-01 Texte.",
            ),
        ]
        self.assertEqual(detect_version_conflicts(results), ())


class TestAnswerWithVersionConflict(unittest.TestCase):
    def test_answer_warns_and_cites_both_versions(self):
        answer = answer_question(QUESTION, _experiment_results())
        self.assertFalse(answer.refused)
        self.assertEqual(len(answer.version_conflicts), 1)
        self.assertTrue(answer.text.startswith("Attention :"))
        self.assertIn("2 jours par semaine", answer.text)
        self.assertIn("3 jours par semaine", answer.text)
        self.assertIn("[politique-teletravail-v1.md, p. 1]", answer.citations)
        self.assertIn("[politique-teletravail-v2.md, p. 1]", answer.citations)

    def test_answer_without_conflict_unchanged(self):
        answer = answer_question(QUESTION, _experiment_results()[:1])
        self.assertFalse(answer.refused)
        self.assertEqual(answer.version_conflicts, ())
        self.assertNotIn("Attention :", answer.text)
        self.assertIn("3 jours par semaine", answer.text)


if __name__ == "__main__":
    unittest.main()
