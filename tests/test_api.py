import unittest

from fastapi.testclient import TestClient

from rag_assistant.api import create_app
from rag_assistant.documents import Chunk
from rag_assistant.embeddings import HashingEmbedder
from rag_assistant.index import VectorIndex

CHUNKS = [
    Chunk(
        source="conges.md",
        page=1,
        index=0,
        text="Chaque salarié dispose de 25 jours ouvrés de congés payés "
        "par an. Le télétravail est autorisé deux jours par semaine.",
    ),
    Chunk(
        source="frais.pdf",
        page=2,
        index=0,
        text="Les repas d'affaires sont remboursés jusqu'à 30 euros "
        "par personne.",
    ),
]


def _client(chunks=CHUNKS):
    # Baseline lexicale déterministe : aucun modèle à télécharger en test,
    # l'API reçoit ses dépendances au lieu de les charger elle-même.
    embedder = HashingEmbedder()
    index = VectorIndex()
    if chunks:
        index.add(chunks, embedder.embed([chunk.text for chunk in chunks]))
    return TestClient(create_app(index, embedder))


class TestApi(unittest.TestCase):
    def setUp(self):
        self.client = _client()

    def test_health_reports_chunk_count(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "chunks": 2})

    def test_chat_page_is_served_at_root(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Assistant documentaire", response.text)
        self.assertIn("/ask", response.text)

    def test_ask_answers_with_citations_and_sources(self):
        response = self.client.post(
            "/ask",
            json={"question": "Combien de jours de congés payés par an ?"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertFalse(data["refused"])
        self.assertIn("25 jours ouvrés de congés payés", data["answer"])
        self.assertEqual(data["citations"], ["[conges.md, p. 1]"])
        self.assertGreaterEqual(data["best_score"], data["threshold"])
        self.assertEqual(data["context_threshold"], 0.20)
        # Sources = passages au-dessus du seuil de contexte seulement : le
        # chunk frais (score faible) ne doit pas apparaître.
        self.assertEqual(len(data["sources"]), 1)
        source = data["sources"][0]
        self.assertEqual(source["document"], "conges.md")
        self.assertEqual(source["page"], 1)
        self.assertEqual(source["citation"], "[conges.md, p. 1]")
        self.assertIn("25 jours", source["excerpt"])

    def test_ask_refuses_out_of_corpus_with_empty_sources(self):
        response = self.client.post(
            "/ask", json={"question": "Quelle est la capitale du Japon ?"}
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["refused"])
        self.assertIn("Je ne sais pas", data["answer"])
        self.assertEqual(data["citations"], [])
        self.assertEqual(data["sources"], [])
        self.assertLess(data["best_score"], data["threshold"])

    def test_threshold_override_can_force_refusal(self):
        response = self.client.post(
            "/ask",
            json={
                "question": "Combien de jours de congés payés par an ?",
                "threshold": 0.99,
            },
        )
        data = response.json()
        self.assertTrue(data["refused"])
        self.assertEqual(data["threshold"], 0.99)

    def test_invalid_requests_are_rejected_422(self):
        for payload in (
            {"question": ""},
            {"question": "   "},
            {"question": "Congés ?", "k": 0},
            {"question": "Congés ?", "k": 21},
            {"question": "Congés ?", "threshold": 1.5},
            {},  # question manquante
        ):
            with self.subTest(payload=payload):
                response = self.client.post("/ask", json=payload)
                self.assertEqual(response.status_code, 422)

    def test_empty_index_refuses_with_no_best_score(self):
        client = _client(chunks=[])
        self.assertEqual(client.get("/health").json()["chunks"], 0)
        data = client.post(
            "/ask", json={"question": "Combien de jours de congés ?"}
        ).json()
        self.assertTrue(data["refused"])
        self.assertIsNone(data["best_score"])
        self.assertEqual(data["sources"], [])


if __name__ == "__main__":
    unittest.main()
