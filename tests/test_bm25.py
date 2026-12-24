"""Tests BM25 et recherche hybride (phase 2, étape 1).

Sans modèle à télécharger : BM25 est du comptage de mots, et pour la
fusion on injecte des vecteurs choisis à la main, pour contrôler
exactement le classement sémantique et vérifier que le classement
lexical peut le corriger — sans changer le score cosinus, qui reste
la base du seuil de refus.
"""

import unittest

import numpy as np

from rag_assistant.bm25 import BM25Index, tokenize
from rag_assistant.documents import Chunk
from rag_assistant.generation import answer_question
from rag_assistant.index import VectorIndex
from rag_assistant.retrieval import search_chunks


def _chunk(source: str, text: str) -> Chunk:
    return Chunk(source=source, page=1, index=0, text=text)


class TokenizeTest(unittest.TestCase):
    def test_accents_casse_pluriel_et_mots_outils(self):
        self.assertEqual(
            tokenize("Combien de JOURS de Congés payés ?"),
            ["jour", "conge", "paye"],
        )

    def test_chiffres_gardes(self):
        # Un montant exact est souvent le terme décisif d'une question.
        self.assertIn("30", tokenize("plafond de 30 euros"))


class BM25IndexTest(unittest.TestCase):
    def test_mot_rare_vaut_plus_que_mot_partout(self):
        chunks = [
            _chunk("a.md", "salarié congé annuel"),
            _chunk("b.md", "salarié mutuelle santé"),
            _chunk("c.md", "salarié astreinte prime"),
        ]
        index = BM25Index(chunks)
        # « salarié » est partout (IDF faible), « astreinte » dans un seul
        # document : la question sur l'astreinte doit classer c.md premier.
        ranked = index.search("astreinte salarié", k=3)
        self.assertEqual(ranked[0][0], 2)
        self.assertGreater(ranked[0][1], ranked[1][1])

    def test_repetition_sature(self):
        # Passer de 1 à 2 occurrences compte plus que de 9 à 10 :
        # c'est le dénominateur de BM25, pas un simple comptage.
        def score(occurrences: int) -> float:
            chunks = [
                _chunk("a.md", " ".join(["congé"] * occurrences)),
                _chunk("b.md", "mutuelle santé entreprise"),
            ]
            return BM25Index(chunks).scores("congé")[0]

        self.assertGreater(score(2) - score(1), score(10) - score(9))
        self.assertGreater(score(10), score(1))

    def test_chunk_court_avantage_a_occurrences_egales(self):
        chunks = [
            _chunk("court.md", "congé annuel"),
            _chunk(
                "long.md",
                "congé " + " ".join(f"mot{i}" for i in range(40)),
            ),
        ]
        scores = BM25Index(chunks).scores("congé")
        self.assertGreater(scores[0], scores[1])

    def test_aucun_mot_commun_aucun_credit(self):
        index = BM25Index([_chunk("a.md", "congés payés annuels")])
        self.assertEqual(index.scores("capitale Japon"), [0.0])
        self.assertEqual(index.search("capitale Japon"), [])

    def test_corpus_vide_et_parametres_invalides(self):
        self.assertEqual(BM25Index([]).scores("congés"), [])
        self.assertEqual(BM25Index([]).search("congés"), [])
        with self.assertRaises(ValueError):
            BM25Index([], k1=0)
        with self.assertRaises(ValueError):
            BM25Index([], b=1.5)
        with self.assertRaises(ValueError):
            BM25Index([_chunk("a.md", "congés")]).search("congés", k=0)


class _FixedEmbedder:
    """Embedder de test : retourne toujours le même vecteur de question."""

    def __init__(self, vector: list[float]) -> None:
        self._vector = np.array([vector], dtype=np.float64)

    def embed(self, texts):
        return np.repeat(self._vector, len(texts), axis=0)


def _hybrid_index() -> tuple[VectorIndex, _FixedEmbedder]:
    """Classement sémantique trompeur, classement lexical correct.

    Le vecteur de question [1, 0] donne les cosinus : general.md 0,9
    (proche du sujet, mais aucun mot exact de la question),
    frais.md 0,5 (contient « plafond », « repas », « affaires »),
    autre.md 0,1. La sémantique seule classe donc general.md premier ;
    l'hybride doit corriger avec les mots exacts.
    """
    chunks = [
        _chunk("general.md", "Procédure générale pour chaque salarié."),
        _chunk("frais.md", "Le plafond pour un repas d'affaires est de 30 euros."),
        _chunk("autre.md", "La mutuelle santé couvre le conjoint."),
    ]
    vectors = np.array(
        [
            [0.9, np.sqrt(1 - 0.9**2)],
            [0.5, np.sqrt(1 - 0.5**2)],
            [0.1, np.sqrt(1 - 0.1**2)],
        ]
    )
    index = VectorIndex()
    index.add(chunks, vectors)
    return index, _FixedEmbedder([1.0, 0.0])


class HybridSearchTest(unittest.TestCase):
    def test_mots_exacts_corrigent_le_classement_semantique(self):
        index, embedder = _hybrid_index()
        question = "Quel est le plafond pour un repas d'affaires ?"
        semantic = search_chunks(index, embedder, question, k=3, hybrid=False)
        hybrid = search_chunks(index, embedder, question, k=3)
        self.assertEqual(semantic[0].chunk.source, "general.md")
        self.assertEqual(hybrid[0].chunk.source, "frais.md")
        # Les scores du classement sont exposés, le cosinus est conservé.
        self.assertGreater(hybrid[0].bm25_score, 0.0)
        self.assertAlmostEqual(hybrid[0].score, 0.5)
        self.assertIsNone(semantic[0].bm25_score)
        self.assertIsNone(semantic[0].fused_score)

    def test_refus_reste_sur_le_cosinus_pas_sur_la_fusion(self):
        index, embedder = _hybrid_index()
        results = search_chunks(
            index, embedder, "plafond repas affaires", k=3
        )
        # Meilleur cosinus = 0,9 (general.md) : un seuil à 0,95 refuse,
        # même si la fusion classe frais.md premier avec un score RRF
        # qui n'a aucune échelle comparable au seuil calibré.
        answer = answer_question(
            "plafond repas affaires", results, threshold=0.95
        )
        self.assertTrue(answer.refused)
        self.assertAlmostEqual(answer.best_score, 0.9)


if __name__ == "__main__":
    unittest.main()
