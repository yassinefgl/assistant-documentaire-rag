"""Recherche lexicale BM25 : les mots exacts comptent aussi.

Phase 2, étape 1. La recherche sémantique (embeddings) comprend les
synonymes et les reformulations, mais elle peut classer devant un passage
« proche du sujet » qui ne contient pas le terme précis de la question
(un sigle, un nom propre, un montant). BM25 fait l'inverse : il ne
comprend rien, il compte les mots exacts, en pondérant chaque mot par
sa rareté dans le corpus. Les deux classements sont fusionnés dans
`retrieval.py` (Reciprocal Rank Fusion) : c'est la recherche hybride,
le standard des systèmes RAG en production.

BM25 en une formule, pour un mot t dans un chunk d :

    score += IDF(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / longueur_moyenne))

- `tf` : nombre d'occurrences du mot dans le chunk. Le dénominateur fait
  saturer ce compteur : passer de 1 à 2 occurrences compte beaucoup,
  de 10 à 11 presque pas (contrairement à un simple comptage).
- `IDF(t)` : rareté du mot dans le corpus. « Congés » dans un seul
  document vaut plus que « salarié » présent partout. On utilise la
  variante toujours positive ln(1 + (N - df + 0,5) / (df + 0,5)).
- `b` (0,75) : normalisation par la longueur. À occurrences égales, un
  chunk court qui parle du mot est plus pertinent qu'un chunk long qui
  le mentionne en passant.
- `k1` (1,5) : vitesse de saturation de `tf`. 1,2-2,0 est la plage
  usuelle ; on garde la valeur standard plutôt que de la régler sur
  notre petit jeu d'évaluation (ce serait du sur-apprentissage).

Normalisation des mots, volontairement légère et lisible : minuscules,
accents retirés (« congés » = « conges »), pluriel simple replié
(« jours » = « jour »), mots-outils français/anglais écartés, chiffres
gardés (un montant exact est souvent le terme décisif). Ce n'est pas un
vrai stemmer : « remboursement » et « remboursé » restent deux mots
différents — c'est exactement le genre de cas que la partie sémantique
couvre, d'où l'hybride.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

from .documents import Chunk

# Mots-outils : présents dans presque toutes les questions et documents,
# ils ne disent rien du sujet. Leur IDF serait de toute façon faible,
# mais les écarter rend les scores plus lisibles.
_STOPWORDS = {
    # français
    "a", "ai", "au", "aux", "avec", "ce", "combien", "comment", "dans",
    "de", "des", "du", "en", "est", "et", "il", "je", "la", "le", "les",
    "mon", "par", "pour", "que", "quel", "quelle", "quels", "quelles",
    "qui", "se", "sur", "un", "une",
    # anglais (le corpus est français, mais une question peut ne pas l'être)
    "how", "many", "much", "the", "can", "what", "when", "where", "who",
    "is", "are", "do", "does", "i", "my", "per",
}


def tokenize(text: str) -> list[str]:
    """Découpe un texte en mots normalisés pour BM25 (voir docstring)."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(c for c in decomposed if not unicodedata.combining(c))
    tokens = []
    for word in re.findall(r"[a-z0-9]+", ascii_text):
        if word in _STOPWORDS or (len(word) < 2 and not word.isdigit()):
            continue
        # Pluriel simple : « jours » et « jour » deviennent le même mot.
        # Appliqué des deux côtés (question et documents), donc sans
        # risque de rater une correspondance ; ce n'est pas un stemmer.
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        tokens.append(word)
    return tokens


class BM25Index:
    """Statistiques BM25 sur une liste de chunks (alignées par position).

    Construit à la demande dans `retrieval.search_chunks` : sur le corpus
    de démonstration (18 chunks) c'est instantané. À grande échelle, on
    le construirait une fois à l'indexation, comme l'index vectoriel,
    au lieu de le reconstruire à chaque question.
    """

    def __init__(
        self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 doit être positif")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b doit être entre 0 et 1")
        self.k1 = k1
        self.b = b
        self._term_counts = [Counter(tokenize(chunk.text)) for chunk in chunks]
        self._lengths = [sum(counts.values()) for counts in self._term_counts]
        self._average_length = (
            sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        )
        document_frequency: Counter[str] = Counter()
        for counts in self._term_counts:
            document_frequency.update(counts.keys())
        self._document_frequency = document_frequency
        self._n_documents = len(chunks)

    def __len__(self) -> int:
        return self._n_documents

    def _idf(self, term: str) -> float:
        df = self._document_frequency.get(term, 0)
        return math.log(1.0 + (self._n_documents - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> list[float]:
        """Score BM25 de chaque chunk pour la question, aligné par position.

        0,0 signifie « aucun mot de la question dans ce chunk » : un tel
        chunk ne doit recevoir aucun crédit de classement lexical.
        """
        query_terms = set(tokenize(query))  # un mot répété ne compte qu'une fois
        result = [0.0] * self._n_documents
        if not query_terms or self._average_length == 0.0:
            return result
        for position, counts in enumerate(self._term_counts):
            length_ratio = self._lengths[position] / self._average_length
            score = 0.0
            for term in query_terms:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                denominator = tf + self.k1 * (1.0 - self.b + self.b * length_ratio)
                score += self._idf(term) * tf * (self.k1 + 1.0) / denominator
            result[position] = score
        return result

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        """Positions des k meilleurs chunks (score > 0), triées par score.

        Retourne des positions plutôt que des chunks : la fusion avec le
        classement sémantique (retrieval.py) travaille sur les positions
        dans l'index commun. À score égal, la position la plus basse
        d'abord, pour un classement déterministe.
        """
        if k <= 0:
            raise ValueError("k doit être positif")
        ranked = sorted(
            ((position, score) for position, score in enumerate(self.scores(query))
             if score > 0.0),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:k]
