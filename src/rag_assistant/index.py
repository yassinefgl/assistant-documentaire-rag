"""Index vectoriel local : stocker les chunks et leurs vecteurs, chercher.

Volontairement simple : une matrice numpy en mémoire, sauvegardée sur disque
(`vectors.npy` + `chunks.json`). Pour quelques milliers de chunks, le produit
scalaire exact est instantané ; une vraie base vectorielle (pgvector, Chroma)
devient utile à grande échelle ou pour filtrer par droits d'accès — c'est un
choix à défendre en entretien, pas une limitation subie.

Les vecteurs sont supposés normalisés (voir embeddings.py) : le score de
recherche est alors la similarité cosinus, entre -1 et 1.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .documents import Chunk


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    # Similarité cosinus avec la question, entre -1 et 1. C'est CE score
    # que le seuil de refus calibré (refusal.py) compare, même quand le
    # classement est hybride : les deux champs ci-dessous servent au
    # classement et à la transparence, pas à la décision de refus.
    score: float
    bm25_score: float | None = None  # score lexical, None si non hybride
    fused_score: float | None = None  # score RRF du classement hybride
    # Score cross-encoder du reranking (reranking.py), None si le
    # résultat n'a pas été reclassé. Quand il est présent sur tous les
    # résultats, le gate de répondabilité le réutilise au lieu de
    # relancer le modèle : même modèle, même échelle, un seul passage.
    rerank_score: float | None = None


class VectorIndex:
    """Chunks + vecteurs alignés ligne à ligne."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def dim(self) -> int | None:
        return None if self._vectors is None else self._vectors.shape[1]

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        """Les chunks indexés, dans l'ordre des lignes de la matrice.

        La recherche hybride (retrieval.py) en a besoin pour construire
        l'index BM25 sur exactement les mêmes chunks, alignés par position.
        """
        return tuple(self._chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Ajoute des chunks et leurs vecteurs (un vecteur par chunk)."""
        vectors = np.asarray(vectors, dtype=np.float64)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("Il faut exactement un vecteur par chunk")
        if self._vectors is not None and vectors.shape[1] != self.dim:
            raise ValueError(
                f"Dimension incompatible : index en {self.dim}, "
                f"vecteurs en {vectors.shape[1]}"
            )
        self._chunks.extend(chunks)
        self._vectors = (
            vectors if self._vectors is None else np.vstack([self._vectors, vectors])
        )

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[SearchResult]:
        """Retourne les k chunks les plus proches de la question, triés."""
        if k <= 0:
            raise ValueError("k doit être positif")
        if self._vectors is None or not self._chunks:
            return []
        query = np.asarray(query_vector, dtype=np.float64).ravel()
        if query.shape[0] != self.dim:
            raise ValueError(
                f"Question en dimension {query.shape[0]}, index en {self.dim}"
            )
        scores = self._vectors @ query  # cosinus, car vecteurs normalisés
        best = np.argsort(-scores)[:k]
        return [
            SearchResult(chunk=self._chunks[i], score=float(scores[i])) for i in best
        ]

    def save(self, directory: str | Path) -> None:
        """Sauvegarde l'index sur disque pour ne pas ré-embedder à chaque run."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        vectors = (
            np.zeros((0, 0)) if self._vectors is None else self._vectors
        )
        np.save(directory / "vectors.npy", vectors)
        metadata = [
            {
                "source": chunk.source,
                "page": chunk.page,
                "index": chunk.index,
                "text": chunk.text,
            }
            for chunk in self._chunks
        ]
        (directory / "chunks.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> "VectorIndex":
        directory = Path(directory)
        metadata = json.loads(
            (directory / "chunks.json").read_text(encoding="utf-8")
        )
        vectors = np.load(directory / "vectors.npy")
        index = cls()
        if metadata:
            index.add([Chunk(**item) for item in metadata], vectors)
        return index
