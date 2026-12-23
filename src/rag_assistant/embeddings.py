"""Transformation de textes en vecteurs (embeddings).

Un embedding est une liste de nombres qui représente le *sens* d'un texte :
deux textes qui parlent de la même chose ont des vecteurs proches, même
s'ils n'utilisent pas les mêmes mots (« congés » ≈ « vacances »). C'est ce
qui permettra la recherche sémantique : on compare le vecteur de la question
à ceux des chunks, par similarité cosinus.

Choix du modèle : `paraphrase-multilingual-MiniLM-L12-v2`, un modèle ouvert
multilingue (français inclus), 384 dimensions, qui tourne en local via
fastembed (ONNX, pas de GPU ni de clé API). En entreprise on comparerait avec
un modèle hébergé (coût par appel, confidentialité) ; ici le local est
gratuit et les documents ne quittent pas la machine.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol

import numpy as np

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Ramène chaque vecteur à une longueur de 1.

    Avec des vecteurs normalisés, la similarité cosinus devient un simple
    produit scalaire, ce qui rend la recherche dans l'index très rapide.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # texte vide : on laisse le vecteur nul tel quel
    return vectors / norms


class Embedder(Protocol):
    """Interface commune : des textes en entrée, une matrice de vecteurs."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Retourne un tableau (n_textes, dimension), lignes normalisées."""
        ...


class FastEmbedEmbedder:
    """Embeddings sémantiques multilingues, calculés en local (ONNX).

    Le modèle est téléchargé au premier usage puis mis en cache ; le
    chargement est paresseux pour que les tests n'aient pas à le télécharger.
    """

    def __init__(
        self, model_name: str = DEFAULT_MODEL, cache_dir: str | None = None
    ) -> None:
        self.model_name = model_name
        # FASTEMBED_CACHE_PATH permet de fixer le dossier du modèle :
        # dans l'image Docker, le modèle téléchargé au build doit être
        # retrouvé au démarrage du conteneur, pas re-téléchargé.
        self.cache_dir = cache_dir or os.environ.get("FASTEMBED_CACHE_PATH")
        self._model = None

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:  # message clair plutôt qu'un traceback
                raise ImportError(
                    "fastembed n'est pas installé : pip install -r requirements.txt"
                ) from exc
            self._model = TextEmbedding(
                model_name=self.model_name, cache_dir=self.cache_dir
            )
        vectors = np.array(list(self._model.embed(texts)), dtype=np.float64)
        return _normalize(vectors)


class HashingEmbedder:
    """Baseline lexicale déterministe, pour les tests et les comparaisons.

    Chaque mot est haché vers une dimension du vecteur : deux textes ne sont
    proches que s'ils partagent des mots exacts. Ce n'est PAS de la
    sémantique (« congés » et « vacances » restent éloignés) — c'est
    exactement le contraste qui montre l'intérêt du vrai modèle, et ça
    permet de tester l'index sans télécharger 400 Mo de modèle.
    """

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:
            raise ValueError("dim doit être positif")
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float64)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                digest = hashlib.md5(word.encode("utf-8")).digest()
                column = int.from_bytes(digest[:4], "little") % self.dim
                # Signe pseudo-aléatoire : limite les collisions entre mots.
                vectors[row, column] += 1.0 if digest[4] % 2 == 0 else -1.0
        return _normalize(vectors)
