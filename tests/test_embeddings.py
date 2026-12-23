"""Tests du réglage du cache modèle (étape 7, Docker).

Le chargement du modèle est paresseux : ces tests vérifient seulement
quel dossier de cache sera utilisé, sans rien télécharger.
"""

import os
import unittest
from unittest import mock

from rag_assistant.embeddings import FastEmbedEmbedder


class FastEmbedCacheDirTest(unittest.TestCase):
    def test_cache_dir_from_environment(self) -> None:
        with mock.patch.dict(os.environ, {"FASTEMBED_CACHE_PATH": "/app/.model-cache"}):
            embedder = FastEmbedEmbedder()
        self.assertEqual(embedder.cache_dir, "/app/.model-cache")

    def test_explicit_cache_dir_wins_over_environment(self) -> None:
        with mock.patch.dict(os.environ, {"FASTEMBED_CACHE_PATH": "/env"}):
            embedder = FastEmbedEmbedder(cache_dir="/explicit")
        self.assertEqual(embedder.cache_dir, "/explicit")

    def test_no_cache_dir_by_default(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            embedder = FastEmbedEmbedder()
        self.assertIsNone(embedder.cache_dir)


if __name__ == "__main__":
    unittest.main()
