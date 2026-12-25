"""Poser une question à l'assistant : réponse citée, ou refus hors corpus.

Usage :
    PYTHONPATH=src python3 scripts/build_index.py   # une fois, pour l'index
    PYTHONPATH=src python3 scripts/ask.py "Combien de jours de congés payés ?"
    PYTHONPATH=src python3 scripts/ask.py "Quelle est la capitale du Japon ?"

Chaîne complète des étapes 2 à 4 : la question est embeddée avec le modèle
multilingue, les passages les plus proches sont cherchés (top-k), le seuil
de refus tranche, puis la réponse est générée uniquement à partir des
passages gardés par le seuil de contexte (plus bas, découplé en phase 2),
avec leurs citations. Hors corpus, l'assistant dit « Je ne sais pas » au
lieu d'inventer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag_assistant.embeddings import Embedder, FastEmbedEmbedder
from rag_assistant.generation import answer_question
from rag_assistant.index import VectorIndex
from rag_assistant.refusal import (
    DEFAULT_CONTEXT_THRESHOLD,
    DEFAULT_REFUSAL_THRESHOLD,
)
from rag_assistant.retrieval import search_chunks

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_DIR = ROOT / "data" / "index"


def main(argv: list[str] | None = None, embedder: Embedder | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Répond à une question à partir des documents indexés."
    )
    parser.add_argument("question", nargs="+", help="la question, en langage naturel")
    parser.add_argument(
        "--k", type=int, default=5, help="passages cherchés (défaut : 5)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_REFUSAL_THRESHOLD,
        help="score cosinus minimal du meilleur passage pour répondre",
    )
    parser.add_argument(
        "--context-threshold",
        type=float,
        default=DEFAULT_CONTEXT_THRESHOLD,
        help="score cosinus minimal des passages donnés au générateur",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="dossier de l'index sauvegardé (défaut : data/index/)",
    )
    args = parser.parse_args(argv)

    if not (args.index_dir / "chunks.json").exists():
        print(
            f"Index introuvable dans {args.index_dir} : "
            "lance d'abord scripts/build_index.py",
            file=sys.stderr,
        )
        return 2

    index = VectorIndex.load(args.index_dir)
    question = " ".join(args.question)
    # L'embedder est injectable pour les tests (baseline lexicale, sans
    # télécharger le modèle) ; en usage réel, c'est le modèle multilingue.
    results = search_chunks(
        index, embedder or FastEmbedEmbedder(), question, k=args.k
    )
    answer = answer_question(
        question,
        results,
        threshold=args.threshold,
        context_threshold=args.context_threshold,
    )
    print(answer.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
