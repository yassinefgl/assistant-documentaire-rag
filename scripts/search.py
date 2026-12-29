"""Recherche hybride top-k en ligne de commande, avec scores.

Usage :
    PYTHONPATH=src python3 scripts/build_index.py   # une fois, pour l'index
    PYTHONPATH=src python3 scripts/search.py "Combien de jours de congés ?"
    PYTHONPATH=src python3 scripts/search.py --k 2 "plafond repas d'affaires"

Charge l'index sauvegardé dans data/index/, embedde la question avec le
même modèle multilingue que les documents, fusionne le classement
sémantique avec le classement lexical BM25 (phase 2, fusion RRF), et
affiche les k passages les mieux classés : rang, score cosinus (celui du
seuil de refus), scores BM25 et de fusion, citation, extrait.
`--no-hybrid` redonne le classement sémantique seul, pour comparer.

Phase 3, étape 5 : `--rerank` / `--no-rerank` re-classe des candidats
hybrides plus larges (`--candidate-k`, défaut 10) par le cross-encoder
local avant d'afficher le top-k final, scores de reranking inclus ; le
défaut suit la règle d'activation fixée avant mesure
(`docs/evaluation.md`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag_assistant.answerability import (
    AnswerabilityScorer,
    FastEmbedAnswerabilityScorer,
)
from rag_assistant.embeddings import Embedder, FastEmbedEmbedder
from rag_assistant.index import VectorIndex
from rag_assistant.reranking import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_RERANK_ENABLED,
    search_with_reranking,
)
from rag_assistant.retrieval import format_results, search_chunks

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_DIR = ROOT / "data" / "index"


def main(
    argv: list[str] | None = None,
    embedder: Embedder | None = None,
    rerank_scorer: AnswerabilityScorer | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Recherche les passages les plus proches d'une question."
    )
    parser.add_argument("question", nargs="+", help="la question, en langage naturel")
    parser.add_argument(
        "--k", type=int, default=5, help="nombre de passages à retourner (défaut : 5)"
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="dossier de l'index sauvegardé (défaut : data/index/)",
    )
    parser.add_argument(
        "--no-hybrid",
        action="store_true",
        help="classement sémantique seul, sans BM25 (comparaison avant/après)",
    )
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_RERANK_ENABLED,
        help="reclasser les candidats hybrides par cross-encoder "
        f"(défaut : {'activé' if DEFAULT_RERANK_ENABLED else 'désactivé'}, "
        "voir docs/evaluation.md)",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
        help="candidats hybrides avant reranking (défaut : 10)",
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
    # L'embedder est injectable pour les tests (baseline lexicale, sans
    # télécharger le modèle) ; en usage réel, c'est le modèle multilingue.
    question = " ".join(args.question)
    if args.rerank:
        # Scorer injectable pour les tests ; en usage réel, le
        # cross-encoder local, chargé paresseusement.
        results = search_with_reranking(
            index,
            embedder or FastEmbedEmbedder(),
            question,
            rerank_scorer or FastEmbedAnswerabilityScorer(),
            k=args.k,
            candidate_k=args.candidate_k,
            hybrid=not args.no_hybrid,
        )
    else:
        results = search_chunks(
            index, embedder or FastEmbedEmbedder(), question,
            k=args.k, hybrid=not args.no_hybrid,
        )
    print(format_results(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
