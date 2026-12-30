"""Lancer l'API + interface de chat sur http://127.0.0.1:8000

Usage :
    PYTHONPATH=src python3 scripts/build_index.py   # une fois, pour l'index
    PYTHONPATH=src python3 scripts/serve.py
    # puis ouvrir http://127.0.0.1:8000 (chat) ou /docs (doc interactive)

Le chargement lourd (index sauvegardé + modèle d'embeddings multilingue) se
fait ici, une seule fois au démarrage, et l'application construite par
`create_app` le réutilise pour chaque requête : ré-embedder les documents ou
recharger le modèle à chaque question serait le vrai gaspillage.

Phase 3, étape 4 : `--answerability` / `--no-answerability` injecte (ou
non) le cross-encoder de répondabilité dans l'application ; le défaut
suit la règle d'activation fixée avant mesure (`docs/evaluation.md`).
Le modèle (~0,57 Go) est chargé paresseusement à la première question,
ou pré-téléchargé au build dans l'image Docker quand le gate est le
défaut.

Phase 3, étape 5 : `--rerank` / `--no-rerank` injecte (ou non) le
reranking des candidats hybrides (`--candidate-k`, défaut 10) par le
même cross-encoder ; le défaut suit la règle d'activation fixée avant
mesure (`docs/evaluation.md`). Une seule instance du modèle pour le
gate et le reranking quand les deux sont activés.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

from rag_assistant.answerability import (
    DEFAULT_ANSWERABILITY_ENABLED,
    DEFAULT_SENTENCE_GATE_ENABLED,
    DEFAULT_SENTENCE_THRESHOLD,
    FastEmbedAnswerabilityScorer,
)
from rag_assistant.api import create_app
from rag_assistant.embeddings import FastEmbedEmbedder
from rag_assistant.index import VectorIndex
from rag_assistant.reranking import DEFAULT_CANDIDATE_K, DEFAULT_RERANK_ENABLED

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_DIR = ROOT / "data" / "index"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sert l'API RAG et l'interface de chat."
    )
    parser.add_argument("--host", default="127.0.0.1", help="défaut : 127.0.0.1")
    parser.add_argument("--port", type=int, default=8000, help="défaut : 8000")
    parser.add_argument(
        "--answerability",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ANSWERABILITY_ENABLED,
        help="gate de refus par cross-encoder de répondabilité "
        f"(défaut : {'activé' if DEFAULT_ANSWERABILITY_ENABLED else 'désactivé'}, "
        "voir docs/evaluation.md)",
    )
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_RERANK_ENABLED,
        help="reranking des candidats hybrides par cross-encoder "
        f"(défaut : {'activé' if DEFAULT_RERANK_ENABLED else 'désactivé'}, "
        "voir docs/evaluation.md)",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
        help="candidats hybrides avant reranking (défaut : 10)",
    )
    parser.add_argument(
        "--sentence-gate",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_SENTENCE_GATE_ENABLED,
        help="vérification phrase par phrase (étape 6, désactivée par "
        "défaut, voir docs/evaluation.md)",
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
    # Une seule instance du cross-encoder pour le gate et le reranking.
    scorer = (
        FastEmbedAnswerabilityScorer()
        if (args.answerability or args.rerank or args.sentence_gate)
        else None
    )
    app = create_app(
        index,
        FastEmbedEmbedder(),
        answerability_scorer=scorer if (args.answerability or args.sentence_gate) else None,
        rerank_scorer=scorer if args.rerank else None,
        candidate_k=args.candidate_k,
        sentence_threshold=DEFAULT_SENTENCE_THRESHOLD if args.sentence_gate else None,
    )
    gate = (
        "répondabilité (cross-encoder)" if args.answerability else "cosinus 0,36"
    )
    rerank = f", reranking top-{args.candidate_k} -> top-5" if args.rerank else ""
    print(
        f"{len(index)} chunks indexés, gate de refus : {gate}{rerank}. "
        f"Chat : http://{args.host}:{args.port}/"
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
