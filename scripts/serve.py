"""Lancer l'API + interface de chat sur http://127.0.0.1:8000

Usage :
    PYTHONPATH=src python3 scripts/build_index.py   # une fois, pour l'index
    PYTHONPATH=src python3 scripts/serve.py
    # puis ouvrir http://127.0.0.1:8000 (chat) ou /docs (doc interactive)

Le chargement lourd (index sauvegardé + modèle d'embeddings multilingue) se
fait ici, une seule fois au démarrage, et l'application construite par
`create_app` le réutilise pour chaque requête : ré-embedder les documents ou
recharger le modèle à chaque question serait le vrai gaspillage.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

from rag_assistant.api import create_app
from rag_assistant.embeddings import FastEmbedEmbedder
from rag_assistant.index import VectorIndex

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_DIR = ROOT / "data" / "index"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sert l'API RAG et l'interface de chat."
    )
    parser.add_argument("--host", default="127.0.0.1", help="défaut : 127.0.0.1")
    parser.add_argument("--port", type=int, default=8000, help="défaut : 8000")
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
    app = create_app(index, FastEmbedEmbedder())
    print(f"{len(index)} chunks indexés. Chat : http://{args.host}:{args.port}/")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
