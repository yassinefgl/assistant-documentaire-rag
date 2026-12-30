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

Phase 3, étape 4 : `--answerability` / `--no-answerability` choisit le
gate de refus. Activé, un cross-encoder multilingue local note chaque
passage récupéré et le refus compare le meilleur score au seuil calibré
(`answerability.py`) ; désactivé, l'ancien seuil cosinus 0,36 décide.
Le défaut suit la règle d'activation fixée avant mesure, notée dans
`docs/evaluation.md`. Le premier usage avec le gate télécharge le modèle
(~0,57 Go, mis en cache ensuite).

Phase 3, étape 5 : `--rerank` / `--no-rerank` re-classe des candidats
hybrides plus larges (`--candidate-k`, défaut 10) par le même
cross-encoder avant de garder le top-k final ; le défaut suit la règle
d'activation fixée avant mesure (`docs/evaluation.md`). Gate et
reranking partagent la même instance du modèle, et les scores du
reranking sont réutilisés par le gate : un seul passage.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag_assistant.answerability import (
    DEFAULT_ANSWERABILITY_ENABLED,
    DEFAULT_ANSWERABILITY_THRESHOLD,
    DEFAULT_SENTENCE_GATE_ENABLED,
    DEFAULT_SENTENCE_THRESHOLD,
    AnswerabilityScorer,
    FastEmbedAnswerabilityScorer,
)
from rag_assistant.embeddings import Embedder, FastEmbedEmbedder
from rag_assistant.generation import answer_question
from rag_assistant.index import VectorIndex
from rag_assistant.refusal import (
    DEFAULT_CONTEXT_THRESHOLD,
    DEFAULT_REFUSAL_THRESHOLD,
)
from rag_assistant.reranking import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_RERANK_ENABLED,
    search_with_reranking,
)
from rag_assistant.retrieval import search_chunks

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_DIR = ROOT / "data" / "index"


def main(
    argv: list[str] | None = None,
    embedder: Embedder | None = None,
    answerability_scorer: AnswerabilityScorer | None = None,
) -> int:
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
        "--answerability",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ANSWERABILITY_ENABLED,
        help="gate de refus par cross-encoder de répondabilité "
        f"(défaut : {'activé' if DEFAULT_ANSWERABILITY_ENABLED else 'désactivé'}, "
        "voir docs/evaluation.md)",
    )
    parser.add_argument(
        "--answerability-threshold",
        type=float,
        default=DEFAULT_ANSWERABILITY_THRESHOLD,
        help="score cross-encoder minimal du meilleur passage pour répondre",
    )
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_RERANK_ENABLED,
        help="reclasser les candidats hybrides par cross-encoder avant "
        "le top-k final "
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
        help="vérification phrase par phrase en plus du gate passage "
        "(étape 6, désactivée par défaut : marge de calibration quasi "
        "nulle, voir docs/evaluation.md)",
    )
    parser.add_argument(
        "--sentence-threshold",
        type=float,
        default=DEFAULT_SENTENCE_THRESHOLD,
        help="score cross-encoder minimal de la meilleure phrase",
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
    # Le scorer est injectable pour les tests (faux scorer, sans
    # télécharger le modèle) ; en usage réel avec le gate ou le
    # reranking activé, c'est le cross-encoder multilingue local,
    # chargé paresseusement. Une seule instance pour les deux usages.
    scorer = answerability_scorer
    if (args.answerability or args.rerank or args.sentence_gate) and scorer is None:
        scorer = FastEmbedAnswerabilityScorer()
    # L'embedder est injectable pour les tests (baseline lexicale, sans
    # télécharger le modèle) ; en usage réel, c'est le modèle multilingue.
    if args.rerank:
        results = search_with_reranking(
            index,
            embedder or FastEmbedEmbedder(),
            question,
            scorer,
            k=args.k,
            candidate_k=args.candidate_k,
        )
    else:
        results = search_chunks(
            index, embedder or FastEmbedEmbedder(), question, k=args.k
        )
    answer = answer_question(
        question,
        results,
        threshold=args.threshold,
        context_threshold=args.context_threshold,
        answerability_scorer=scorer if (args.answerability or args.sentence_gate) else None,
        answerability_threshold=args.answerability_threshold,
        sentence_threshold=args.sentence_threshold if args.sentence_gate else None,
    )
    print(answer.text)
    if answer.answerability_score is not None:
        # Transparence du gate, sur stderr pour ne pas polluer la réponse.
        print(
            f"[répondabilité : meilleur score {answer.answerability_score:.3f}, "
            f"seuil {answer.answerability_threshold:.3f}, "
            f"meilleur cosinus {answer.best_score:.3f}"
            + (
                f", meilleure phrase {answer.sentence_score:.3f}, "
                f"seuil phrase {answer.sentence_threshold:.3f}"
                if answer.sentence_score is not None
                else ""
            )
            + "]",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
