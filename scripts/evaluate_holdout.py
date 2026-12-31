"""Mesure la chaîne par défaut sur le jeu de test vierge v2 (étape 7).

Usage :
    PYTHONPATH=src python3 scripts/evaluate_holdout.py \
        --output docs/evaluation-test-v2.md

Le jeu `data/eval/questions-test-v2.jsonl` (40 questions : 32 dans le
corpus en reformulations/scénarios, 8 pièges proches du sujet) a été
écrit et figé le 2026-12-31 avant sa première mesure. Ce script ne
règle rien : il fait tourner la chaîne par défaut telle quelle
(recherche hybride, candidats top-10 reclassés par le cross-encoder,
gate de répondabilité au seuil gelé -3,443, contexte cosinus 0,20,
génération extractive, vérification phrase désactivée) et rapporte les
chiffres, quels qu'ils soient. Ajuster un paramètre après avoir lu ce
rapport rendrait le jeu non vierge : la suite se déciderait alors sur
un nouveau jeu.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from rag_assistant.answerability import FastEmbedAnswerabilityScorer
from rag_assistant.embeddings import FastEmbedEmbedder
from rag_assistant.evaluation import evaluate, format_holdout_report, load_dataset
from rag_assistant.reranking import DEFAULT_CANDIDATE_K

from evaluate import build_index

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "eval" / "questions-test-v2.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5, help="passages récupérés")
    parser.add_argument("--output", type=Path, help="écrire le rapport Markdown ici")
    args = parser.parse_args()

    dataset_sha256 = hashlib.sha256(DATASET.read_bytes()).hexdigest()
    cases = load_dataset(DATASET)
    embedder = FastEmbedEmbedder()
    index = build_index(embedder)
    scorer = FastEmbedAnswerabilityScorer()
    print(
        f"Corpus : {len(index)} chunks, jeu v2 : {len(cases)} questions, "
        f"SHA-256 {dataset_sha256}"
    )

    metrics, results = evaluate(
        index,
        embedder,
        cases,
        k=args.k,
        answerability_scorer=scorer,
        rerank_scorer=scorer,
        candidate_k=DEFAULT_CANDIDATE_K,
    )
    print(
        f"[TEST V2 VIERGE, chaîne par défaut] hit@1 {metrics.hit_at_1:.3f}  "
        f"hit@{args.k} {metrics.hit_at_k:.3f}  MRR {metrics.mrr:.3f}  "
        f"refus P {metrics.refusal_precision:.3f} "
        f"R {metrics.refusal_recall:.3f} F1 {metrics.refusal_f1:.3f}  "
        f"réponses à tort {metrics.false_answers}, "
        f"refus à tort {metrics.false_refusals}  "
        f"réponses exactes {metrics.answer_accuracy:.3f}  "
        f"citations exactes {metrics.citation_accuracy:.3f}"
    )
    for result in results:
        expected = result.case.expected_source or "hors corpus"
        ce = (
            "—"
            if result.answerability_score is None
            else f"{result.answerability_score:.3f}"
        )
        print(
            f"  {'refus  ' if result.refused else 'réponse'}  "
            f"rang {result.rank or '—'}  répondabilité {ce}  "
            f"exacte {result.answer_ok}  [{expected}] {result.case.question}"
        )

    if args.output:
        report = format_holdout_report(
            metrics, results, args.k, len(index), dataset_sha256
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"\nRapport écrit : {args.output}")


if __name__ == "__main__":
    main()
