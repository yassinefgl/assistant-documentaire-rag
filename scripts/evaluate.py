"""Évalue le système sur le jeu de questions étiquetées et calibre le seuil.

Usage :
    PYTHONPATH=src python3 scripts/evaluate.py
    PYTHONPATH=src python3 scripts/evaluate.py --output docs/evaluation.md

Reconstruit l'index en mémoire depuis data/sample/ (même corpus que
build_index.py, pour ne jamais évaluer un index périmé), fait tourner la
vraie chaîne sur data/eval/questions.jsonl, affiche les métriques au seuil
par défaut puis au seuil calibré, et écrit le rapport Markdown si demandé.

Depuis la phase 2, chaque brique est jugée avant/après au même seuil de
refus : l'étape 1 comparait sémantique seule et hybride, l'étape 2 compare
le contexte couplé au seuil de refus (ancien comportement) et le contexte
découplé à 0,20. Étape 3 : calibration et mesure séparées — on calibre
uniquement sur les 40 questions de calibration, et on mesure sur les
40 questions de test aux seuils gelés, sans jamais régler sur le test.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rag_assistant.documents import chunk_document, load_document
from rag_assistant.embeddings import FastEmbedEmbedder
from rag_assistant.evaluation import (
    calibrate_threshold,
    evaluate,
    format_report,
    load_dataset,
    split_dataset,
)
from rag_assistant.index import VectorIndex
from rag_assistant.refusal import (
    DEFAULT_CONTEXT_THRESHOLD,
    DEFAULT_REFUSAL_THRESHOLD,
)

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "data" / "sample"
DATASET = ROOT / "data" / "eval" / "questions.jsonl"


def build_index(embedder: FastEmbedEmbedder) -> VectorIndex:
    chunks = []
    for path in sorted(SAMPLE_DIR.iterdir()):
        if path.suffix.lower() in {".md", ".txt", ".pdf"}:
            chunks.extend(chunk_document(load_document(path)))
    index = VectorIndex()
    index.add(chunks, embedder.embed([chunk.text for chunk in chunks]))
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5, help="passages récupérés")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_REFUSAL_THRESHOLD,
        help="seuil de refus évalué en premier",
    )
    parser.add_argument(
        "--context-threshold",
        type=float,
        default=DEFAULT_CONTEXT_THRESHOLD,
        help="seuil de contexte découplé évalué (défaut : 0,20)",
    )
    parser.add_argument("--output", type=Path, help="écrire le rapport Markdown ici")
    args = parser.parse_args()

    cases = load_dataset(DATASET)
    calibration_cases, test_cases = split_dataset(cases)
    embedder = FastEmbedEmbedder()
    index = build_index(embedder)
    print(
        f"Corpus : {len(index)} chunks, jeu : {len(cases)} questions "
        f"({len(calibration_cases)} calibration, {len(test_cases)} test)"
    )

    # Avant (étape 2) : contexte couplé au seuil de refus.
    baseline_metrics, _ = evaluate(
        index,
        embedder,
        calibration_cases,
        k=args.k,
        threshold=args.threshold,
        context_threshold=args.threshold,
    )
    metrics, results = evaluate(
        index,
        embedder,
        calibration_cases,
        k=args.k,
        threshold=args.threshold,
        context_threshold=args.context_threshold,
    )
    calibrated = calibrate_threshold(results)
    calibrated_metrics, _ = evaluate(
        index, embedder, calibration_cases, k=args.k, threshold=calibrated
    )
    # Mesure honnête : jeu de test, seuils gelés, aucun réglage dessus.
    test_metrics, test_results = evaluate(
        index,
        embedder,
        test_cases,
        k=args.k,
        threshold=args.threshold,
        context_threshold=args.context_threshold,
    )

    for label, m in (
        (f"contexte couplé ≥ {baseline_metrics.context_threshold:.3f}, "
         f"refus {baseline_metrics.threshold:.3f}", baseline_metrics),
        (f"contexte découplé ≥ {metrics.context_threshold:.3f}, "
         f"refus {metrics.threshold:.3f}", metrics),
        (f"calibration, seuil calibré {calibrated_metrics.threshold:.3f}",
         calibrated_metrics),
        (f"TEST, seuils gelés refus {test_metrics.threshold:.3f} "
         f"contexte {test_metrics.context_threshold:.3f}", test_metrics),
    ):
        print(
            f"[{label}] hit@1 {m.hit_at_1:.3f}  hit@{args.k} {m.hit_at_k:.3f}  "
            f"MRR {m.mrr:.3f}  refus P {m.refusal_precision:.3f} "
            f"R {m.refusal_recall:.3f} F1 {m.refusal_f1:.3f}  "
            f"réponses à tort {m.false_answers}, refus à tort {m.false_refusals}  "
            f"réponses exactes {m.answer_accuracy:.3f}  "
            f"citations exactes {m.citation_accuracy:.3f}"
        )

    print("\nDétail calibration (score, décision, rang du bon document) :")
    for result in results:
        expected = result.case.expected_source or "hors corpus"
        score = "—" if result.best_score is None else f"{result.best_score:.3f}"
        print(
            f"  {score}  {'refus  ' if result.refused else 'réponse'}  "
            f"rang {result.rank or '—'}  [{expected}] {result.case.question}"
        )

    print("\nDétail TEST (seuils gelés) :")
    for result in test_results:
        expected = result.case.expected_source or "hors corpus"
        score = "—" if result.best_score is None else f"{result.best_score:.3f}"
        print(
            f"  {score}  {'refus  ' if result.refused else 'réponse'}  "
            f"rang {result.rank or '—'}  [{expected}] {result.case.question}"
        )

    if args.output:
        report = format_report(
            metrics, results, args.k, calibrated, calibrated_metrics, len(index),
            baseline_metrics=baseline_metrics,
            test_metrics=test_metrics,
            test_results=test_results,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"\nRapport écrit : {args.output}")


if __name__ == "__main__":
    main()
