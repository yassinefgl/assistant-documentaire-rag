"""Évalue le système sur le jeu de questions étiquetées et calibre le seuil.

Usage :
    PYTHONPATH=src python3 scripts/evaluate.py
    PYTHONPATH=src python3 scripts/evaluate.py --output docs/evaluation.md

Reconstruit l'index en mémoire depuis data/sample/ (même corpus que
build_index.py, pour ne jamais évaluer un index périmé), fait tourner la
vraie chaîne sur data/eval/questions.jsonl, affiche les métriques au seuil
par défaut puis au seuil calibré, et écrit le rapport Markdown si demandé.

Depuis la phase 2, chaque brique est jugée avant/après à recherche et
contexte inchangés : l'étape 1 comparait sémantique seule et hybride,
l'étape 2 le contexte couplé au seuil de refus (ancien comportement) et
le contexte découplé à 0,20. Étape 3 : calibration et mesure séparées —
on calibre uniquement sur les 40 questions de calibration, et on mesure
sur les 40 questions de test aux seuils gelés, sans jamais régler sur le
test.

Phase 3, étape 4 : le contrôle de répondabilité par modèle
(cross-encoder local, `answerability.py`) est jugé contre l'ancien gate
cosinus. Scores calculés une fois par question ; seuil calibré sur la
calibration uniquement (balayage, optimum F1, candidat médian, arrondi
à 3 décimales), gelé, puis mesuré sur le test. Activation par défaut
selon la règle fixée avant mesure : F1 du refus sur la calibration
strictement meilleur que l'ancien et refus à tort pas plus nombreux que
l'ancien. `--no-answerability` saute la brique (pas de téléchargement du
modèle ~0,57 Go) et régénère l'ancien rapport.

Phase 3, étape 5 : le reranking par cross-encoder est jugé contre la
chaîne de l'étape 4, à gate et seuil gelé inchangés : candidats hybrides
top-10 (fixé avant mesure, `--candidate-k`) reclassés, top-5 final.
Activation par défaut selon la règle fixée avant mesure sur la
calibration seule : MRR strictement meilleur, hit@5 et F1 du refus sans
baisse, refus à tort pas plus nombreux. `--no-rerank` saute la brique.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rag_assistant.answerability import (
    DEFAULT_ANSWERABILITY_ENABLED,
    DEFAULT_ANSWERABILITY_THRESHOLD,
    DEFAULT_SENTENCE_GATE_ENABLED,
    DEFAULT_SENTENCE_THRESHOLD,
    FastEmbedAnswerabilityScorer,
)
from rag_assistant.documents import chunk_document, load_document
from rag_assistant.embeddings import FastEmbedEmbedder
from rag_assistant.evaluation import (
    calibrate_answerability_threshold,
    calibrate_sentence_threshold,
    calibrate_threshold,
    evaluate,
    format_report,
    load_dataset,
    replay_answerability,
    split_dataset,
)
from rag_assistant.index import VectorIndex
from rag_assistant.refusal import (
    DEFAULT_CONTEXT_THRESHOLD,
    DEFAULT_REFUSAL_THRESHOLD,
)
from rag_assistant.reranking import DEFAULT_CANDIDATE_K, DEFAULT_RERANK_ENABLED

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
    parser.add_argument(
        "--answerability",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="évaluer aussi le gate de répondabilité par modèle "
        "(défaut : oui ; --no-answerability pour l'ancien rapport seul)",
    )
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="évaluer aussi le reranking par cross-encoder "
        "(défaut : oui ; --no-rerank pour sauter la brique)",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
        help="candidats hybrides avant reranking (défaut : 10, fixé avant mesure)",
    )
    parser.add_argument(
        "--sentence-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="évaluer aussi la vérification phrase par phrase (étape 6 ; "
        "--no-sentence-gate pour sauter la brique)",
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

    # Phase 3, étape 4 : gate répondabilité contre ancien gate cosinus.
    # Calibration d'abord, sans regarder le test : scores calculés une
    # fois par question (seuil -infini = tout passe, réponses calculées),
    # seuil calibré sur ces scores, métriques rejouées au seuil gelé.
    ce_metrics = ce_results = ce_test_metrics = ce_test_results = None
    ce_enabled = None
    ce_threshold = None
    if args.answerability:
        scorer = FastEmbedAnswerabilityScorer()
        _, ce_scored_results = evaluate(
            index,
            embedder,
            calibration_cases,
            k=args.k,
            threshold=args.threshold,
            context_threshold=args.context_threshold,
            answerability_scorer=scorer,
            answerability_threshold=float("-inf"),
        )
        ce_threshold = round(
            calibrate_answerability_threshold(ce_scored_results), 3
        )
        ce_metrics, ce_results = replay_answerability(
            ce_scored_results,
            ce_threshold,
            cosine_threshold=args.threshold,
            context_threshold=args.context_threshold,
        )
        # Règle d'activation fixée avant mesure, sur la calibration seule.
        ce_enabled = (
            ce_metrics.refusal_f1 > metrics.refusal_f1
            and ce_metrics.false_refusals <= metrics.false_refusals
        )
        # Seuil gelé, puis mesure sur le test (scores calculés une fois).
        ce_test_metrics, ce_test_results = evaluate(
            index,
            embedder,
            test_cases,
            k=args.k,
            threshold=args.threshold,
            context_threshold=args.context_threshold,
            answerability_scorer=scorer,
            answerability_threshold=ce_threshold,
        )
        if ce_threshold != DEFAULT_ANSWERABILITY_THRESHOLD or (
            ce_enabled != DEFAULT_ANSWERABILITY_ENABLED
        ):
            print(
                "ATTENTION : constantes du code à mettre à jour — seuil "
                f"calibré {ce_threshold:.3f} (code : "
                f"{DEFAULT_ANSWERABILITY_THRESHOLD:.3f}), activation par "
                f"défaut selon la règle : {ce_enabled} (code : "
                f"{DEFAULT_ANSWERABILITY_ENABLED})"
            )

    # Phase 3, étape 5 : reranking contre chaîne de l'étape 4, même
    # gate au même seuil gelé. Calibration d'abord pour la règle
    # d'activation fixée avant mesure ; le test ensuite, sans réglage.
    rr_metrics = rr_results = rr_test_metrics = rr_test_results = None
    rr_enabled = None
    if args.answerability and args.rerank:
        rr_metrics, rr_results = evaluate(
            index,
            embedder,
            calibration_cases,
            k=args.k,
            threshold=args.threshold,
            context_threshold=args.context_threshold,
            answerability_scorer=scorer,
            answerability_threshold=ce_threshold,
            rerank_scorer=scorer,
            candidate_k=args.candidate_k,
        )
        # Règle d'activation fixée avant mesure, sur la calibration seule.
        rr_enabled = (
            rr_metrics.mrr > ce_metrics.mrr
            and rr_metrics.hit_at_k >= ce_metrics.hit_at_k
            and rr_metrics.refusal_f1 >= ce_metrics.refusal_f1
            and rr_metrics.false_refusals <= ce_metrics.false_refusals
        )
        rr_test_metrics, rr_test_results = evaluate(
            index,
            embedder,
            test_cases,
            k=args.k,
            threshold=args.threshold,
            context_threshold=args.context_threshold,
            answerability_scorer=scorer,
            answerability_threshold=ce_threshold,
            rerank_scorer=scorer,
            candidate_k=args.candidate_k,
        )
        if rr_enabled != DEFAULT_RERANK_ENABLED:
            print(
                "ATTENTION : constante du code à mettre à jour — "
                "activation du reranking par défaut selon la règle : "
                f"{rr_enabled} (code : {DEFAULT_RERANK_ENABLED})"
            )

    # Phase 3, étape 6 : vérification phrase par phrase contre la
    # chaîne de l'étape 5. Calibration d'abord : scores phrase calculés
    # une fois (seuil phrase -infini = tout passe), seuil calibré sur la
    # calibration, marge de séparation mesurée, règle d'activation
    # fixée sur la calibration seule (marge au moins égale aux 0,24 du
    # gate passage et F1 parfait). Test ensuite, seuil gelé.
    sent_metrics = sent_results = sent_test_metrics = sent_test_results = None
    sent_enabled = None
    sent_threshold = None
    sent_margin = None
    if args.answerability and args.rerank and args.sentence_gate:
        _, sent_scored_results = evaluate(
            index,
            embedder,
            calibration_cases,
            k=args.k,
            threshold=args.threshold,
            context_threshold=args.context_threshold,
            answerability_scorer=scorer,
            answerability_threshold=ce_threshold,
            rerank_scorer=scorer,
            candidate_k=args.candidate_k,
            sentence_threshold=float("-inf"),
        )
        sent_threshold = round(
            calibrate_sentence_threshold(sent_scored_results), 3
        )
        valid_scores = [
            r.sentence_score for r in sent_scored_results
            if r.case.in_corpus and r.sentence_score is not None
        ]
        trap_scores = [
            r.sentence_score for r in sent_scored_results
            if not r.case.in_corpus and r.sentence_score is not None
        ]
        sent_margin = min(valid_scores) - max(trap_scores)
        sent_metrics, sent_results = replay_answerability(
            sent_scored_results,
            ce_threshold,
            cosine_threshold=args.threshold,
            context_threshold=args.context_threshold,
            sentence_threshold=sent_threshold,
        )
        sent_enabled = (
            sent_margin >= 0.24 and sent_metrics.refusal_f1 == 1.0
        )
        sent_test_metrics, sent_test_results = evaluate(
            index,
            embedder,
            test_cases,
            k=args.k,
            threshold=args.threshold,
            context_threshold=args.context_threshold,
            answerability_scorer=scorer,
            answerability_threshold=ce_threshold,
            rerank_scorer=scorer,
            candidate_k=args.candidate_k,
            sentence_threshold=sent_threshold,
        )
        if sent_threshold != DEFAULT_SENTENCE_THRESHOLD or (
            sent_enabled != DEFAULT_SENTENCE_GATE_ENABLED
        ):
            print(
                "ATTENTION : constantes du code à mettre à jour — seuil "
                f"phrase calibré {sent_threshold:.3f} (code : "
                f"{DEFAULT_SENTENCE_THRESHOLD:.3f}), activation par "
                f"défaut selon la règle : {sent_enabled} (code : "
                f"{DEFAULT_SENTENCE_GATE_ENABLED})"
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
    ) + tuple(
        (label, m)
        for label, m in (
            (f"calibration, gate répondabilité seuil {ce_threshold or 0:.3f}",
             ce_metrics),
            (f"TEST, gate répondabilité seuil gelé {ce_threshold or 0:.3f}",
             ce_test_metrics),
            (f"calibration, reranking top-{args.candidate_k} -> top-{args.k}",
             rr_metrics),
            (f"TEST, reranking top-{args.candidate_k} -> top-{args.k}",
             rr_test_metrics),
            (f"calibration, vérification phrase seuil {sent_threshold or 0:.3f}",
             sent_metrics),
            (f"TEST, vérification phrase seuil gelé {sent_threshold or 0:.3f}",
             sent_test_metrics),
        )
        if m is not None
    ):
        print(
            f"[{label}] hit@1 {m.hit_at_1:.3f}  hit@{args.k} {m.hit_at_k:.3f}  "
            f"MRR {m.mrr:.3f}  refus P {m.refusal_precision:.3f} "
            f"R {m.refusal_recall:.3f} F1 {m.refusal_f1:.3f}  "
            f"réponses à tort {m.false_answers}, refus à tort {m.false_refusals}  "
            f"réponses exactes {m.answer_accuracy:.3f}  "
            f"citations exactes {m.citation_accuracy:.3f}"
        )

    ce_by_question = {
        r.case.question: r for r in (ce_results or []) + (ce_test_results or [])
    }
    rr_by_question = {
        r.case.question: r for r in (rr_results or []) + (rr_test_results or [])
    }

    def detail(result) -> str:
        expected = result.case.expected_source or "hors corpus"
        score = "—" if result.best_score is None else f"{result.best_score:.3f}"
        line = (
            f"  cos {score}  {'refus  ' if result.refused else 'réponse'}  "
            f"rang {result.rank or '—'}  [{expected}] {result.case.question}"
        )
        ce = ce_by_question.get(result.case.question)
        if ce is not None and ce.answerability_score is not None:
            line += (
                f"  | répondabilité {ce.answerability_score:.3f} -> "
                f"{'refus' if ce.refused else 'réponse'}"
            )
        rr = rr_by_question.get(result.case.question)
        if rr is not None:
            line += f"  | rang après reranking {rr.rank or '—'}"
        return line

    print("\nDétail calibration (score, décision, rang du bon document) :")
    for result in results:
        print(detail(result))

    print("\nDétail TEST (seuils gelés) :")
    for result in test_results:
        print(detail(result))

    if ce_enabled is not None:
        print(
            "\nGate répondabilité : seuil calibré sur la calibration "
            f"{ce_threshold:.3f}, activation par défaut selon la règle "
            f"fixée avant mesure : {'oui' if ce_enabled else 'non'}"
        )
    if sent_enabled is not None:
        print(
            "Vérification phrase : seuil calibré sur la calibration "
            f"{sent_threshold:.3f}, marge de calibration "
            f"{sent_margin:.3f}, activation par défaut selon la règle "
            f"fixée sur la calibration seule : "
            f"{'oui' if sent_enabled else 'non'}"
        )
    if rr_enabled is not None:
        print(
            f"Reranking top-{args.candidate_k} -> top-{args.k} : "
            "activation par défaut selon la règle fixée avant mesure "
            f"(calibration seule) : {'oui' if rr_enabled else 'non'}"
        )

    if args.output:
        report = format_report(
            metrics, results, args.k, calibrated, calibrated_metrics, len(index),
            baseline_metrics=baseline_metrics,
            test_metrics=test_metrics,
            test_results=test_results,
            answerability_metrics=ce_metrics,
            answerability_results=ce_results,
            answerability_test_metrics=ce_test_metrics,
            answerability_test_results=ce_test_results,
            answerability_enabled_default=ce_enabled,
            rerank_metrics=rr_metrics,
            rerank_results=rr_results,
            rerank_test_metrics=rr_test_metrics,
            rerank_test_results=rr_test_results,
            rerank_enabled_default=rr_enabled,
            candidate_k=args.candidate_k,
            sentence_metrics=sent_metrics,
            sentence_results=sent_results,
            sentence_test_metrics=sent_test_metrics,
            sentence_test_results=sent_test_results,
            sentence_enabled_default=sent_enabled,
            sentence_calibration_margin=sent_margin,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"\nRapport écrit : {args.output}")


if __name__ == "__main__":
    main()
