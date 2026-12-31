"""Évaluation mesurée du système, et calibration du seuil de refus.

Étape 6 du projet. Jusqu'ici, les choix (seuil de refus 0,20 en tête)
reposaient sur quelques exemples mesurés à la main. Ici on évalue sur un jeu
de questions étiquetées (`data/eval/questions.jsonl`) : 40 questions, dont
32 dont la réponse est dans le corpus (avec le document et la page attendus,
et les termes que la réponse doit contenir) et 8 hors corpus, pour
lesquelles la seule bonne réponse est le refus.

Métriques calculées, chacune répond à une question précise :

- Recherche : `hit@1` (le bon document est-il en tête ?), `hit@k` (est-il
  dans les k passages récupérés ?) et `MRR` (à quel rang moyen arrive-t-il ?
  1/rang, donc 1,0 = toujours premier). Sans bonne recherche, aucune
  génération ne peut sauver la réponse.
- Refus : précision / rappel / F1 de la décision « refuser », traitée comme
  une classification binaire. Répondre hors corpus (faux négatif du refus)
  est l'erreur dangereuse : c'est là que naissent les hallucinations.
- Réponse : part des questions valides dont la réponse contient les termes
  attendus, et part dont la citation pointe sur le bon document. Vérification
  automatique simple (sous-chaînes normalisées), pas un juge LLM : elle rate
  les reformulations, mais elle est reproductible et sans coût.

Calibration et mesure séparées (phase 2, étape 3) : le jeu compte
80 questions. Les 40 premières (`split="calibration"`) sont celles qui ont
servi à régler les seuils 0,36 / 0,20 aux étapes précédentes ; les
40 suivantes (`split="test"`, ajoutées le 2026-12-26) n'ont jamais servi
à aucun réglage. On calibre donc uniquement sur le jeu de calibration,
et on mesure sur le jeu de test aux seuils gelés : c'est ce chiffre-là
qui est honnête, même s'il est moins flatteur. Limite qui reste : les
questions de test sont écrites par l'auteur du projet à partir du même
corpus fictif, pas par de vrais utilisateurs.

Phase 3, étape 4 : le contrôle de répondabilité par modèle
(`answerability.py`) est jugé avant/après contre l'ancien gate cosinus,
même recherche, même contexte, même génération. Le seuil cross-encoder
est calibré sur la calibration uniquement (balayage, optimum F1,
candidat médian), gelé, puis mesuré sur le test. Limite nouvelle à
annoncer : le jeu de test avait déjà motivé le choix de cette brique
(son F1 refus de 0,200 est la raison d'être de l'étape), donc il n'est
plus vierge pour le choix d'architecture, même si aucun seuil n'y a été
réglé. Les scores cross-encoder sont calculés une fois par question :
la calibration rejoue les décisions à partir des scores enregistrés
(`replay_answerability`) au lieu de relancer le modèle à chaque seuil.

Phase 3, étape 5 : le reranking par cross-encoder (`reranking.py`) est
jugé avant/après contre la chaîne de l'étape 4, à gate, seuil gelé,
contexte et génération inchangés : seule la composition du top-k final
change (candidats hybrides top-10 reclassés, top-5 gardés). Nombre de
candidats fixé avant mesure ; activation par défaut selon la règle
fixée avant mesure sur la calibration seule (voir `reranking.py`) ;
le test est mesuré ensuite, sans aucun réglage. Même limite qu'à
l'étape 4 : le défaut corrigé (question hors du top-5) a été vu sur le
test, qui n'est donc pas vierge pour le choix de cette brique.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .answerability import (
    DEFAULT_ANSWERABILITY_THRESHOLD,
    DEFAULT_SENTENCE_THRESHOLD,
    AnswerabilityScorer,
)
from .embeddings import Embedder
from .generation import answer_question
from .index import VectorIndex
from .refusal import DEFAULT_CONTEXT_THRESHOLD, DEFAULT_REFUSAL_THRESHOLD
from .reranking import DEFAULT_CANDIDATE_K, search_with_reranking
from .retrieval import search_chunks


@dataclass(frozen=True)
class EvalCase:
    """Une question étiquetée du jeu d'évaluation."""

    question: str
    expected_source: str | None  # document attendu, None = hors corpus
    expected_page: int | None = None
    expected_terms: tuple[str, ...] = ()  # termes que la réponse doit contenir
    split: str = "calibration"  # "calibration" (réglage) ou "test" (mesure)

    @property
    def in_corpus(self) -> bool:
        return self.expected_source is not None


@dataclass(frozen=True)
class CaseResult:
    """Ce que le système a fait sur une question, pour le rapport détaillé."""

    case: EvalCase
    best_score: float | None
    refused: bool
    rank: int | None  # rang du bon document dans le top-k, None si absent/hors corpus
    answer_ok: bool | None  # termes attendus présents, None si hors corpus
    citation_ok: bool | None  # bonne citation, None si hors corpus
    top_source: str | None  # document classé premier par la recherche
    # Meilleur score cross-encoder (phase 3), None si le gate cosinus a
    # décidé ou si aucun passage n'a été récupéré.
    answerability_score: float | None = None
    # Meilleur score phrase (étape 6), None si non demandé.
    sentence_score: float | None = None


@dataclass(frozen=True)
class Metrics:
    """Les chiffres du rapport, pour des seuils de refus/contexte donnés."""

    threshold: float
    context_threshold: float  # seuil de contexte effectivement appliqué
    n_questions: int
    n_in_corpus: int
    n_out_of_corpus: int
    hit_at_1: float
    hit_at_k: float
    mrr: float
    refusal_precision: float
    refusal_recall: float
    refusal_f1: float
    false_answers: int  # répondu alors qu'il fallait refuser (dangereux)
    false_refusals: int  # refusé alors que la réponse était dans le corpus
    answer_accuracy: float  # termes attendus présents dans la réponse
    citation_accuracy: float
    # Seuil de répondabilité appliqué (phase 3), None si gate cosinus.
    answerability_threshold: float | None = None
    sentence_threshold: float | None = None


def load_dataset(path: str | Path) -> list[EvalCase]:
    """Charge le jeu d'évaluation au format JSONL (une question par ligne)."""
    cases: list[EvalCase] = []
    for number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
            question = str(item["question"]).strip()
            source = item.get("expected_source")
            cases.append(
                EvalCase(
                    question=question,
                    expected_source=None if source is None else str(source),
                    expected_page=item.get("expected_page"),
                    expected_terms=tuple(item.get("expected_terms", ())),
                    split=str(item.get("split", "calibration")),
                )
            )
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"Ligne {number} du jeu d'évaluation invalide") from exc
        if not cases[-1].question:
            raise ValueError(f"Ligne {number} : question vide")
        if cases[-1].split not in {"calibration", "test"}:
            raise ValueError(f"Ligne {number} : split inconnu {cases[-1].split!r}")
    if not cases:
        raise ValueError("Jeu d'évaluation vide")
    return cases


def split_dataset(
    cases: list[EvalCase],
) -> tuple[list[EvalCase], list[EvalCase]]:
    """Sépare (calibration, test) : on règle sur l'un, on mesure sur l'autre.

    Le jeu de test ne doit jamais servir à choisir un seuil : dès qu'on
    ajuste un paramètre en regardant ses résultats, il devient un second
    jeu de calibration et le chiffre « honnête » disparaît.
    """
    calibration = [c for c in cases if c.split == "calibration"]
    test = [c for c in cases if c.split == "test"]
    return calibration, test


def _normalize(text: str) -> str:
    """Minuscules, sans accents : « Congés » et « conges » se comparent."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", ascii_text)


def evaluate(
    index: VectorIndex,
    embedder: Embedder,
    cases: list[EvalCase],
    k: int = 5,
    threshold: float = DEFAULT_REFUSAL_THRESHOLD,
    context_threshold: float = DEFAULT_CONTEXT_THRESHOLD,
    hybrid: bool = True,
    answerability_scorer: AnswerabilityScorer | None = None,
    answerability_threshold: float = DEFAULT_ANSWERABILITY_THRESHOLD,
    rerank_scorer: AnswerabilityScorer | None = None,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    sentence_threshold: float | None = None,
) -> tuple[Metrics, list[CaseResult]]:
    """Fait tourner la vraie chaîne (recherche + refus + génération) sur le jeu.

    Les paramètres servent aux mesures avant/après, à recherche et
    contexte inchangés : `hybrid=False` pour juger la recherche hybride
    (phase 2, étape 1), `context_threshold=threshold` pour juger le
    découplage du seuil de contexte (étape 2, l'ancien comportement
    couplé), `answerability_scorer` injecté pour juger le contrôle de
    répondabilité par modèle contre l'ancien gate cosinus (phase 3,
    étape 4). Avec un scorer, chaque question est notée une fois par le
    modèle et le meilleur score est enregistré dans `CaseResult`, ce qui
    permet de calibrer/rejouer les seuils sans relancer l'inférence.

    `rerank_scorer` injecté juge le reranking (phase 3, étape 5) :
    candidats hybrides top-`candidate_k` reclassés par le cross-encoder,
    top-`k` final gardé, puis même gate au même seuil gelé. Passer le
    même scorer que `answerability_scorer` : les scores du reranking
    sont réutilisés par le gate, un seul passage du modèle par question.
    hit@k/MRR portent alors sur le top-k final reclassé.
    """
    results: list[CaseResult] = []
    for case in cases:
        if rerank_scorer is not None:
            found = search_with_reranking(
                index,
                embedder,
                case.question,
                rerank_scorer,
                k=k,
                candidate_k=candidate_k,
                hybrid=hybrid,
            )
        else:
            found = search_chunks(
                index, embedder, case.question, k=k, hybrid=hybrid
            )
        answer = answer_question(
            case.question,
            found,
            threshold=threshold,
            context_threshold=context_threshold,
            answerability_scorer=answerability_scorer,
            answerability_threshold=answerability_threshold,
            sentence_threshold=sentence_threshold,
        )
        rank = None
        if case.in_corpus:
            for position, result in enumerate(found, start=1):
                chunk = result.chunk
                if chunk.source == case.expected_source and (
                    case.expected_page is None or chunk.page == case.expected_page
                ):
                    rank = position
                    break
        normalized_answer = _normalize(answer.text)
        results.append(
            CaseResult(
                case=case,
                best_score=answer.best_score,
                refused=answer.refused,
                rank=rank,
                answer_ok=(
                    None
                    if not case.in_corpus
                    else all(
                        _normalize(term) in normalized_answer
                        for term in case.expected_terms
                    )
                ),
                citation_ok=(
                    None
                    if not case.in_corpus
                    else any(
                        citation.startswith(f"[{case.expected_source},")
                        for citation in answer.citations
                    )
                ),
                top_source=found[0].chunk.source if found else None,
                answerability_score=answer.answerability_score,
                sentence_score=answer.sentence_score,
            )
        )
    # Avec le gate répondabilité, le contexte effectif est le seuil de
    # contexte tel quel (pas plafonné au seuil cosinus, qui ne décide
    # plus) ; sans scorer, l'ancien plafonnement de decide_refusal.
    effective_context = (
        context_threshold
        if answerability_scorer is not None
        else min(context_threshold, threshold)
    )
    return (
        _metrics(
            results,
            threshold,
            effective_context,
            answerability_threshold=(
                answerability_threshold
                if answerability_scorer is not None
                else None
            ),
            sentence_threshold=sentence_threshold,
        ),
        results,
    )


def _refusal_counts(results: list[CaseResult]) -> tuple[int, int, int]:
    """(vrais refus, réponses à tort, refus à tort) sur des résultats donnés."""
    true_refusals = sum(1 for r in results if r.refused and not r.case.in_corpus)
    false_answers = sum(1 for r in results if not r.refused and not r.case.in_corpus)
    false_refusals = sum(1 for r in results if r.refused and r.case.in_corpus)
    return true_refusals, false_answers, false_refusals


def _f1(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _metrics(
    results: list[CaseResult],
    threshold: float,
    context_threshold: float,
    answerability_threshold: float | None = None,
    sentence_threshold: float | None = None,
) -> Metrics:
    in_corpus = [r for r in results if r.case.in_corpus]
    n_in = len(in_corpus)
    true_refusals, false_answers, false_refusals = _refusal_counts(results)
    precision = (
        true_refusals / (true_refusals + false_refusals)
        if true_refusals + false_refusals
        else 0.0
    )
    recall = (
        true_refusals / (true_refusals + false_answers)
        if true_refusals + false_answers
        else 0.0
    )
    return Metrics(
        threshold=threshold,
        context_threshold=context_threshold,
        n_questions=len(results),
        n_in_corpus=n_in,
        n_out_of_corpus=len(results) - n_in,
        hit_at_1=sum(1 for r in in_corpus if r.rank == 1) / n_in if n_in else 0.0,
        hit_at_k=sum(1 for r in in_corpus if r.rank is not None) / n_in if n_in else 0.0,
        mrr=sum(1 / r.rank for r in in_corpus if r.rank) / n_in if n_in else 0.0,
        refusal_precision=precision,
        refusal_recall=recall,
        refusal_f1=_f1(precision, recall),
        false_answers=false_answers,
        false_refusals=false_refusals,
        answer_accuracy=(
            sum(1 for r in in_corpus if r.answer_ok) / n_in if n_in else 0.0
        ),
        citation_accuracy=(
            sum(1 for r in in_corpus if r.citation_ok) / n_in if n_in else 0.0
        ),
        answerability_threshold=answerability_threshold,
        sentence_threshold=sentence_threshold,
    )


def _calibrate_from_scores(
    scored: list[tuple[float, bool]], default: float
) -> float:
    """Seuil maximisant le F1 du refus, à partir de (score, dans le corpus).

    Candidats : les milieux entre scores triés (tout seuil entre deux
    scores voisins donne les mêmes décisions, le milieu est le plus
    robuste), plus un candidat sous le plus petit score et un au-dessus
    du plus grand. À F1 égal, on prend le candidat médian de
    l'intervalle optimal plutôt qu'un bord, pour garder de la marge des
    deux côtés. Même méthode pour le cosinus (étape 6) et pour le score
    cross-encoder (phase 3) : seule l'échelle du score change.
    """
    if not scored:
        return default
    scores = sorted({score for score, _ in scored})
    candidates = [scores[0] - 0.01]
    candidates += [(a + b) / 2 for a, b in zip(scores, scores[1:])]
    candidates.append(scores[-1] + 0.01)

    def f1_at(threshold: float) -> float:
        # Rejouer la décision de refus avec ce seuil, sans tout recalculer :
        # on répond si et seulement si le score atteint le seuil.
        true_refusals = sum(
            1 for score, in_corpus in scored if score < threshold and not in_corpus
        )
        false_answers = sum(
            1 for score, in_corpus in scored if score >= threshold and not in_corpus
        )
        false_refusals = sum(
            1 for score, in_corpus in scored if score < threshold and in_corpus
        )
        precision = (
            true_refusals / (true_refusals + false_refusals)
            if true_refusals + false_refusals
            else 0.0
        )
        recall = (
            true_refusals / (true_refusals + false_answers)
            if true_refusals + false_answers
            else 0.0
        )
        return _f1(precision, recall)

    best_f1 = max(f1_at(c) for c in candidates)
    optimal = [c for c in candidates if f1_at(c) == best_f1]
    return optimal[len(optimal) // 2]


def calibrate_threshold(results: list[CaseResult]) -> float:
    """Choisit le seuil cosinus qui maximise le F1 du refus (étape 6)."""
    scored = [
        (r.best_score, r.case.in_corpus)
        for r in results
        if r.best_score is not None
    ]
    return _calibrate_from_scores(scored, DEFAULT_REFUSAL_THRESHOLD)


def calibrate_answerability_threshold(results: list[CaseResult]) -> float:
    """Choisit le seuil cross-encoder qui maximise le F1 du refus (phase 3).

    À n'appeler que sur les résultats du jeu de *calibration* : calibrer
    sur le test détruirait la mesure honnête, comme pour le cosinus.
    """
    scored = [
        (r.answerability_score, r.case.in_corpus)
        for r in results
        if r.answerability_score is not None
    ]
    return _calibrate_from_scores(scored, DEFAULT_ANSWERABILITY_THRESHOLD)


def calibrate_sentence_threshold(results: list[CaseResult]) -> float:
    """Choisit le seuil phrase qui maximise le F1 du refus (étape 6).

    À n'appeler que sur la calibration, comme les autres seuils.
    """
    scored = [
        (r.sentence_score, r.case.in_corpus)
        for r in results
        if r.sentence_score is not None
    ]
    return _calibrate_from_scores(scored, DEFAULT_SENTENCE_THRESHOLD)


def replay_answerability(
    results: list[CaseResult],
    threshold: float,
    cosine_threshold: float = DEFAULT_REFUSAL_THRESHOLD,
    context_threshold: float = DEFAULT_CONTEXT_THRESHOLD,
    sentence_threshold: float | None = None,
) -> tuple[Metrics, list[CaseResult]]:
    """Rejoue le gate répondabilité à un autre seuil, sans relancer le modèle.

    Condition d'exactitude : `results` doit venir d'une évaluation où le
    gate laissait tout passer (seuil à -infini), donc où réponse et
    citation ont été calculées pour chaque question. Le contexte donné
    au générateur ne dépend pas du seuil de répondabilité (filtre cosinus
    0,20, repli sur le meilleur passage), donc une question qui répond à
    un seuil donné produit exactement la même réponse qu'au seuil
    -infini, et une question refusée ne contient ni les termes attendus
    ni la citation. Les scores cross-encoder, calculés une fois par
    question, suffisent donc à mesurer n'importe quel seuil.
    """
    replayed: list[CaseResult] = []
    for r in results:
        refused = (
            r.answerability_score is None or r.answerability_score < threshold
        )
        if sentence_threshold is not None:
            refused = refused or (
                r.sentence_score is None
                or r.sentence_score < sentence_threshold
            )
        replayed.append(
            CaseResult(
                case=r.case,
                best_score=r.best_score,
                refused=refused,
                rank=r.rank,
                answer_ok=(
                    None if not r.case.in_corpus else (r.answer_ok and not refused)
                ),
                citation_ok=(
                    None
                    if not r.case.in_corpus
                    else (r.citation_ok and not refused)
                ),
                top_source=r.top_source,
                answerability_score=r.answerability_score,
                sentence_score=r.sentence_score,
            )
        )
    return (
        _metrics(
            replayed,
            cosine_threshold,
            context_threshold,
            answerability_threshold=threshold,
            sentence_threshold=sentence_threshold,
        ),
        replayed,
    )


def _pct(value: float) -> str:
    return f"{value * 100:.1f} %".replace(".", ",")


def format_report(
    metrics: Metrics,
    results: list[CaseResult],
    k: int,
    calibrated_threshold: float,
    calibrated_metrics: Metrics,
    corpus_chunks: int,
    baseline_metrics: Metrics | None = None,
    test_metrics: Metrics | None = None,
    test_results: list[CaseResult] | None = None,
    answerability_metrics: Metrics | None = None,
    answerability_results: list[CaseResult] | None = None,
    answerability_test_metrics: Metrics | None = None,
    answerability_test_results: list[CaseResult] | None = None,
    answerability_enabled_default: bool | None = None,
    rerank_metrics: Metrics | None = None,
    rerank_results: list[CaseResult] | None = None,
    rerank_test_metrics: Metrics | None = None,
    rerank_test_results: list[CaseResult] | None = None,
    rerank_enabled_default: bool | None = None,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    sentence_metrics: Metrics | None = None,
    sentence_results: list[CaseResult] | None = None,
    sentence_test_metrics: Metrics | None = None,
    sentence_test_results: list[CaseResult] | None = None,
    sentence_enabled_default: bool | None = None,
    sentence_calibration_margin: float | None = None,
) -> str:
    """Rapport Markdown : chiffres, méthode, limites, détail par question.

    `metrics`/`results` portent sur le jeu de calibration ;
    `test_metrics`/`test_results`, quand ils sont fournis, sont la mesure
    honnête sur le jeu de test, aux mêmes seuils gelés (phase 2, étape 3).
    `baseline_metrics`, quand il est fourni, est la même évaluation avec
    le seuil de contexte couplé au seuil de refus (l'ancien comportement) :
    le rapport montre alors l'avant/après du découplage (phase 2, étape 2)
    au lieu d'un chiffre isolé. Les paramètres `answerability_*`, quand
    ils sont fournis, ajoutent l'avant/après du contrôle de répondabilité
    par modèle (phase 3, étape 4) : calibration et test, ancien gate
    cosinus contre nouveau gate cross-encoder au seuil calibré sur la
    calibration, et la décision d'activation par défaut selon la règle
    fixée avant mesure. Les paramètres `rerank_*` ajoutent l'avant/après
    du reranking (phase 3, étape 5) : même gate au même seuil gelé, sans
    reranking contre candidats top-`candidate_k` reclassés, et la
    décision d'activation selon sa règle fixée avant mesure.
    """
    lines = [
        "# Rapport d'évaluation",
        "",
        f"Jeu de calibration : {metrics.n_questions} questions étiquetées "
        f"({metrics.n_in_corpus} dans le corpus, {metrics.n_out_of_corpus} hors "
        f"corpus), corpus de démonstration de {corpus_chunks} chunks, "
        f"recherche hybride BM25 + sémantique (fusion RRF) top-{k}, "
        "embeddings multilingues locaux, génération extractive. Le seuil "
        "de refus compare toujours le score cosinus, pas le score de fusion ; "
        "le seuil de contexte, plus bas, filtre les passages donnés au "
        "générateur une fois le refus passé.",
        "",
        "## Résultats aux seuils évalués (refus "
        f"{metrics.threshold:.2f}".replace(".", ",")
        + ", contexte "
        + f"{metrics.context_threshold:.2f}".replace(".", ",")
        + ")",
        "",
        f"- Recherche : hit@1 {_pct(metrics.hit_at_1)}, hit@{k} "
        f"{_pct(metrics.hit_at_k)}, MRR {metrics.mrr:.3f}".replace(".", ","),
        f"- Refus hors corpus : précision {_pct(metrics.refusal_precision)}, "
        f"rappel {_pct(metrics.refusal_recall)}, F1 "
        f"{metrics.refusal_f1:.3f}".replace(".", ",")
        + f" ({metrics.false_answers} réponse(s) à tort, "
        f"{metrics.false_refusals} refus à tort)",
        f"- Réponses contenant les termes attendus : "
        f"{_pct(metrics.answer_accuracy)} ; citations sur le bon document : "
        f"{_pct(metrics.citation_accuracy)}",
        "",
    ]
    if baseline_metrics is not None:
        lines += [
            "## Avant/après : contexte couplé contre découplé (même refus)",
            "",
            "| Contexte donné au générateur | hit@1 | hit@"
            f"{k} | MRR | F1 refus | Réponses exactes | Citations exactes |",
            "|---|---|---|---|---|---|---|",
            f"| Couplé au refus (≥ {baseline_metrics.context_threshold:.2f}) | ".replace(".", ",")
            + f"{_pct(baseline_metrics.hit_at_1)} | "
            f"{_pct(baseline_metrics.hit_at_k)} | "
            f"{baseline_metrics.mrr:.3f}".replace(".", ",")
            + f" | {baseline_metrics.refusal_f1:.3f}".replace(".", ",")
            + f" | {_pct(baseline_metrics.answer_accuracy)} | "
            f"{_pct(baseline_metrics.citation_accuracy)} |",
            f"| Découplé (≥ {metrics.context_threshold:.2f}) | ".replace(".", ",")
            + f"{_pct(metrics.hit_at_1)} | "
            f"{_pct(metrics.hit_at_k)} | "
            f"{metrics.mrr:.3f}".replace(".", ",")
            + f" | {metrics.refusal_f1:.3f}".replace(".", ",")
            + f" | {_pct(metrics.answer_accuracy)} | "
            f"{_pct(metrics.citation_accuracy)} |",
            "",
            "Même jeu, même classement hybride, même seuil de refus : seul "
            "le filtrage du contexte change, donc recherche et refus sont "
            "identiques par construction et seules réponses et citations "
            "peuvent bouger. Sur 32 questions valides, une question vaut "
            "environ 3 points : les écarts d'une ou deux questions sont à "
            "lire comme tels, pas comme une preuve générale.",
            "",
        ]
    if test_metrics is not None:
        lines += [
            "## Mesure honnête : jeu de test, seuils gelés",
            "",
            f"Jeu de test : {test_metrics.n_questions} questions "
            f"({test_metrics.n_in_corpus} dans le corpus, "
            f"{test_metrics.n_out_of_corpus} hors corpus), ajoutées le "
            "2026-12-26 et jamais utilisées pour régler un seuil. Mêmes "
            "seuils gelés que ci-dessus (refus "
            f"{test_metrics.threshold:.2f}".replace(".", ",")
            + ", contexte "
            + f"{test_metrics.context_threshold:.2f}".replace(".", ",")
            + ").",
            "",
            "| Jeu | hit@1 | hit@" f"{k} | MRR | F1 refus | Réponses exactes | Citations exactes |",
            "|---|---|---|---|---|---|---|",
            f"| Calibration (réglage) | {_pct(metrics.hit_at_1)} | "
            f"{_pct(metrics.hit_at_k)} | "
            f"{metrics.mrr:.3f}".replace(".", ",")
            + f" | {metrics.refusal_f1:.3f}".replace(".", ",")
            + f" | {_pct(metrics.answer_accuracy)} | "
            f"{_pct(metrics.citation_accuracy)} |",
            f"| **Test (mesure)** | **{_pct(test_metrics.hit_at_1)}** | "
            f"**{_pct(test_metrics.hit_at_k)}** | "
            f"**{test_metrics.mrr:.3f}**".replace(".", ",")
            + f" | **{test_metrics.refusal_f1:.3f}**".replace(".", ",")
            + f" | **{_pct(test_metrics.answer_accuracy)}** | "
            f"**{_pct(test_metrics.citation_accuracy)}** |",
            "",
            f"Sur le test : {test_metrics.false_answers} réponse(s) à tort "
            f"hors corpus, {test_metrics.false_refusals} refus à tort. "
            "C'est ce tableau qu'il faut citer : le jeu de calibration a "
            "servi à choisir les seuils, donc ses chiffres sont optimistes "
            "par construction. Limite qui reste : questions écrites par "
            "l'auteur à partir du même corpus fictif de 18 chunks, pas par "
            "de vrais utilisateurs ; sur 32 questions valides, une question "
            "vaut environ 3 points.",
            "",
        ]
    if answerability_metrics is not None:
        seuil = answerability_metrics.answerability_threshold
        seuil_txt = "—" if seuil is None else f"{seuil:.3f}".replace(".", ",")
        lines += [
            "## Phase 3, étape 4 : contrôle de répondabilité par modèle",
            "",
            "Ancien gate : meilleur score cosinus ≥ "
            + f"{metrics.threshold:.2f}".replace(".", ",")
            + ". Nouveau gate : un cross-encoder multilingue local "
            "(`BAAI/bge-reranker-v2-m3-int8`, ONNX via fastembed) lit la "
            "question et chaque passage récupéré ensemble et note chaque "
            "paire ; on répond seulement si le meilleur score atteint le "
            f"seuil calibré {seuil_txt}. Recherche hybride, contexte "
            "cosinus ≥ "
            + f"{metrics.context_threshold:.2f}".replace(".", ",")
            + " et génération extractive inchangés : seule la décision de "
            "refus change de base, donc hit@k/MRR sont identiques par "
            "construction. Le score est une pertinence apprise (famille "
            "reranking), pas une preuve logique que la réponse est dans "
            "le passage.",
            "",
            "Méthode : scores cross-encoder calculés une fois par "
            "question ; seuil calibré uniquement sur les 40 questions de "
            "calibration (balayage, optimum du F1 du refus, candidat "
            "médian de l'intervalle optimal, arrondi à 3 décimales), "
            "gelé, puis mesuré sur les 40 questions de test. Le test ne "
            "sert ni à choisir le seuil ni à décider l'activation.",
            "",
            "| Jeu et gate | Précision refus | Rappel refus | F1 refus | "
            "Réponses à tort | Refus à tort | Réponses exactes | "
            "Citations exactes |",
            "|---|---|---|---|---|---|---|---|",
        ]
        rows = [
            ("Calibration, ancien gate cosinus", metrics),
            ("Calibration, nouveau gate répondabilité", answerability_metrics),
        ]
        if test_metrics is not None and answerability_test_metrics is not None:
            rows += [
                ("Test, ancien gate cosinus", test_metrics),
                ("**Test, nouveau gate répondabilité**",
                 answerability_test_metrics),
            ]
        for label, m in rows:
            lines.append(
                f"| {label} | {_pct(m.refusal_precision)} | "
                f"{_pct(m.refusal_recall)} | "
                f"{m.refusal_f1:.3f}".replace(".", ",")
                + f" | {m.false_answers} | {m.false_refusals} | "
                f"{_pct(m.answer_accuracy)} | {_pct(m.citation_accuracy)} |"
            )
        lines += [
            "",
            "Règle d'activation fixée avant la mesure : activer le "
            "nouveau gate par défaut seulement si, sur la calibration, "
            "son F1 du refus est strictement meilleur que l'ancien "
            + f"({metrics.refusal_f1:.3f}".replace(".", ",")
            + ") et que ses refus à tort ne dépassent pas l'ancien "
            f"({metrics.false_refusals}). Résultat sur la calibration : "
            + f"F1 {answerability_metrics.refusal_f1:.3f}".replace(".", ",")
            + f", {answerability_metrics.false_refusals} refus à tort — "
            + (
                "règle remplie, gate activé par défaut dans le CLI et le "
                "serveur."
                if answerability_enabled_default
                else "règle non remplie, gate gardé optionnel et désactivé "
                "par défaut ; le code, les tests et cette mesure restent "
                "la brique, sans survendre un résultat négatif."
            ),
            "",
            "Limite à annoncer avec ces chiffres : le jeu de test avait "
            "déjà motivé le choix de cette brique (son F1 refus de 0,200 "
            "en phase 2, étape 3), donc il n'est plus vierge pour le "
            "choix d'architecture, même si le seuil n'y a pas été réglé. "
            "Corpus et questions restent synthétiques, écrits par "
            "l'auteur ; 8 questions hors corpus par jeu, donc une "
            "question vaut 12,5 points de rappel du refus.",
            "",
        ]
    if rerank_metrics is not None and answerability_metrics is not None:
        lines += [
            "## Phase 3, étape 5 : reranking par cross-encoder",
            "",
            f"Avant : recherche hybride top-{k} directe, gate de "
            "répondabilité au seuil gelé "
            + (
                "—"
                if answerability_metrics.answerability_threshold is None
                else f"{answerability_metrics.answerability_threshold:.3f}".replace(".", ",")
            )
            + f". Après : candidats hybrides top-{candidate_k} reclassés "
            "par le même cross-encoder (`BAAI/bge-reranker-v2-m3-int8`), "
            f"top-{k} final gardé, puis même gate au même seuil gelé, "
            "même contexte cosinus ≥ "
            + f"{metrics.context_threshold:.2f}".replace(".", ",")
            + ", même génération. Les scores du reranking sont réutilisés "
            "par le gate (un seul passage du modèle, sur les candidats) ; "
            "le meilleur score du gate est inchangé, seule la composition "
            f"du top-{k} final change. Nombre de candidats fixé avant "
            "mesure, pas réglé sur le test.",
            "",
            "| Jeu et chaîne | hit@1 | hit@" f"{k} | MRR | F1 refus | "
            "Réponses à tort | Refus à tort | Réponses exactes | "
            "Citations exactes |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        rerank_rows = [
            ("Calibration, sans reranking", answerability_metrics),
            ("Calibration, avec reranking", rerank_metrics),
        ]
        if (
            answerability_test_metrics is not None
            and rerank_test_metrics is not None
        ):
            rerank_rows += [
                ("Test, sans reranking", answerability_test_metrics),
                ("**Test, avec reranking**", rerank_test_metrics),
            ]
        for label, m in rerank_rows:
            lines.append(
                f"| {label} | {_pct(m.hit_at_1)} | {_pct(m.hit_at_k)} | "
                f"{m.mrr:.3f}".replace(".", ",")
                + f" | {m.refusal_f1:.3f}".replace(".", ",")
                + f" | {m.false_answers} | {m.false_refusals} | "
                f"{_pct(m.answer_accuracy)} | {_pct(m.citation_accuracy)} |"
            )
        lines += [
            "",
            "Règle d'activation fixée avant la mesure : activer le "
            "reranking par défaut seulement si, sur la calibration, le "
            "MRR s'améliore strictement (avant : "
            + f"{answerability_metrics.mrr:.3f}".replace(".", ",")
            + "), sans baisse de hit@"
            f"{k} (avant : {_pct(answerability_metrics.hit_at_k)}), sans "
            "baisse du F1 du refus (avant : "
            + f"{answerability_metrics.refusal_f1:.3f}".replace(".", ",")
            + ") et sans refus à tort supplémentaire (avant : "
            f"{answerability_metrics.false_refusals}). Résultat sur la "
            "calibration : MRR "
            + f"{rerank_metrics.mrr:.3f}".replace(".", ",")
            + f", hit@{k} {_pct(rerank_metrics.hit_at_k)}, F1 refus "
            + f"{rerank_metrics.refusal_f1:.3f}".replace(".", ",")
            + f", {rerank_metrics.false_refusals} refus à tort — "
            + (
                "règle remplie, reranking activé par défaut dans le CLI "
                "et le serveur."
                if rerank_enabled_default
                else "règle non remplie, reranking gardé optionnel et "
                "désactivé par défaut ; le code, les tests et cette "
                "mesure restent la brique, sans survendre un résultat "
                "qui ne passe pas la règle fixée avant mesure."
            ),
            "",
            "Limites à annoncer avec ces chiffres : le corpus fictif "
            f"n'a que {corpus_chunks} chunks, donc {candidate_k} "
            "candidats couvrent plus de la moitié du corpus — l'effet "
            "est plus facile ici qu'en production (50 à 100 candidats "
            "sur des milliers de documents). Le défaut corrigé (une "
            "question valide hors du top-"
            f"{k}) avait été vu sur le jeu de test : il n'est pas "
            "vierge pour le choix de cette brique, même si ni le nombre "
            "de candidats ni l'activation n'y ont été réglés. Coût : "
            f"une inférence cross-encoder par candidat ({candidate_k} "
            f"paires par question au lieu de {k}).",
            "",
        ]
    if sentence_metrics is not None and rerank_metrics is not None:
        seuil_phrase = sentence_metrics.sentence_threshold
        seuil_phrase_txt = (
            "—" if seuil_phrase is None
            else f"{seuil_phrase:.3f}".replace(".", ",")
        )
        marge_txt = (
            "—" if sentence_calibration_margin is None
            else f"{sentence_calibration_margin:.3f}".replace(".", ",")
        )
        lines += [
            "## Phase 3, étape 6 : vérification phrase par phrase",
            "",
            "Le gate passage (étape 4) note des passages entiers ; les "
            "2 pièges restants du test (déménagement, télétravail depuis "
            "l'étranger) passent parce que le passage entier est proche "
            "du sujet. Étape 6 : le même cross-encoder note aussi chaque "
            "phrase des passages récupérés, et on répond seulement si "
            "la meilleure phrase atteint le seuil calibré "
            f"{seuil_phrase_txt} en plus du gate passage (conditions en "
            "ET : la phrase ne peut que refuser davantage). Recherche, "
            "reranking, contexte et génération inchangés.",
            "",
            "Méthode : scores phrase calculés une fois par question ; "
            "seuil calibré uniquement sur la calibration (balayage, "
            "optimum du F1 du refus du score phrase seul, candidat "
            "médian, arrondi à 3 décimales), gelé, puis mesuré sur le "
            "test. Règle d'activation fixée sur la calibration seule, "
            "avant de mesurer le test : activer par défaut seulement si "
            "la marge de séparation de calibration (pire valide moins "
            "meilleur piège) est au moins aussi large que celle du gate "
            "passage (0,240) et si le F1 de calibration reste parfait. "
            f"Marge mesurée : {marge_txt} — "
            + (
                "règle remplie, vérification phrase activée par défaut."
                if sentence_enabled_default
                else "règle non remplie : la vérification phrase reste "
                "optionnelle et désactivée par défaut "
                "(--sentence-gate pour l'essayer), quel que soit le "
                "chiffre du test ci-dessous, qui ne sert pas à décider."
            ),
            "",
            "| Jeu et chaîne | F1 refus | Réponses à tort | Refus à tort | "
            "Réponses exactes | Citations exactes |",
            "|---|---|---|---|---|---|",
        ]
        sentence_rows = [
            ("Calibration, sans vérification phrase", rerank_metrics),
            ("Calibration, avec vérification phrase", sentence_metrics),
        ]
        if rerank_test_metrics is not None and sentence_test_metrics is not None:
            sentence_rows += [
                ("Test, sans vérification phrase", rerank_test_metrics),
                ("**Test, avec vérification phrase**", sentence_test_metrics),
            ]
        for label, m in sentence_rows:
            lines.append(
                f"| {label} | "
                + f"{m.refusal_f1:.3f}".replace(".", ",")
                + f" | {m.false_answers} | {m.false_refusals} | "
                f"{_pct(m.answer_accuracy)} | {_pct(m.citation_accuracy)} |"
            )
        lines += [
            "",
            "Limite : le score phrase reste une pertinence apprise, pas "
            "une preuve que la phrase répond à l'aspect précis de la "
            "question ; et un seuil calibré sur une marge quasi nulle "
            "est fragile d'une question à l'autre. Le jeu de test avait "
            "motivé cette brique (ses 2 pièges restants) : il n'est pas "
            "vierge pour le choix d'architecture, même si ni le seuil ni "
            "l'activation n'y ont été réglés. Coût : une inférence "
            "cross-encoder par phrase des passages récupérés, en plus "
            "des candidats du reranking.",
            "",
        ]
    lines += [
        "## Calibration du seuil de refus (jeu de calibration uniquement)",
        "",
        f"Seuil maximisant le F1 du refus sur le jeu de calibration : "
        f"{calibrated_threshold:.3f}".replace(".", ",")
        + f" (F1 {calibrated_metrics.refusal_f1:.3f}".replace(".", ",")
        + f", {calibrated_metrics.false_answers} réponse(s) à tort, "
        f"{calibrated_metrics.false_refusals} refus à tort).",
        "",
        "Ce seuil n'est calibré que sur le jeu de calibration ; le jeu de "
        "test ci-dessus est mesuré aux seuils gelés et ne sert à aucun "
        "réglage. La vérification des réponses par termes attendus reste "
        "simple : elle ne juge ni la fluidité ni les reformulations.",
        "",
        "## Détail par question",
        "",
    ]
    # Décisions du nouveau gate, alignées par question, quand fournies :
    # le détail montre alors les deux gates côte à côte.
    new_by_question = {
        r.case.question: r
        for r in (answerability_results or [])
        + (answerability_test_results or [])
    }
    # Rangs après reranking (étape 5), alignés par question, quand
    # fournis : le détail montre alors le rang avant/après reclassement.
    rerank_by_question = {
        r.case.question: r
        for r in (rerank_results or []) + (rerank_test_results or [])
    }
    if new_by_question:
        header = (
            "| Jeu | Question | Attendu | Cosinus | Répondabilité | "
            "Ancien gate | Nouveau gate | Rang du bon doc |"
        )
        separator = "|---|---|---|---|---|---|---|---|"
        if rerank_by_question:
            header += " Rang après reranking |"
            separator += "---|"
        lines += [header, separator]
    else:
        lines += [
            "| Jeu | Question | Attendu | Meilleur score | Décision | Rang du bon doc |",
            "|---|---|---|---|---|---|",
        ]
    for result in results + (test_results or []):
        case = result.case
        expected = case.expected_source or "hors corpus"
        score = "—" if result.best_score is None else f"{result.best_score:.3f}".replace(".", ",")
        decision = "refus" if result.refused else "réponse"
        rank = "—" if result.rank is None else str(result.rank)
        question = case.question.replace("|", "\\|")
        new_result = new_by_question.get(case.question)
        if new_result is None:
            lines.append(
                f"| {case.split} | {question} | {expected} | {score} | "
                f"{decision} | {rank} |"
            )
        else:
            ce = (
                "—"
                if new_result.answerability_score is None
                else f"{new_result.answerability_score:.3f}".replace(".", ",")
            )
            new_decision = "refus" if new_result.refused else "réponse"
            line = (
                f"| {case.split} | {question} | {expected} | {score} | "
                f"{ce} | {decision} | {new_decision} | {rank} |"
            )
            reranked = rerank_by_question.get(case.question)
            if rerank_by_question:
                rerank_rank = (
                    "—"
                    if reranked is None or reranked.rank is None
                    else str(reranked.rank)
                )
                line += f" {rerank_rank} |"
            lines.append(line)
    lines.append("")
    return "\n".join(lines)


def format_holdout_report(
    metrics: Metrics,
    results: list[CaseResult],
    k: int,
    corpus_chunks: int,
    dataset_sha256: str,
) -> str:
    """Rapport du jeu de test vierge v2 (phase 3, étape 7, 2026-12-31).

    Le jeu v2 (`data/eval/questions-test-v2.jsonl`) a été écrit et figé
    (empreinte SHA-256 ci-dessous) avant sa première mesure : aucun
    seuil, aucun paramètre et aucune question n'ont été ajustés après
    avoir vu les résultats. La chaîne mesurée est la chaîne par défaut
    complète (hybride top-10, reranking, gate répondabilité au seuil
    gelé, contexte 0,20, vérification phrase désactivée). Ce rapport ne
    sert à régler rien : dès qu'on ajuste un paramètre en le regardant,
    le jeu v2 cesse d'être vierge, comme le jeu de test v1 avant lui.
    """
    seuil = metrics.answerability_threshold
    seuil_txt = "—" if seuil is None else f"{seuil:.3f}".replace(".", ",")
    lines = [
        "# Évaluation sur jeu de test vierge v2 (étape 7)",
        "",
        f"Jeu : {metrics.n_questions} questions "
        f"({metrics.n_in_corpus} dans le corpus, "
        f"{metrics.n_out_of_corpus} hors corpus, toutes des pièges "
        "proches du sujet), écrites le 2026-12-31 en reformulations et "
        "scénarios (dont 2 en anglais), figées avant la première mesure "
        f"(SHA-256 du fichier : `{dataset_sha256}`). Corpus fictif de "
        f"{corpus_chunks} chunks. Chaîne par défaut mesurée telle quelle, "
        "sans aucun réglage : recherche hybride BM25 + sémantique, "
        f"candidats top-10 reclassés par le cross-encoder, top-{k} final, "
        f"gate de répondabilité au seuil gelé {seuil_txt}, contexte "
        "cosinus ≥ "
        + f"{metrics.context_threshold:.2f}".replace(".", ",")
        + ", génération extractive, vérification phrase désactivée "
        "(étape 6).",
        "",
        "| Jeu | hit@1 | hit@" f"{k} | MRR | F1 refus | Réponses à tort | "
        "Refus à tort | Réponses exactes | Citations exactes |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| **Test v2 vierge** | **{_pct(metrics.hit_at_1)}** | "
        f"**{_pct(metrics.hit_at_k)}** | "
        f"**{metrics.mrr:.3f}**".replace(".", ",")
        + f" | **{metrics.refusal_f1:.3f}**".replace(".", ",")
        + f" | {metrics.false_answers} | {metrics.false_refusals} | "
        f"**{_pct(metrics.answer_accuracy)}** | "
        f"**{_pct(metrics.citation_accuracy)}** |",
        "",
        f"Refus : précision {_pct(metrics.refusal_precision)}, rappel "
        f"{_pct(metrics.refusal_recall)}. Sur 32 questions valides, une "
        "question vaut environ 3 points ; sur 8 pièges, une question "
        "vaut 12,5 points de rappel du refus. Questions toujours "
        "écrites par l'auteur à partir du même corpus fictif, pas par "
        "de vrais utilisateurs : c'est une mesure de généralisation à "
        "des formulations nouvelles, pas une performance en production.",
        "",
        "## Détail par question",
        "",
        "| Question | Attendu | Cosinus | Répondabilité | Décision | "
        "Rang du bon doc | Réponse exacte |",
        "|---|---|---|---|---|---|---|",
    ]
    for result in results:
        case = result.case
        expected = case.expected_source or "hors corpus"
        score = (
            "—" if result.best_score is None
            else f"{result.best_score:.3f}".replace(".", ",")
        )
        ce = (
            "—" if result.answerability_score is None
            else f"{result.answerability_score:.3f}".replace(".", ",")
        )
        decision = "refus" if result.refused else "réponse"
        rank = "—" if result.rank is None else str(result.rank)
        exact = "—" if result.answer_ok is None else ("oui" if result.answer_ok else "non")
        question = case.question.replace("|", "\\|")
        lines.append(
            f"| {question} | {expected} | {score} | {ce} | {decision} | "
            f"{rank} | {exact} |"
        )
    lines.append("")
    return "\n".join(lines)
