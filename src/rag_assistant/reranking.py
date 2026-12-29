"""Reranking par cross-encoder : reclasser les candidats, pas seulement filtrer.

Phase 3, étape 5 (2026-12-29). Le défaut mesuré qui motive cette brique :
sur le jeu de test, la recherche hybride top-5 laisse une question valide
hors du top-5 — le verrouillage automatique du poste après 10 minutes
(hit@5 du test : 96,9 %). Si le bon passage n'est pas récupéré, aucun
générateur ni aucun gate ne peut sauver la réponse : le contrôle de
répondabilité (étape 4) le refuse d'ailleurs à tort, faute de passage à
valider.

Idée, classique en production RAG : deux étages de recherche.

1. Étage rapide et large : la recherche hybride (BM25 + sémantique, RRF)
   récupère un groupe de *candidats* plus large que le top-k final —
   ici 10 candidats pour 5 passages finaux. Reclasser seulement le
   top-5 actuel ne pourrait pas corriger le défaut mesuré : le bon
   document est hors du top-5, il ne serait jamais reclassé.
2. Étage lent et fin : le cross-encoder déjà utilisé pour la
   répondabilité (`BAAI/bge-reranker-v2-m3-int8`, local) relit chaque
   paire (question, candidat) *ensemble* et re-classe les candidats ;
   on garde les k premiers. C'est exactement la tâche pour laquelle
   cette famille de modèles est entraînée (reranking), là où l'étape 4
   réutilisait son score comme garde de refus.

Un seul passage du modèle, deux usages : les scores calculés sur les
candidats sont attachés aux résultats (`SearchResult.rerank_score`) et
le gate de répondabilité les réutilise au lieu de re-noter les passages
finaux (voir `answerability.py`) ; le candidat le mieux noté est
forcément dans le top-k final, puisqu'on trie par ce score. Par
rapport à l'ancien top-5 direct, le meilleur score du gate est un max
sur 10 candidats au lieu de 5 : il ne peut pas baisser (l'ancien top-5
est inclus dans les candidats), et il peut monter quand le bon passage
était hors du top-5 — c'est l'effet recherché, mesuré ci-dessous. Le
risque symétrique existe : un passage piège classé 6e-10e par l'hybride
pourrait valider une réponse à tort ; c'est pour cela que le F1 du
refus fait partie de la règle d'activation. Le seuil de répondabilité
gelé (-3,443, calibré sur la calibration à l'étape 4) n'est pas
retouché.

Coût assumé : une inférence cross-encoder par candidat (10 paires par
question au lieu de 5 pour le seul gate). Sur le corpus de démonstration
(18 chunks), 10 candidats couvrent plus de la moitié du corpus : l'effet
mesuré ici sera plus facile qu'en production, où l'on récupérerait par
exemple 50 à 100 candidats sur des milliers de documents. On ne reranke
jamais tout le corpus, seulement les candidats de l'étage rapide.

Règle d'activation fixée *avant* la mesure du 2026-12-29, sur le jeu de
calibration uniquement, à gate et seuil de répondabilité inchangés :
activer le reranking par défaut seulement si, sur la calibration, le
MRR s'améliore strictement, sans baisse de hit@5, sans baisse du F1 du
refus et sans refus à tort supplémentaire. Le jeu de test ne sert ni à
choisir le nombre de candidats (10, fixé avant mesure) ni à décider
l'activation. Le résultat de cette règle est noté dans
`docs/evaluation.md` et le journal.
"""

from __future__ import annotations

import math
from dataclasses import replace

from .answerability import AnswerabilityScorer
from .embeddings import Embedder
from .index import SearchResult, VectorIndex
from .retrieval import search_chunks

# Nombre de candidats récupérés par la recherche hybride avant
# reclassement, pour un top-k final de 5 : le double. Fixé avant la
# mesure du 2026-12-29 (pas réglé sur le jeu de test). En production on
# prendrait plutôt 50 à 100 candidats ; ici le corpus n'a que 18 chunks.
DEFAULT_CANDIDATE_K = 10

# Activation par défaut dans le CLI et le serveur, selon la règle fixée
# avant mesure (voir docstring du module) : MRR de calibration
# strictement meilleur, hit@5 et F1 du refus sans baisse, refus à tort
# pas plus nombreux, le tout à gate de répondabilité inchangé.
# Mesuré le 2026-12-29 : sur la calibration, MRR 0,883 -> 1,000,
# hit@5 100 % -> 100 %, F1 du refus 1,000 -> 1,000, 0 refus à tort
# comme avant — règle remplie, reranking activé par défaut dans le CLI
# et le serveur (--no-rerank pour revenir au top-5 hybride direct).
DEFAULT_RERANK_ENABLED = True


def rerank_results(
    question: str,
    candidates: list[SearchResult],
    scorer: AnswerabilityScorer,
    k: int = 5,
) -> list[SearchResult]:
    """Re-classe les candidats par score cross-encoder, garde les k premiers.

    Chaque résultat retourné porte son `rerank_score` : le gate de
    répondabilité réutilisera ces scores au lieu de relancer le modèle.
    À score égal, l'ordre hybride d'origine est conservé (tri stable) :
    le reranking ne départage que ce qu'il juge différent. Les scores
    cosinus/BM25/fusion des candidats sont inchangés — le contexte donné
    au générateur reste filtré au cosinus ≥ 0,20, comme avant.
    """
    question = question.strip()
    if not question:
        raise ValueError("La question ne doit pas être vide")
    if k <= 0:
        raise ValueError("k doit être positif")
    if not candidates:
        return []  # rien à reclasser : ne pas charger le modèle pour rien
    scores = scorer.score(question, [c.chunk.text for c in candidates])
    if len(scores) != len(candidates):
        raise ValueError(
            "Le scorer de reranking doit rendre un score par candidat "
            f"({len(scores)} scores pour {len(candidates)} candidats)"
        )
    if any(math.isnan(score) for score in scores):
        raise ValueError("Le scorer de reranking a rendu un score NaN")
    scored = [
        replace(candidate, rerank_score=float(score))
        for candidate, score in zip(candidates, scores)
    ]
    # Tri stable décroissant : à score égal, l'ordre hybride d'origine
    # (l'ordre de `candidates`) est préservé.
    scored.sort(key=lambda result: -result.rerank_score)
    return scored[:k]


def search_with_reranking(
    index: VectorIndex,
    embedder: Embedder,
    question: str,
    scorer: AnswerabilityScorer,
    k: int = 5,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    hybrid: bool = True,
) -> list[SearchResult]:
    """Chaîne complète : candidats hybrides larges, puis reranking top-k.

    `candidate_k` doit être au moins `k` : récupérer moins de candidats
    que de passages finaux rendrait le reclassement inutile (et
    masquerait un mauvais réglage). Si l'index contient moins de chunks
    que `candidate_k`, tous les chunks sont candidats.
    """
    if k <= 0:
        raise ValueError("k doit être positif")
    if candidate_k < k:
        raise ValueError(
            "candidate_k doit être au moins k : le reranking re-classe "
            "un groupe de candidats plus large que le top-k final"
        )
    candidates = search_chunks(
        index, embedder, question, k=candidate_k, hybrid=hybrid
    )
    return rerank_results(question, candidates, scorer, k=k)
