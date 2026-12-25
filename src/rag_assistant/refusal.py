"""Décision de refus hors corpus : répondre, ou dire « je ne sais pas ».

Premier pas de l'étape 4 (sans génération LLM pour l'instant). La recherche
top-k (étape 3) retourne toujours les passages les plus proches, même quand
la question n'a rien à voir avec les documents. Ce module tranche à partir
du meilleur score cosinus : en dessous d'un seuil, on refuse de répondre
plutôt que de laisser le modèle inventer une réponse à partir de passages
hors sujet. C'est ce refus qui distingue un assistant documentaire fiable
d'un chatbot qui hallucine.

Le seuil par défaut a d'abord été provisoire (0,20, placé entre quelques
scores mesurés à la main), puis calibré à l'étape 6 sur le jeu d'évaluation
de 40 questions étiquetées (`docs/evaluation.md`) : à 0,20, 5 questions hors
corpus sur 8 recevaient une réponse ; le balayage des seuils donne 0,358
comme optimum du F1 du refus, arrondi à 0,36. À ce seuil, aucune question
valide du jeu n'est refusée, mais 3 questions hors corpus proches du sujet
(« congés pour mon mariage », score 0,548) passent encore : un seuil sur le
score seul ne distingue pas « proche du sujet » de « réponse présente », et
le seuil est calibré sur le même jeu qui le mesure, donc à revalider sur un
jeu plus grand avant tout usage réel.

Phase 2, étape 2 : deux seuils, deux questions différentes.

- Le seuil de *refus* (0,36) répond à « a-t-on le droit de répondre ? » et
  ne compare que le meilleur score.
- Le seuil de *contexte* (0,20) répond à « quels passages donne-t-on au
  générateur, une fois qu'on a décidé de répondre ? ».

Avant, le même seuil 0,36 faisait les deux : un bon document classé 2e à
0,325 (budget formation) ou 0,254 (conjoint à la mutuelle) était écarté du
contexte alors que la question avait passé le refus grâce à un autre
passage — réponses exactes 84,4 % au lieu de 90,6 % mesurés au seuil
provisoire 0,20. Le balayage du seuil de contexte le 2026-12-25 (refus
fixe à 0,36, même jeu) donne un plateau : réponses exactes 90,6 % et
citations exactes 96,9 % pour tout seuil de contexte entre 0,25 et 0, le
refus inchangé (F1 0,769). On garde 0,20 : dans le plateau, avec de la
marge sous le passage récupéré le plus faible (0,254), et encore assez
strict pour écarter les passages franchement hors sujet du prompt d'un
futur LLM. À revalider sur le jeu élargi de l'étape 3, comme le seuil de
refus : les deux sont réglés sur le jeu qui les mesure.
"""

from __future__ import annotations

from dataclasses import dataclass

from .index import SearchResult

# Seuil calibré à l'étape 6 sur 40 questions étiquetées (voir docstring).
DEFAULT_REFUSAL_THRESHOLD = 0.36

# Seuil de contexte découplé en phase 2, étape 2 (voir docstring) : une
# fois le refus passé, les passages dès 0,20 sont donnés au générateur.
DEFAULT_CONTEXT_THRESHOLD = 0.20

REFUSAL_MESSAGE = (
    "Je ne sais pas : je n'ai trouvé aucun passage pertinent dans les "
    "documents fournis pour répondre à cette question."
)


@dataclass(frozen=True)
class RefusalDecision:
    """Résultat de la décision : répondre avec ces passages, ou refuser."""

    should_answer: bool
    best_score: float | None  # meilleur score cosinus, None si aucun résultat
    threshold: float  # seuil de refus, comparé au meilleur score
    # Seuil de contexte effectivement appliqué (jamais plus strict que le
    # seuil de refus : voir decide_refusal).
    context_threshold: float
    kept_results: tuple[SearchResult, ...]  # passages donnés au générateur

    @property
    def message(self) -> str | None:
        """Message de refus à montrer à l'utilisateur, None si on répond."""
        return None if self.should_answer else REFUSAL_MESSAGE


def decide_refusal(
    results: list[SearchResult],
    threshold: float = DEFAULT_REFUSAL_THRESHOLD,
    context_threshold: float = DEFAULT_CONTEXT_THRESHOLD,
) -> RefusalDecision:
    """Décide si les passages trouvés suffisent pour répondre.

    On répond si le meilleur score atteint le seuil de refus ; les passages
    gardés pour la génération sont alors ceux au-dessus du seuil de
    contexte, plus bas : le bon document n'est pas toujours classé premier,
    et l'écarter parce qu'il est sous le seuil de refus dégradait les
    réponses mesurées (voir docstring du module). En cas de refus, aucun
    passage n'est gardé. Aucun résultat, ou meilleur score sous le seuil
    de refus : refus.

    Le seuil de contexte effectif est plafonné au seuil de refus : si on
    abaisse le refus sous 0,20 (calibration, tests), le contexte suit,
    sinon on pourrait « répondre » avec zéro passage à donner.
    """
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("Le seuil de refus doit être un score cosinus entre -1 et 1")
    if not -1.0 <= context_threshold <= 1.0:
        raise ValueError(
            "Le seuil de contexte doit être un score cosinus entre -1 et 1"
        )
    effective_context = min(context_threshold, threshold)
    if not results:
        return RefusalDecision(
            should_answer=False,
            best_score=None,
            threshold=threshold,
            context_threshold=effective_context,
            kept_results=(),
        )
    best_score = max(result.score for result in results)
    should_answer = best_score >= threshold
    kept = (
        tuple(
            result for result in results if result.score >= effective_context
        )
        if should_answer
        else ()
    )
    return RefusalDecision(
        should_answer=should_answer,
        best_score=best_score,
        threshold=threshold,
        context_threshold=effective_context,
        kept_results=kept,
    )
