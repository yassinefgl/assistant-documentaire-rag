"""Décision de refus hors corpus : répondre, ou dire « je ne sais pas ».

Premier pas de l'étape 4 (sans génération LLM pour l'instant). La recherche
top-k (étape 3) retourne toujours les passages les plus proches, même quand
la question n'a rien à voir avec les documents. Ce module tranche à partir
du meilleur score cosinus : en dessous d'un seuil, on refuse de répondre
plutôt que de laisser le modèle inventer une réponse à partir de passages
hors sujet. C'est ce refus qui distingue un assistant documentaire fiable
d'un chatbot qui hallucine.

Le seuil par défaut est *provisoire*. Il est placé entre les scores mesurés
sur le corpus de démo le 2026-12-19 (question valide la plus faible : 0,373 ;
question hors corpus « Quelle est la capitale du Japon ? » : 0,078), mais
trois questions ne suffisent pas à le fixer : il sera calibré sur le jeu
d'évaluation de l'étape 6 (questions valides et hors corpus étiquetées),
en arbitrant entre refuser à tort une vraie question et répondre à tort
hors corpus.
"""

from __future__ import annotations

from dataclasses import dataclass

from .index import SearchResult

# Seuil provisoire, à calibrer à l'étape 6 (voir docstring du module).
DEFAULT_REFUSAL_THRESHOLD = 0.20

REFUSAL_MESSAGE = (
    "Je ne sais pas : je n'ai trouvé aucun passage pertinent dans les "
    "documents fournis pour répondre à cette question."
)


@dataclass(frozen=True)
class RefusalDecision:
    """Résultat de la décision : répondre avec ces passages, ou refuser."""

    should_answer: bool
    best_score: float | None  # meilleur score cosinus, None si aucun résultat
    threshold: float
    kept_results: tuple[SearchResult, ...]  # passages au-dessus du seuil

    @property
    def message(self) -> str | None:
        """Message de refus à montrer à l'utilisateur, None si on répond."""
        return None if self.should_answer else REFUSAL_MESSAGE


def decide_refusal(
    results: list[SearchResult],
    threshold: float = DEFAULT_REFUSAL_THRESHOLD,
) -> RefusalDecision:
    """Décide si les passages trouvés suffisent pour répondre.

    On répond si au moins un passage atteint le seuil ; les passages gardés
    sont ceux au-dessus du seuil (les autres sont écartés pour ne pas
    polluer la génération). Aucun résultat, ou meilleur score sous le
    seuil : refus.
    """
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("Le seuil doit être un score cosinus entre -1 et 1")
    if not results:
        return RefusalDecision(
            should_answer=False,
            best_score=None,
            threshold=threshold,
            kept_results=(),
        )
    best_score = max(result.score for result in results)
    kept = tuple(result for result in results if result.score >= threshold)
    return RefusalDecision(
        should_answer=bool(kept),
        best_score=best_score,
        threshold=threshold,
        kept_results=kept,
    )
