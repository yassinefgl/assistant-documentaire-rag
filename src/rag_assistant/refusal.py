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
"""

from __future__ import annotations

from dataclasses import dataclass

from .index import SearchResult

# Seuil calibré à l'étape 6 sur 40 questions étiquetées (voir docstring).
DEFAULT_REFUSAL_THRESHOLD = 0.36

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
