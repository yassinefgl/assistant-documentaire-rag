"""Recherche sémantique top-k : de la question aux passages les plus proches.

Étape 3 du projet. L'index (étape 2) sait comparer des vecteurs ; ce module
fait le lien avec l'utilisateur : il transforme la question en vecteur avec
le *même* modèle d'embeddings que les documents, récupère les k chunks les
plus proches (similarité cosinus), et formate le résultat de façon lisible
(rang, score, citation, extrait).

Point important à comprendre (et à défendre en entretien) : la recherche
retourne *toujours* les k passages les plus proches, même si la question
n'a rien à voir avec les documents. Un score faible signale ce cas, mais
décider de refuser de répondre est l'étape 4 (seuil de pertinence calibré),
pas celle-ci.
"""

from __future__ import annotations

from .embeddings import Embedder
from .index import SearchResult, VectorIndex


def search_chunks(
    index: VectorIndex,
    embedder: Embedder,
    question: str,
    k: int = 5,
) -> list[SearchResult]:
    """Retourne les k chunks les plus proches de la question, triés par score.

    La question est embeddée avec le même modèle que les documents : c'est
    indispensable, car deux modèles différents produisent des espaces de
    vecteurs incompatibles (comparer leurs scores n'aurait aucun sens).
    """
    question = question.strip()
    if not question:
        raise ValueError("La question ne doit pas être vide")
    if k <= 0:
        raise ValueError("k doit être positif")
    query_vector = embedder.embed([question])[0]
    return index.search(query_vector, k=k)


def format_results(results: list[SearchResult], max_chars: int = 300) -> str:
    """Formate les résultats pour un affichage en ligne de commande.

    Chaque résultat montre son rang, son score cosinus (entre -1 et 1,
    plus c'est haut plus le passage est proche de la question), sa citation
    vérifiable [document, p. X] et un extrait du texte, tronqué si besoin.
    """
    if not results:
        return "Aucun passage trouvé (index vide ?)."
    lines: list[str] = []
    for rank, result in enumerate(results, start=1):
        text = result.chunk.text.strip()
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "…"
        lines.append(
            f"{rank}. score {result.score:.3f}  {result.chunk.citation}\n"
            f"   {text}"
        )
    return "\n\n".join(lines)
