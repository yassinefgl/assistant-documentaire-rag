"""Recherche top-k : de la question aux passages les plus pertinents.

Étape 3 du projet, devenue hybride en phase 2 (étape 1). Deux classements
complémentaires sont fusionnés :

- sémantique : la question est embeddée avec le *même* modèle que les
  documents (indispensable : deux modèles = deux espaces de vecteurs
  incompatibles) et comparée par similarité cosinus. Comprend les
  synonymes et les reformulations, y compris en anglais.
- lexical BM25 (bm25.py) : les mots exacts, pondérés par leur rareté.
  Ne comprend rien, mais ne rate jamais un sigle, un nom propre ou un
  montant écrit tel quel dans la question.

Fusion par Reciprocal Rank Fusion (RRF) : chaque classement donne à un
chunk 1 / (60 + rang), et on additionne. Pourquoi fusionner des *rangs*
plutôt que des scores : un cosinus (entre -1 et 1) et un score BM25
(sans borne) ne sont pas comparables, les additionner exigerait une
normalisation et un poids à régler. RRF n'a aucun paramètre à calibrer
(60 est la constante standard de la littérature) et récompense les
chunks bien classés par les deux méthodes.

Point important, inchangé depuis l'étape 3 : la recherche retourne
*toujours* les k passages les mieux classés, même si la question n'a
rien à voir avec les documents. Décider de refuser est le rôle du seuil
de refus (refusal.py), qui continue de comparer le score *cosinus* —
pas le score de fusion, qui n'a pas d'échelle interprétable et sur
lequel aucun seuil n'a été calibré. Le classement change, la décision
de refus garde sa base mesurée.
"""

from __future__ import annotations

from .bm25 import BM25Index
from .embeddings import Embedder
from .index import SearchResult, VectorIndex

# Constante standard de Reciprocal Rank Fusion : elle amortit l'écart
# entre les premiers rangs (1/61 contre 1/62 : presque pareil) pour
# qu'un chunk bien classé par les deux méthodes batte un chunk premier
# d'une seule et absent de l'autre.
RRF_K = 60


def search_chunks(
    index: VectorIndex,
    embedder: Embedder,
    question: str,
    k: int = 5,
    hybrid: bool = True,
) -> list[SearchResult]:
    """Retourne les k chunks les plus pertinents, classés par fusion RRF.

    `hybrid=False` redonne le classement sémantique seul : il sert à
    mesurer l'avant/après de la phase 2 sur le jeu d'évaluation, pas
    en usage normal. Dans les deux cas, `SearchResult.score` reste la
    similarité cosinus (base du seuil de refus) ; en mode hybride,
    `bm25_score` et `fused_score` portent les scores du classement.
    """
    question = question.strip()
    if not question:
        raise ValueError("La question ne doit pas être vide")
    if k <= 0:
        raise ValueError("k doit être positif")
    query_vector = embedder.embed([question])[0]
    if not hybrid or len(index) == 0:
        return index.search(query_vector, k=k)

    # Classements complets des deux méthodes, alignés par position dans
    # l'index. Exact et instantané à cette échelle (comme l'index numpy
    # lui-même) ; à grande échelle on ne fusionnerait que les premiers
    # candidats de chaque méthode, par exemple le top-50 de chacune.
    semantic = index.search(query_vector, k=len(index))
    chunks = index.chunks
    position_of = {id(chunk): position for position, chunk in enumerate(chunks)}
    cosine = {position_of[id(result.chunk)]: result.score for result in semantic}
    semantic_rank = {
        position_of[id(result.chunk)]: rank
        for rank, result in enumerate(semantic, start=1)
    }

    bm25 = BM25Index(chunks)
    bm25_scores = bm25.scores(question)
    fused = {
        position: 1.0 / (RRF_K + rank) for position, rank in semantic_rank.items()
    }
    # Seuls les chunks contenant au moins un mot de la question (score
    # BM25 > 0) reçoivent le crédit lexical ; les autres gardent leur
    # seul crédit sémantique.
    for rank, (position, _score) in enumerate(
        bm25.search(question, k=len(index)), start=1
    ):
        fused[position] += 1.0 / (RRF_K + rank)

    # À score de fusion égal, le meilleur rang sémantique d'abord :
    # classement déterministe, et la sémantique reste l'arbitre.
    best_positions = sorted(
        fused, key=lambda position: (-fused[position], semantic_rank[position])
    )[:k]
    return [
        SearchResult(
            chunk=chunks[position],
            score=cosine[position],
            bm25_score=bm25_scores[position],
            fused_score=fused[position],
        )
        for position in best_positions
    ]


def format_results(results: list[SearchResult], max_chars: int = 300) -> str:
    """Formate les résultats pour un affichage en ligne de commande.

    Chaque résultat montre son rang dans le classement (hybride si les
    scores BM25/fusion sont présents), son score cosinus — celui que le
    seuil de refus compare —, sa citation vérifiable [document, p. X]
    et un extrait du texte, tronqué si besoin.
    """
    if not results:
        return "Aucun passage trouvé (index vide ?)."
    lines: list[str] = []
    for rank, result in enumerate(results, start=1):
        text = result.chunk.text.strip()
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "…"
        scores = f"score {result.score:.3f}"
        if result.bm25_score is not None and result.fused_score is not None:
            scores += (
                f" (BM25 {result.bm25_score:.3f},"
                f" fusion {result.fused_score:.4f})"
            )
        if result.rerank_score is not None:
            scores += f" (reranking {result.rerank_score:.3f})"
        lines.append(f"{rank}. {scores}  {result.chunk.citation}\n   {text}")
    return "\n\n".join(lines)
