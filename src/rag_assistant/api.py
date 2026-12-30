"""API FastAPI + interface de chat : le projet devient utilisable.

Étape 5 du projet. Jusqu'ici tout passait par la ligne de commande
(`scripts/ask.py`) ; ici on expose la même chaîne (recherche top-k, seuil de
refus, génération citée) derrière une API HTTP, avec une page de chat simple
servie à la racine.

Choix à défendre en entretien :

- L'API ne réimplémente rien : elle appelle `search_chunks` puis
  `answer_question`, exactement comme le CLI. Une seule logique métier,
  plusieurs interfaces (CLI aujourd'hui, web ici, Slack demain).
- `create_app(index, embedder)` reçoit ses dépendances en paramètres au lieu
  de les charger en variables globales : les tests injectent la baseline
  lexicale (`HashingEmbedder`) et un petit index en mémoire, sans modèle à
  télécharger ni index sur disque. Le vrai chargement (index sauvegardé +
  modèle multilingue) se fait dans `scripts/serve.py`, au démarrage.
- La réponse JSON expose `refused`, `best_score`, `threshold` (seuil de
  refus) et `context_threshold` (seuil de contexte, plus bas depuis le
  découplage de la phase 2) en plus du texte : l'interface peut afficher
  honnêtement « refusé, meilleur score 0,08 < seuil 0,36 » au lieu d'un
  mystérieux « je ne sais pas », et ces champs serviront à l'évaluation
  (étape 6).
- Les sources retournées sont les passages gardés par le seuil de contexte
  (ceux que le générateur a réellement vus), avec document, page, score
  et extrait :
  l'utilisateur peut vérifier chaque citation. En cas de refus, la liste est
  vide : montrer des passages hors sujet laisserait croire qu'ils fondent
  la réponse.
- Validation par Pydantic : question vide, k hors bornes ou seuil hors
  [-1, 1] sont rejetés en 422 avant d'atteindre le code métier.
- Phase 3, étape 4 : si un scorer de répondabilité est injecté dans
  `create_app` (le serveur le fait quand le gate est activé), la
  décision de refus vient du cross-encoder et la réponse expose
  `answerability_score` / `answerability_threshold` en plus des scores
  cosinus. Sans scorer, comportement inchangé et ces champs valent
  `null`. Les sources sont les passages réellement donnés au générateur
  (`Answer.kept_results`), y compris le passage de repli sous le seuil
  de contexte quand le gate répondabilité l'a validé.
- Phase 3, étape 5 : si un scorer de reranking est injecté, les
  candidats hybrides (top-`candidate_k`) sont reclassés par le
  cross-encoder avant le gate et la génération ; les sources exposent
  alors aussi leur `rerank_score`. Le serveur injecte la même instance
  que le gate quand les deux sont activés : un seul passage du modèle.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .answerability import (
    DEFAULT_ANSWERABILITY_THRESHOLD,
    AnswerabilityScorer,
)
from .embeddings import Embedder
from .generation import answer_question
from .index import VectorIndex
from .refusal import DEFAULT_REFUSAL_THRESHOLD
from .reranking import DEFAULT_CANDIDATE_K, search_with_reranking
from .retrieval import search_chunks

_CHAT_PAGE = Path(__file__).parent / "static" / "index.html"
_EXCERPT_CHARS = 300


class AskRequest(BaseModel):
    """Question posée à l'assistant."""

    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)  # passages cherchés
    # Seuil cosinus : ne décide que sans scorer de répondabilité injecté.
    threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    # Seuil cross-encoder (échelle du modèle, non bornée) : ne décide
    # que si un scorer de répondabilité est injecté dans l'application.
    answerability_threshold: float | None = Field(default=None)


class SourceOut(BaseModel):
    """Un passage gardé par le seuil de contexte, tel que vu par le générateur."""

    document: str
    page: int
    citation: str  # ex. "[politique-conges.md, p. 1]"
    score: float  # similarité cosinus avec la question
    excerpt: str
    # Score cross-encoder du reranking (étape 5), null sans reranking.
    rerank_score: float | None = None


class AskResponse(BaseModel):
    """Réponse citée, ou refus motivé par les scores."""

    answer: str
    refused: bool
    citations: list[str]
    sources: list[SourceOut]
    best_score: float | None  # meilleur cosinus, None si l'index est vide
    threshold: float  # seuil de refus cosinus (décision sans scorer)
    context_threshold: float  # seuil de contexte effectivement appliqué
    # Gate répondabilité (phase 3) : null quand le cosinus a décidé.
    answerability_score: float | None = None
    answerability_threshold: float | None = None
    # Avertissements de versions contradictoires (conflicts.py), vide
    # sauf conflit détecté parmi les passages gardés.
    version_conflicts: list[str] = []
    # Vérification phrase (étape 6) : null si non demandée.
    sentence_score: float | None = None
    sentence_threshold: float | None = None


def create_app(
    index: VectorIndex,
    embedder: Embedder,
    threshold: float = DEFAULT_REFUSAL_THRESHOLD,
    answerability_scorer: AnswerabilityScorer | None = None,
    answerability_threshold: float = DEFAULT_ANSWERABILITY_THRESHOLD,
    rerank_scorer: AnswerabilityScorer | None = None,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    sentence_threshold: float | None = None,
) -> FastAPI:
    """Construit l'application autour d'un index et d'un embedder donnés.

    Sans `answerability_scorer`, le refus reste le gate cosinus
    historique (les tests injectent la baseline lexicale, aucun modèle à
    télécharger). Le serveur injecte le vrai cross-encoder quand le gate
    répondabilité est activé (voir `scripts/serve.py`). Sans
    `rerank_scorer`, la recherche hybride top-k alimente directement le
    gate ; avec, les candidats top-`candidate_k` sont d'abord reclassés
    (étape 5). Passer la même instance aux deux paramètres quand les
    deux sont activés : les scores du reranking sont réutilisés par le
    gate, sans deuxième inférence.
    """
    app = FastAPI(
        title="Assistant documentaire d'entreprise (RAG)",
        description=(
            "Répond uniquement à partir des documents indexés, cite ses "
            "sources, et refuse quand la réponse n'y est pas."
        ),
    )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def chat_page() -> str:
        return _CHAT_PAGE.read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict:
        """Sonde simple : le service répond, et sur combien de chunks."""
        return {"status": "ok", "chunks": len(index)}

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        question = request.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Question vide")
        seuil = threshold if request.threshold is None else request.threshold
        seuil_repondabilite = (
            answerability_threshold
            if request.answerability_threshold is None
            else request.answerability_threshold
        )
        if rerank_scorer is not None:
            results = search_with_reranking(
                index,
                embedder,
                question,
                rerank_scorer,
                k=request.k,
                candidate_k=max(candidate_k, request.k),
            )
        else:
            results = search_chunks(index, embedder, question, k=request.k)
        answer = answer_question(
            question,
            results,
            threshold=seuil,
            answerability_scorer=answerability_scorer,
            answerability_threshold=seuil_repondabilite,
            sentence_threshold=sentence_threshold,
        )
        # Sources = passages réellement donnés au générateur, donc ceux
        # du contexte (plus le repli répondabilité éventuel). Vide en
        # cas de refus (voir docstring).
        sources = [
            SourceOut(
                document=result.chunk.source,
                page=result.chunk.page,
                citation=result.chunk.citation,
                score=result.score,
                excerpt=result.chunk.text.strip()[:_EXCERPT_CHARS],
                rerank_score=result.rerank_score,
            )
            for result in answer.kept_results
        ]
        return AskResponse(
            answer=answer.text,
            refused=answer.refused,
            citations=list(answer.citations),
            sources=sources,
            best_score=answer.best_score,
            threshold=answer.threshold,
            context_threshold=answer.context_threshold,
            answerability_score=answer.answerability_score,
            answerability_threshold=answer.answerability_threshold,
            version_conflicts=list(answer.version_conflicts),
            sentence_score=answer.sentence_score,
            sentence_threshold=answer.sentence_threshold,
        )

    return app
