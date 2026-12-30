"""Génération de la réponse, avec citations et refus hors corpus.

Étape 4 du projet. L'ordre des opérations est le point important :

1. On décide d'abord si on a le droit de répondre (`refusal.py`, seuil de
   refus sur le meilleur score). Si aucun passage n'atteint ce seuil, on
   refuse *sans appeler le générateur* : un modèle ne peut pas halluciner
   une réponse qu'on ne lui demande pas.
2. Si on répond, le générateur reçoit les passages au-dessus du seuil de
   *contexte*, plus bas que le seuil de refus (découplage mesuré en
   phase 2, étape 2 : le bon document classé 2e sous 0,36 ne doit pas
   être écarté), jamais tout le top-k sans filtre : les passages hors
   sujet sont une source d'hallucinations.
3. Les citations sont ajoutées par le code, à partir des passages que le
   générateur déclare avoir utilisés, pas écrites par le générateur lui-même :
   une citation inventée par un modèle serait pire qu'aucune citation.

Générateur par défaut : `ExtractiveGenerator`. Il ne reformule rien, il
sélectionne les phrases des documents les plus proches de la question et les
cite telles quelles. Avantage : zéro hallucination possible, aucun coût,
aucune donnée qui quitte la machine, et ça marche sans clé API. Limite
assumée : la réponse est moins fluide qu'avec un LLM. `build_prompt` prépare
le branchement d'un LLM (même interface `Generator`) : le prompt impose de
répondre uniquement avec les passages fournis et de citer chaque affirmation.
Le choix du fournisseur LLM (API hébergée vs modèle local) est une décision
coût/confidentialité à prendre explicitement, pas un défaut silencieux.

Phase 3, étape 4 : la décision de refus peut aussi être prise par le
contrôle de répondabilité par modèle (`answerability.py`, cross-encoder
question+passage) quand un scorer est injecté dans `answer_question`.
Sans scorer, comportement inchangé : seuil cosinus 0,36. Dans les deux
cas le refus précède la génération et le contexte reste filtré au
cosinus ≥ 0,20 (avec repli sur le meilleur passage du cross-encoder si
le contexte serait vide).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Protocol, Sequence

from .answerability import (
    DEFAULT_ANSWERABILITY_THRESHOLD,
    AnswerabilityScorer,
    decide_answerability,
)
from .conflicts import detect_version_conflicts
from .index import SearchResult
from .refusal import (
    DEFAULT_CONTEXT_THRESHOLD,
    DEFAULT_REFUSAL_THRESHOLD,
    REFUSAL_MESSAGE,
    decide_refusal,
)


@dataclass(frozen=True)
class Answer:
    """Réponse finale : texte, citations vérifiables, ou refus motivé."""

    text: str
    citations: tuple[str, ...]  # ex. ("[politique-conges.md, p. 1]",)
    refused: bool
    best_score: float | None  # meilleur score cosinus, None si aucun résultat
    threshold: float  # seuil de refus cosinus (décision si pas de scorer)
    context_threshold: float  # seuil de contexte effectivement appliqué
    # Contrôle de répondabilité (phase 3) : None quand le gate cosinus
    # a décidé, sinon le meilleur score cross-encoder et son seuil.
    answerability_score: float | None = None
    answerability_threshold: float | None = None
    # Passages réellement donnés au générateur (vide en cas de refus) :
    # l'API les expose comme sources sans refiltrer de son côté, ce qui
    # compte quand le repli répondabilité garde un passage sous 0,20.
    kept_results: tuple[SearchResult, ...] = ()
    # Avertissements de versions contradictoires (conflicts.py) : vide
    # sauf si les passages gardés contiennent plusieurs versions du
    # même document. Le texte de la réponse commence alors par eux.
    version_conflicts: tuple[str, ...] = ()
    # Vérification phrase (étape 6) : None si non demandée, sinon
    # meilleure phrase notée et son seuil.
    sentence_score: float | None = None
    sentence_threshold: float | None = None


@dataclass(frozen=True)
class Generation:
    """Texte généré + passages réellement utilisés (pour les citations)."""

    text: str
    used_results: tuple[SearchResult, ...]


class Generator(Protocol):
    """Interface commune : question + passages gardés -> génération citée."""

    def generate(
        self, question: str, results: Sequence[SearchResult]
    ) -> Generation:
        ...


def build_prompt(question: str, results: Sequence[SearchResult]) -> str:
    """Prompt strict pour un futur LLM : passages seuls, citations obligatoires.

    Seuls les passages gardés par le seuil de contexte sont inclus. L'instruction de
    refus est une deuxième ligne de défense : le refus principal est déjà
    décidé avant, sur le score (`refusal.py`), sans faire confiance au modèle.
    """
    passages = "\n\n".join(
        f"{result.chunk.citation}\n{result.chunk.text.strip()}" for result in results
    )
    return (
        "Tu es un assistant documentaire d'entreprise. Réponds à la question "
        "uniquement à partir des passages ci-dessous, sans utiliser aucune "
        "autre connaissance. Cite la source de chaque affirmation sous la "
        "forme [document, p. X]. Si les passages ne contiennent pas la "
        "réponse, dis exactement : « Je ne sais pas. »\n\n"
        f"Passages :\n{passages}\n\n"
        f"Question : {question.strip()}\n\n"
        "Réponse :"
    )


# Mots-outils français : ils ne disent rien du sujet de la question, donc ils
# ne doivent pas compter dans le choix des phrases de la réponse extractive.
_STOPWORDS = {
    "a", "ai", "au", "aux", "avec", "ce", "combien", "comment", "dans", "de",
    "des", "du", "en", "est", "et", "il", "je", "la", "le", "les", "par",
    "pour", "que", "quel", "quelle", "quels", "quelles", "qui", "se", "sur",
    "un", "une",
}


def _content_words(text: str) -> set[str]:
    """Mots significatifs, sans accents ni casse (« Congés » -> {"conges"})."""
    normalized = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(c for c in normalized if not unicodedata.combining(c))
    return {
        word
        for word in re.findall(r"[a-z0-9]+", ascii_text)
        if word not in _STOPWORDS and len(word) > 2
    }


def _sentences(text: str) -> list[str]:
    """Découpe un chunk en phrases, en nettoyant les marqueurs Markdown."""
    cleaned = re.sub(r"#+\s*", "", text).strip()
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [part.strip() for part in parts if part.strip()]


class ExtractiveGenerator:
    """Réponse = phrases exactes des documents, choisies et citées.

    Pour chaque passage gardé, on retient sa phrase qui partage le plus de
    mots significatifs avec la question, puis on ne garde que les phrases
    dont ce recouvrement vaut au moins la moitié du meilleur : sur le corpus
    de démo, le seuil de refus d'alors (0,20, recalibré depuis) laissait passer des passages voisins
    (scores 0,397 et 0,343 pour la question congés) dont les phrases
    n'apportent rien à la réponse. Rien n'est reformulé : ce que
    l'utilisateur lit est mot pour mot dans le document cité.
    """

    def __init__(self, max_sentences: int = 3) -> None:
        if max_sentences <= 0:
            raise ValueError("max_sentences doit être positif")
        self.max_sentences = max_sentences

    def generate(
        self, question: str, results: Sequence[SearchResult]
    ) -> Generation:
        question_words = _content_words(question)
        candidates: list[tuple[int, str, SearchResult]] = []
        for result in results:
            sentences = _sentences(result.chunk.text)
            if not sentences:
                continue
            best = max(
                sentences,
                key=lambda s: len(question_words & _content_words(s)),
            )
            overlap = len(question_words & _content_words(best))
            candidates.append((overlap, best, result))
        if not candidates:
            return Generation(text="", used_results=())
        best_overlap = max(overlap for overlap, _, _ in candidates)
        # Au moins un mot commun, et au moins la moitié du meilleur score :
        # écarte les passages voisins gardés par le seuil de contexte mais hors sujet.
        minimum = max(1, (best_overlap + 1) // 2)
        chosen = [c for c in candidates if c[0] >= minimum][: self.max_sentences]
        if not chosen:  # question sans mot commun avec les passages
            chosen = candidates[:1]
        text = "\n".join(
            f"{sentence} {result.chunk.citation}"
            for _, sentence, result in chosen
        )
        return Generation(
            text=text, used_results=tuple(result for _, _, result in chosen)
        )


def answer_question(
    question: str,
    results: list[SearchResult],
    generator: Generator | None = None,
    threshold: float = DEFAULT_REFUSAL_THRESHOLD,
    context_threshold: float = DEFAULT_CONTEXT_THRESHOLD,
    answerability_scorer: AnswerabilityScorer | None = None,
    answerability_threshold: float = DEFAULT_ANSWERABILITY_THRESHOLD,
    sentence_threshold: float | None = None,
) -> Answer:
    """Répond à partir des résultats de recherche, ou refuse hors corpus.

    Le refus est décidé avant toute génération, et le générateur ne voit
    que les passages au-dessus du seuil de contexte. Deux gates possibles
    pour le refus, jamais les deux à la fois (on mesure une variable) :

    - sans `answerability_scorer` : l'ancien gate, meilleur score cosinus
      contre `threshold` (0,36 calibré) ;
    - avec un scorer injecté : le contrôle de répondabilité par modèle
      (phase 3, `answerability.py`), meilleur score cross-encoder contre
      `answerability_threshold` calibré. `threshold` reste rapporté pour
      la transparence mais ne décide plus.

    Les citations finales sont déduites des passages utilisés et ajoutées
    par le code (voir docstring du module).
    """
    question = question.strip()
    if not question:
        raise ValueError("La question ne doit pas être vide")

    if answerability_scorer is not None:
        decision = decide_answerability(
            question,
            results,
            answerability_scorer,
            threshold=answerability_threshold,
            context_threshold=context_threshold,
            sentence_threshold=sentence_threshold,
        )
        best_score = decision.best_cosine
        effective_context = decision.context_threshold
        answerability_score: float | None = decision.best_score
        applied_answerability_threshold: float | None = answerability_threshold
    else:
        cosine_decision = decide_refusal(
            results, threshold=threshold, context_threshold=context_threshold
        )
        decision = cosine_decision
        best_score = cosine_decision.best_score
        effective_context = cosine_decision.context_threshold
        answerability_score = None
        applied_answerability_threshold = None

    if not decision.should_answer:
        return Answer(
            text=REFUSAL_MESSAGE,
            citations=(),
            refused=True,
            best_score=best_score,
            threshold=threshold,
            context_threshold=effective_context,
            answerability_score=answerability_score,
            answerability_threshold=applied_answerability_threshold,
            kept_results=(),
            sentence_score=getattr(decision, "sentence_score", None),
            sentence_threshold=getattr(decision, "sentence_threshold", None),
        )

    kept = decision.kept_results
    generation = (generator or ExtractiveGenerator()).generate(question, kept)
    text = generation.text.strip()
    # Versions contradictoires du même document parmi les passages
    # gardés : avertissement explicite en tête de réponse, et les deux
    # versions citées, plutôt qu'un choix silencieux (conflicts.py).
    conflicts = detect_version_conflicts(kept)
    warnings = tuple(conflict.warning for conflict in conflicts)
    if warnings:
        text = "\n\n".join((*warnings, text)) if text else "\n\n".join(warnings)
    # Citations dédupliquées, dans l'ordre des passages réellement utilisés,
    # complétées par les versions en conflit si le générateur n'en a
    # retenu qu'une.
    conflict_citations = tuple(
        citation
        for conflict in conflicts
        for _, _, citation in conflict.versions
    )
    citations = tuple(
        dict.fromkeys(
            [r.chunk.citation for r in generation.used_results]
            + list(conflict_citations)
        )
    )
    if citations:
        text = f"{text}\n\nSources : {', '.join(citations)}"
    return Answer(
        text=text,
        citations=citations,
        refused=False,
        best_score=best_score,
        threshold=threshold,
        context_threshold=effective_context,
        answerability_score=answerability_score,
        answerability_threshold=applied_answerability_threshold,
        kept_results=tuple(kept),
        version_conflicts=warnings,
        sentence_score=getattr(decision, "sentence_score", None),
        sentence_threshold=getattr(decision, "sentence_threshold", None),
    )
