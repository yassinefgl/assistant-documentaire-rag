"""Contrôle de répondabilité par modèle : la réponse est-elle dans le passage ?

Phase 3, étape 4 (2026-12-27). Le défaut mesuré en phase 2, étape 3 : le
seuil de refus sur le score cosinus (0,36) laisse passer 7 pièges proches
du sujet sur 8 dans le jeu de test (F1 du refus 0,200), parce que la
similarité cosinus mesure la *proximité de sujet* entre la question et le
passage, pas la présence de la réponse dedans. « Congés pour un
déménagement » (0,630) parle le vocabulaire du document congés, mais le
document ne parle pas de déménagement. Le contrôle lexical mesuré en
phase 2, étape 2 (part des mots de la question présents dans les
passages) a été écarté : il refusait aussi des questions valides
reformulées, et ne voyait pas « mariage », présent dans le corpus.

Ici, un *cross-encoder* lit la question et chaque passage *ensemble*
(une seule passe du modèle sur la paire, contrairement aux embeddings qui
encodent question et passages séparément) et produit un score de
pertinence de la paire. C'est la famille de modèles utilisée pour le
reranking en production ; on réutilise son score comme garde de
répondabilité : on répond seulement si le meilleur score sur les
passages récupérés atteint un seuil calibré sur le jeu de calibration
(voir `docs/evaluation.md`). Honnêteté sur ce que le score est : une
pertinence apprise sur des données de reranking, pas une preuve logique
que la réponse est contenue dans le passage (ce serait un modèle
d'entailment/NLI, autre famille). Il peut donc encore se tromper dans
les deux sens ; c'est la mesure avant/après qui dit s'il aide ici.

Modèle : `BAAI/bge-reranker-v2-m3-int8`, multilingue (français inclus),
licence Apache-2.0 d'après le catalogue fastembed installé, ~0,57 Go en
ONNX INT8, exécuté en local via fastembed comme les embeddings : aucun
document ne quitte la machine, pas de clé API. Le prix : un deuxième
modèle à télécharger et une inférence par passage récupéré (top-5 donc
5 paires par question), là où le seuil cosinus était gratuit.

Le reste de la chaîne ne change pas, pour isoler la variable mesurée :
recherche hybride inchangée, contexte donné au générateur toujours
filtré au cosinus ≥ 0,20, génération extractive inchangée. Seule la
décision « a-t-on le droit de répondre ? » change de base : meilleur
score cross-encoder contre seuil calibré, au lieu du meilleur cosinus
contre 0,36. Deux conséquences assumées :

- Un piège à cosinus élevé peut être refusé si le cross-encoder juge
  qu'aucun passage ne répond à la question.
- Une vraie question à cosinus sous 0,36 (parking vélo, 0,327 dans le
  jeu de test, refusée à tort par l'ancien gate) peut être acceptée si
  le cross-encoder valide un passage. Si alors aucun passage n'atteint
  le seuil de contexte 0,20, on donne au générateur le passage au
  meilleur score cross-encoder : jamais zéro passage quand on répond.

Activation par défaut : décidée par une règle fixée *avant* la mesure du
2026-12-27 — activer seulement si, sur le jeu de calibration, le F1 du
refus du nouveau gate est strictement meilleur que l'ancien (0,769) et
que les refus à tort ne dépassent pas l'ancien (0). Le jeu de test ne
sert ni à choisir le seuil ni à décider l'activation. Le résultat de
cette règle est noté dans `docs/evaluation.md` et le journal.

Phase 3, étape 6 (2026-12-30) : vérification phrase par phrase. Le gate
ci-dessus note des passages entiers ; les 2 pièges restants du test
(déménagement, télétravail depuis l'étranger) passent parce que le
passage entier est proche du sujet. Idée mesurée : noter aussi chaque
phrase des passages récupérés avec le même cross-encoder, et exiger
qu'au moins une phrase atteigne un seuil calibré sur la calibration.
Une phrase précise qui répond devrait scorer haut ; un passage proche
du sujet sans la réponse ne contient aucune telle phrase. Règle
d'activation fixée sur la calibration seule, avant de mesurer le test :
activer par défaut seulement si la séparation de calibration (pire
question valide moins meilleur piège) est au moins aussi large que
celle du gate passage (0,24) et si le F1 de calibration reste parfait.
Résultat et décision dans `docs/evaluation.md` et le journal.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Protocol, Sequence

from .index import SearchResult
from .refusal import DEFAULT_CONTEXT_THRESHOLD, REFUSAL_MESSAGE

DEFAULT_ANSWERABILITY_MODEL = "BAAI/bge-reranker-v2-m3-int8"

# Seuil calibré le 2026-12-27 sur les 40 questions de calibration
# uniquement (balayage, optimum du F1 du refus, candidat médian de
# l'intervalle optimal arrondi à 3 décimales ; voir docs/evaluation.md).
# Sur la calibration, il sépare parfaitement : pire question valide à
# -3,324 (ordinateur en panne), meilleur piège à -3,562 (mariage) — une
# marge de 0,24 seulement, donc un seuil à revalider sur un jeu plus
# grand avant tout usage réel, comme le seuil cosinus avant lui.
DEFAULT_ANSWERABILITY_THRESHOLD = -3.443

# Activation par défaut dans le CLI et le serveur, selon la règle fixée
# avant mesure (voir docstring du module). `answer_question` lui-même
# reste en mode cosinus tant qu'on ne lui injecte pas de scorer : la
# bibliothèque ne télécharge pas 0,57 Go de modèle en silence, ce sont
# les points d'entrée (scripts/ask.py, scripts/serve.py) qui injectent
# le vrai scorer quand ce drapeau est vrai.
# Mesuré le 2026-12-27 : sur la calibration, F1 du refus 1,000 contre
# 0,769 pour l'ancien gate et 0 refus à tort comme l'ancien — la règle
# fixée avant mesure est remplie, le gate est donc activé par défaut
# dans le CLI et le serveur (--no-answerability pour revenir au cosinus).
DEFAULT_ANSWERABILITY_ENABLED = True

# Étape 6 : seuil phrase calibré le 2026-12-30 sur la calibration
# uniquement (balayage, optimum du F1 du refus du score phrase seul,
# candidat médian arrondi à 3 décimales ; voir docs/evaluation.md).
# Séparation de calibration quasi nulle (pire valide -0,897, meilleur
# piège -0,902) : la règle d'activation fixée avant la mesure du test
# (marge au moins égale aux 0,24 du gate passage) n'est pas remplie,
# donc la vérification phrase reste optionnelle et désactivée par
# défaut (--sentence-gate pour l'essayer), même si le test la juge.
DEFAULT_SENTENCE_THRESHOLD = -0.899
DEFAULT_SENTENCE_GATE_ENABLED = False


class AnswerabilityScorer(Protocol):
    """Interface commune : question + passages -> un score par passage.

    Plus le score est haut, plus le modèle juge que le passage répond à
    la question. L'échelle dépend du modèle (logits non bornés pour le
    cross-encoder BGE) : seul le seuil calibré sur la même échelle a un
    sens, jamais une valeur absolue lue « au feeling ».
    """

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        ...


class FastEmbedAnswerabilityScorer:
    """Cross-encoder multilingue local (ONNX via fastembed).

    Chargement paresseux, comme `FastEmbedEmbedder` : construire
    l'objet ne télécharge rien, le modèle (~0,57 Go) n'est chargé qu'au
    premier score. Les tests injectent un faux scorer et ne téléchargent
    jamais le modèle. `cache_dir` suit la même convention que les
    embeddings : paramètre explicite, sinon `FASTEMBED_CACHE_PATH`,
    sinon le cache par défaut de fastembed — dans l'image Docker, le
    modèle pré-téléchargé au build doit être retrouvé au démarrage.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_ANSWERABILITY_MODEL,
        cache_dir: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir or os.environ.get("FASTEMBED_CACHE_PATH")
        self._model = None

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []  # rien à scorer : ne pas charger le modèle pour rien
        if self._model is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
            except ImportError as exc:  # message clair plutôt qu'un traceback
                raise ImportError(
                    "fastembed n'est pas installé : pip install -r requirements.txt"
                ) from exc
            self._model = TextCrossEncoder(
                model_name=self.model_name, cache_dir=self.cache_dir
            )
        # rerank lit chaque paire (question, passage) ensemble et rend un
        # score par passage, dans l'ordre d'entrée.
        return [float(s) for s in self._model.rerank(question, list(passages))]


@dataclass(frozen=True)
class AnswerabilityDecision:
    """Résultat du gate de répondabilité : répondre, ou refuser."""

    should_answer: bool
    best_score: float | None  # meilleur score cross-encoder, None si aucun passage
    threshold: float  # seuil de répondabilité comparé au meilleur score
    best_cosine: float | None  # meilleur cosinus, pour la transparence
    context_threshold: float  # seuil de contexte cosinus appliqué
    kept_results: tuple[SearchResult, ...]  # passages donnés au générateur
    # Étape 6 : meilleur score phrase et son seuil, None si la
    # vérification phrase par phrase n'est pas demandée.
    sentence_score: float | None = None
    sentence_threshold: float | None = None

    @property
    def message(self) -> str | None:
        """Message de refus à montrer à l'utilisateur, None si on répond."""
        return None if self.should_answer else REFUSAL_MESSAGE


def split_sentences(text: str) -> list[str]:
    """Découpe un passage en phrases, marqueurs Markdown nettoyés.

    Même découpage que le générateur extractif : la vérification phrase
    (étape 6) note exactement les phrases candidates à la réponse.
    Les fragments de moins de 4 mots (titres, en-têtes) sont écartés :
    ils ne peuvent pas contenir une réponse.
    """
    cleaned = re.sub(r"#+\s*", "", text).strip()
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [
        part.strip()
        for part in parts
        if part.strip() and len(part.split()) >= 4
    ]


def decide_answerability(
    question: str,
    results: list[SearchResult],
    scorer: AnswerabilityScorer,
    threshold: float = DEFAULT_ANSWERABILITY_THRESHOLD,
    context_threshold: float = DEFAULT_CONTEXT_THRESHOLD,
    sentence_threshold: float | None = None,
) -> AnswerabilityDecision:
    """Décide si un passage récupéré répond vraiment à la question.

    Le scorer note chaque passage du top-k récupéré (pas seulement ceux
    au-dessus du seuil de contexte : le bon passage peut être sous 0,20
    en cosinus et quand même contenir la réponse). Exception : si tous
    les résultats portent déjà un `rerank_score` (reranking, étape 5,
    même modèle et même échelle), ces scores sont réutilisés tels quels
    au lieu de relancer le modèle sur les mêmes paires. On répond si le
    meilleur score atteint le seuil calibré. Le contexte donné au
    générateur reste celui de l'ancien gate — passages au cosinus
    ≥ `context_threshold` — pour isoler la variable mesurée ; si aucun
    passage n'atteint ce seuil alors que le gate passe, on donne le
    passage au meilleur score cross-encoder, jamais zéro passage. En
    cas de refus, aucun passage n'est gardé et le générateur ne sera
    pas appelé, comme avec l'ancien gate.

    Étape 6 : si `sentence_threshold` est fourni, deuxième condition —
    la meilleure phrase des passages récupérés, notée par le même
    scorer, doit aussi atteindre ce seuil. Les deux conditions sont en
    ET : le gate passage garde son rôle, la phrase ne peut que refuser
    davantage, jamais accepter ce que le passage refuse.
    """
    if math.isnan(threshold):
        raise ValueError("Le seuil de répondabilité ne doit pas être NaN")
    if sentence_threshold is not None and math.isnan(sentence_threshold):
        raise ValueError("Le seuil phrase ne doit pas être NaN")
    if not -1.0 <= context_threshold <= 1.0:
        raise ValueError(
            "Le seuil de contexte doit être un score cosinus entre -1 et 1"
        )
    if not results:
        # Aucun passage : refus sans appeler le modèle, il n'y a rien à noter.
        return AnswerabilityDecision(
            should_answer=False,
            best_score=None,
            threshold=threshold,
            best_cosine=None,
            context_threshold=context_threshold,
            kept_results=(),
            sentence_threshold=sentence_threshold,
        )
    if all(result.rerank_score is not None for result in results):
        # Reranking (étape 5) : le même cross-encoder a déjà noté ces
        # paires pour reclasser les candidats. Réutiliser ses scores
        # évite une deuxième inférence sur les mêmes passages, et le
        # meilleur score est inchangé : le candidat le mieux noté est
        # forcément dans le top-k final trié par ce score.
        scores = [result.rerank_score for result in results]
    else:
        scores = scorer.score(question, [result.chunk.text for result in results])
    if len(scores) != len(results):
        raise ValueError(
            "Le scorer de répondabilité doit rendre un score par passage "
            f"({len(scores)} scores pour {len(results)} passages)"
        )
    if any(math.isnan(score) for score in scores):
        raise ValueError("Le scorer de répondabilité a rendu un score NaN")
    best_index = max(range(len(results)), key=lambda i: scores[i])
    best_score = scores[best_index]
    should_answer = best_score >= threshold
    sentence_score: float | None = None
    if sentence_threshold is not None:
        sentences = [
            sentence
            for result in results
            for sentence in split_sentences(result.chunk.text)
        ]
        if sentences:
            sentence_scores = scorer.score(question, sentences)
            if len(sentence_scores) != len(sentences):
                raise ValueError(
                    "Le scorer de répondabilité doit rendre un score par "
                    f"phrase ({len(sentence_scores)} scores pour "
                    f"{len(sentences)} phrases)"
                )
            if any(math.isnan(score) for score in sentence_scores):
                raise ValueError("Le scorer de répondabilité a rendu un score NaN")
            sentence_score = max(sentence_scores)
        # Aucune phrase exploitable = rien ne prouve la réponse : refus.
        should_answer = should_answer and (
            sentence_score is not None and sentence_score >= sentence_threshold
        )
    if not should_answer:
        kept: tuple[SearchResult, ...] = ()
    else:
        kept = tuple(
            result for result in results if result.score >= context_threshold
        )
        if not kept:
            # Gate passé mais contexte cosinus vide : le passage que le
            # modèle a jugé répondant devient le contexte, seul.
            kept = (results[best_index],)
    return AnswerabilityDecision(
        should_answer=should_answer,
        best_score=best_score,
        threshold=threshold,
        best_cosine=max(result.score for result in results),
        context_threshold=context_threshold,
        kept_results=kept,
        sentence_score=sentence_score,
        sentence_threshold=sentence_threshold,
    )
