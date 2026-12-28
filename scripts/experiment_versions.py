"""Expérience : deux versions contradictoires d'un même document.

Corpus séparé du jeu d'évaluation figé (data/sample + data/eval) :
data/experiments/versions-contradictoires contient la politique de
télétravail fictive en version 1 (2 jours/semaine, 2024-2025) et en
version 2 (3 jours/semaine, depuis 2026), avec métadonnées
Document/Version/Validité. La question posée est celle qu'un employé
poserait sans connaître les versions.

Usage :
    PYTHONPATH=src .venv/bin/python scripts/experiment_versions.py
"""

from __future__ import annotations

import os
from pathlib import Path

from rag_assistant.answerability import FastEmbedAnswerabilityScorer
from rag_assistant.documents import chunk_document, load_document
from rag_assistant.embeddings import FastEmbedEmbedder
from rag_assistant.generation import answer_question
from rag_assistant.index import VectorIndex
from rag_assistant.retrieval import format_results, search_chunks

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "experiments" / "versions-contradictoires"
QUESTION = "Combien de jours de télétravail sont autorisés par semaine ?"


def main() -> None:
    cache = os.environ.get("FASTEMBED_CACHE_PATH") or str(ROOT / ".model-cache")
    chunks = []
    for path in sorted(CORPUS.glob("*.md")):
        chunks.extend(chunk_document(load_document(path)))
    embedder = FastEmbedEmbedder(cache_dir=cache)
    index = VectorIndex()
    index.add(chunks, embedder.embed([chunk.text for chunk in chunks]))
    results = search_chunks(index, embedder, QUESTION, k=5)
    print(f"Question : {QUESTION}\n")
    print(format_results(results))
    answer = answer_question(
        QUESTION,
        results,
        answerability_scorer=FastEmbedAnswerabilityScorer(cache_dir=cache),
    )
    print("\nRéponse :")
    print(answer.text)
    print(f"\nRefusée : {answer.refused} ; citations : {answer.citations}")


if __name__ == "__main__":
    main()
