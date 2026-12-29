"""Assistant documentaire d'entreprise (RAG)."""

from .answerability import (
    DEFAULT_ANSWERABILITY_ENABLED,
    DEFAULT_ANSWERABILITY_MODEL,
    DEFAULT_ANSWERABILITY_THRESHOLD,
    AnswerabilityDecision,
    AnswerabilityScorer,
    FastEmbedAnswerabilityScorer,
    decide_answerability,
)
from .conflicts import VersionConflict, detect_version_conflicts
from .documents import (
    Chunk,
    Page,
    chunk_document,
    chunk_page,
    load_document,
    load_pdf_document,
    load_text_document,
)
from .embeddings import FastEmbedEmbedder, HashingEmbedder
from .evaluation import (
    CaseResult,
    EvalCase,
    Metrics,
    calibrate_answerability_threshold,
    calibrate_threshold,
    evaluate,
    format_report,
    load_dataset,
    replay_answerability,
    split_dataset,
)
from .generation import (
    Answer,
    ExtractiveGenerator,
    Generation,
    answer_question,
    build_prompt,
)
from .index import SearchResult, VectorIndex
from .refusal import (
    DEFAULT_CONTEXT_THRESHOLD,
    DEFAULT_REFUSAL_THRESHOLD,
    RefusalDecision,
    decide_refusal,
)
from .reranking import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_RERANK_ENABLED,
    rerank_results,
    search_with_reranking,
)
from .retrieval import format_results, search_chunks

__all__ = [
    "Answer",
    "AnswerabilityDecision",
    "AnswerabilityScorer",
    "DEFAULT_ANSWERABILITY_ENABLED",
    "DEFAULT_ANSWERABILITY_MODEL",
    "DEFAULT_ANSWERABILITY_THRESHOLD",
    "FastEmbedAnswerabilityScorer",
    "decide_answerability",
    "Chunk",
    "VersionConflict",
    "detect_version_conflicts",
    "ExtractiveGenerator",
    "Generation",
    "Page",
    "SearchResult",
    "VectorIndex",
    "FastEmbedEmbedder",
    "HashingEmbedder",
    "chunk_document",
    "chunk_page",
    "load_document",
    "load_pdf_document",
    "load_text_document",
    "format_results",
    "search_chunks",
    "DEFAULT_CANDIDATE_K",
    "DEFAULT_RERANK_ENABLED",
    "rerank_results",
    "search_with_reranking",
    "DEFAULT_CONTEXT_THRESHOLD",
    "DEFAULT_REFUSAL_THRESHOLD",
    "RefusalDecision",
    "decide_refusal",
    "answer_question",
    "build_prompt",
    "CaseResult",
    "EvalCase",
    "Metrics",
    "calibrate_answerability_threshold",
    "calibrate_threshold",
    "evaluate",
    "format_report",
    "load_dataset",
    "replay_answerability",
    "split_dataset",
]
