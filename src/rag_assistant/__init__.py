"""Assistant documentaire d'entreprise (RAG)."""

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
    calibrate_threshold,
    evaluate,
    format_report,
    load_dataset,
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
from .retrieval import format_results, search_chunks

__all__ = [
    "Answer",
    "Chunk",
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
    "DEFAULT_CONTEXT_THRESHOLD",
    "DEFAULT_REFUSAL_THRESHOLD",
    "RefusalDecision",
    "decide_refusal",
    "answer_question",
    "build_prompt",
    "CaseResult",
    "EvalCase",
    "Metrics",
    "calibrate_threshold",
    "evaluate",
    "format_report",
    "load_dataset",
]
