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
from .index import SearchResult, VectorIndex

__all__ = [
    "Chunk",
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
]
