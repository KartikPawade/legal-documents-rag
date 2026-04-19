"""Runtime-checkable Protocols — concrete impls don't import base classes.

Agent code depends on these; the Qdrant + Cohere implementations are wired in
at app startup. This is what lets us swap Qdrant for another vector store or
Cohere for BGE without touching the rest of the code.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from legal_rag.domain import RetrievedChunk
from legal_rag.domain.models import RetrievalFilters


@runtime_checkable
class VectorStore(Protocol):
    async def search_dense(
        self,
        *,
        query_vector: list[float],
        top_k: int,
        qdrant_filter=None,
    ) -> list[RetrievedChunk]: ...

    async def search_sparse(
        self,
        *,
        query_text: str,
        top_k: int,
        qdrant_filter=None,
    ) -> list[RetrievedChunk]: ...


@runtime_checkable
class SparseIndex(Protocol):
    async def search(self, query_text: str, top_k: int) -> list[RetrievedChunk]: ...


@runtime_checkable
class Reranker(Protocol):
    async def rerank(
        self,
        *,
        query: str,
        candidates: list[RetrievedChunk],
        top_n: int,
    ) -> list[RetrievedChunk]: ...


__all__ = ["Reranker", "RetrievalFilters", "SparseIndex", "VectorStore"]
