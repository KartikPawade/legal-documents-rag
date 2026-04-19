"""Retrieval layer. Stateless toolbelt: agents call in; it doesn't call agents."""

from legal_rag.retrieval.hybrid import HybridRetriever
from legal_rag.retrieval.protocols import Reranker, SparseIndex, VectorStore
from legal_rag.retrieval.reranker import BgeReranker, CohereReranker, NoopReranker
from legal_rag.retrieval.router import route

__all__ = [
    "BgeReranker",
    "CohereReranker",
    "HybridRetriever",
    "NoopReranker",
    "Reranker",
    "SparseIndex",
    "VectorStore",
    "route",
]
