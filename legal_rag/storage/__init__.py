"""Persistence layer: Qdrant (vectors), Postgres (authoritative), NetworkX (citations)."""

from legal_rag.storage.citation_graph import InMemoryCitationGraph
from legal_rag.storage.postgres_store import PostgresDocumentStore
from legal_rag.storage.qdrant_store import QdrantChunkStore

__all__ = ["InMemoryCitationGraph", "PostgresDocumentStore", "QdrantChunkStore"]
