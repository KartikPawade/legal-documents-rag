"""Embedding clients. Use ``get_embedder()`` to pick the provider from config."""

from legal_rag.embeddings.factory import Embedder, get_embedder
from legal_rag.embeddings.openai_embedder import OpenAIEmbedder
from legal_rag.embeddings.voyage import VoyageEmbedder

__all__ = ["Embedder", "OpenAIEmbedder", "VoyageEmbedder", "get_embedder"]
