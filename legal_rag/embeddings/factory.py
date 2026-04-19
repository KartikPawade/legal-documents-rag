"""Embedder factory — picks Voyage or OpenAI from ``EmbeddingSettings.provider``.

Both embedders implement the same minimal interface:

- ``async embed_texts(texts, *, input_type="document") -> list[list[float]]``
- ``async embed_query(query) -> list[float]``

Callers hold the returned object as an ``Embedder`` (structural type) and
never import either concrete class directly.
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

from legal_rag.config import get_settings

log = logging.getLogger(__name__)


@runtime_checkable
class Embedder(Protocol):
    async def embed_texts(
        self, texts: list[str], *, input_type: str = "document"
    ) -> list[list[float]]: ...

    async def embed_query(self, query: str) -> list[float]: ...


def get_embedder() -> Embedder:
    s = get_settings()
    provider = s.embedding.provider.lower()

    if provider == "voyage":
        from legal_rag.embeddings.voyage import VoyageEmbedder

        return VoyageEmbedder()

    if provider == "openai":
        from legal_rag.embeddings.openai_embedder import OpenAIEmbedder

        return OpenAIEmbedder()

    raise ValueError(f"Unknown embedding provider: {provider!r}")
