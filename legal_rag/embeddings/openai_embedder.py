"""OpenAI embedding client.

``text-embedding-3-large`` (3072 dim) or ``text-embedding-3-small`` (1536
dim). A generic fallback when a Voyage key is unavailable. Note: Voyage
``voyage-law-2`` is legal-tuned and measurably better on legal passages
(SPEC §2) — prefer it for prod.

Same interface as ``VoyageEmbedder`` so the factory can return either.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from legal_rag.config import get_settings

log = logging.getLogger(__name__)


class OpenAIEmbedder:
    def __init__(self) -> None:
        s = get_settings()
        self._model = s.embedding.model
        self._batch_size = s.embedding.batch_size
        self._dim = s.embedding.dimensions
        if s.openai_api_key is None:
            log.warning("openai_api_key_missing — embedder will return zero vectors")
            self._client = None
        else:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=s.openai_api_key.get_secret_value())

    async def embed_texts(
        self,
        texts: list[str],
        *,
        input_type: Literal["document", "query"] = "document",
    ) -> list[list[float]]:
        # OpenAI does not distinguish input_type; we accept & ignore it so the
        # embedder interface matches Voyage.
        del input_type
        if not texts:
            return []
        if self._client is None:
            return [[0.0] * self._dim for _ in texts]

        out: list[list[float]] = []
        for batch in _batches(texts, self._batch_size):
            vectors = await self._embed_batch(batch)
            for v in vectors:
                if len(v) != self._dim:
                    raise RuntimeError(
                        f"openai_dim_mismatch: got {len(v)}, configured {self._dim}"
                    )
            out.extend(vectors)
        return out

    async def embed_query(self, query: str) -> list[float]:
        v = await self.embed_texts([query], input_type="query")
        return v[0]

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception_type(Exception),
            reraise=True,
        ):
            with attempt:
                resp = await self._client.embeddings.create(
                    model=self._model,
                    input=batch,
                    dimensions=self._dim,
                )
                return [list(d.embedding) for d in resp.data]
        raise RuntimeError("unreachable")  # pragma: no cover


def _batches(xs: list[str], n: int) -> list[list[str]]:
    return [xs[i : i + n] for i in range(0, len(xs), n)]


# Silence unused-import warning — async helper available for future use.
_ = asyncio
