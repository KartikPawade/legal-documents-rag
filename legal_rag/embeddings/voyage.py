"""Voyage ``voyage-law-2`` embedding client.

Batched, retried, async. Returns list[list[float]] for consistency with the
Qdrant client contract. Dimensionality is pinned in config and validated at
startup — mixing vectors of different dims in one collection is a data
integrity disaster.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from legal_rag.config import get_settings


def _is_transient(exc: BaseException) -> bool:
    """Retry only on genuinely transient failures, not 4xx auth/bad-request errors."""
    if isinstance(exc, TimeoutError):
        return True
    try:
        import httpx
        if isinstance(exc, httpx.TimeoutException):
            return True
        if isinstance(exc, httpx.HTTPStatusError):
            return exc.response.status_code in (429, 500, 502, 503, 504)
    except ImportError:
        pass
    msg = str(exc).lower()
    return "rate" in msg or "timeout" in msg or "503" in msg

log = logging.getLogger(__name__)


class VoyageEmbedder:
    """Thin async wrapper over voyageai.Client; batched with retries."""

    def __init__(self) -> None:
        s = get_settings()
        if s.voyage_api_key is None:
            log.warning("voyage_api_key_missing — embedder will return zero vectors")
            self._client = None
        else:
            import voyageai

            self._client = voyageai.Client(api_key=s.voyage_api_key.get_secret_value())
        self._model = s.embedding.model
        self._batch_size = s.embedding.batch_size
        self._dim = s.embedding.dimensions

    async def embed_texts(
        self,
        texts: list[str],
        *,
        input_type: Literal["document", "query"] = "document",
    ) -> list[list[float]]:
        if not texts:
            return []
        if self._client is None:
            # Deterministic zero vectors keep the rest of the pipeline testable.
            return [[0.0] * self._dim for _ in texts]

        out: list[list[float]] = []
        for batch in _batches(texts, self._batch_size):
            vectors = await self._embed_batch(batch, input_type=input_type)
            for v in vectors:
                if len(v) != self._dim:
                    raise RuntimeError(
                        f"voyage_dim_mismatch: got {len(v)}, configured {self._dim}"
                    )
            out.extend(vectors)
        return out

    async def embed_query(self, query: str) -> list[float]:
        v = await self.embed_texts([query], input_type="query")
        return v[0]

    async def _embed_batch(
        self, batch: list[str], *, input_type: str
    ) -> list[list[float]]:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception(_is_transient),
            reraise=True,
        ):
            with attempt:
                # voyageai SDK is sync — run in a thread so we don't block the loop.
                return await asyncio.to_thread(
                    self._embed_sync, batch, input_type
                )
        raise RuntimeError("unreachable")  # pragma: no cover

    def _embed_sync(self, batch: list[str], input_type: str) -> list[list[float]]:
        resp = self._client.embed(batch, model=self._model, input_type=input_type)
        return [list(v) for v in resp.embeddings]


def _batches(xs: list[str], n: int) -> list[list[str]]:
    return [xs[i : i + n] for i in range(0, len(xs), n)]
