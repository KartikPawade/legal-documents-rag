"""Cross-encoder rerankers.

Reranking is the single highest-ROI retrieval lever per SPEC §2. Cohere in
prod, BGE (bge-reranker-v2-m3) for air-gapped / offline. Noop exists for
tests.
"""

from __future__ import annotations

import asyncio
import logging

from legal_rag.config import get_settings
from legal_rag.domain import RetrievedChunk

log = logging.getLogger(__name__)


class NoopReranker:
    async def rerank(
        self, *, query: str, candidates: list[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]:
        return candidates[:top_n]


class CohereReranker:
    def __init__(self) -> None:
        s = get_settings()
        self._model = s.reranker.model
        if s.cohere_api_key is None:
            log.warning("cohere_api_key_missing — falling back to no-op order")
            self._client = None
        else:
            import cohere

            self._client = cohere.AsyncClient(api_key=s.cohere_api_key.get_secret_value())

    async def rerank(
        self, *, query: str, candidates: list[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        if self._client is None:
            return candidates[:top_n]
        docs = [c.chunk.text for c in candidates]
        resp = await self._client.rerank(
            model=self._model, query=query, documents=docs, top_n=top_n
        )
        out: list[RetrievedChunk] = []
        for r in resp.results:
            rc = candidates[r.index]
            out.append(
                RetrievedChunk(
                    chunk=rc.chunk,
                    score=float(r.relevance_score),
                    dense_score=rc.dense_score,
                    sparse_score=rc.sparse_score,
                    rerank_score=float(r.relevance_score),
                )
            )
        return out


class BgeReranker:
    """Local BGE cross-encoder; used when air-gapped or when COHERE_API_KEY is unset."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3") -> None:
        self._model_name = model_name
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from FlagEmbedding import FlagReranker

        self._model = FlagReranker(self._model_name, use_fp16=True)

    async def rerank(
        self, *, query: str, candidates: list[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        self._ensure_loaded()
        pairs = [[query, c.chunk.text] for c in candidates]
        scores = await asyncio.to_thread(self._model.compute_score, pairs, normalize=True)
        scored = sorted(
            zip(candidates, scores, strict=True),
            key=lambda kv: float(kv[1]),
            reverse=True,
        )[:top_n]
        out: list[RetrievedChunk] = []
        for rc, s in scored:
            out.append(
                RetrievedChunk(
                    chunk=rc.chunk,
                    score=float(s),
                    dense_score=rc.dense_score,
                    sparse_score=rc.sparse_score,
                    rerank_score=float(s),
                )
            )
        return out


def default_reranker():
    """Factory — picks Cohere if configured, BGE otherwise."""
    s = get_settings()
    if s.reranker.provider == "cohere" and s.cohere_api_key:
        return CohereReranker()
    if s.reranker.provider == "bge":
        return BgeReranker()
    return NoopReranker()
