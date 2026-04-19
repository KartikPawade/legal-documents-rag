"""Hybrid retrieval — parallel dense + sparse, RRF fusion, rerank.

RRF (Reciprocal Rank Fusion) is chosen because it is parameter-free,
score-scale agnostic, and well-studied. Swap for a learned combiner only if
you have labelled rank data. The fusion constant ``k`` (default 60) and each
top-K are pulled from config, not hard-coded.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from legal_rag.config import get_settings
from legal_rag.domain import RetrievedChunk
from legal_rag.domain.models import RetrievalFilters, RetrievalPlan
from legal_rag.embeddings import VoyageEmbedder
from legal_rag.retrieval.filters import to_qdrant_filter
from legal_rag.retrieval.protocols import Reranker, VectorStore

log = logging.getLogger(__name__)


@dataclass
class HybridRetriever:
    vector_store: VectorStore
    embedder: VoyageEmbedder
    reranker: Reranker
    # Optional small-to-big expander. When set, any chunks returned to callers
    # that are children (chunk_level=1) are replaced with their parent chunk
    # (fetched from Postgres). Retrieval stays precise; synthesis sees context.
    parent_expander: "object | None" = None

    async def _expand(self, hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not hits or self.parent_expander is None:
            return hits
        return await self.parent_expander.expand(hits)

    async def retrieve(
        self,
        query: str,
        plan: RetrievalPlan,
    ) -> list[RetrievedChunk]:
        s = get_settings().retrieval
        qfilter = to_qdrant_filter(plan.filters)

        strategy = plan.strategy.value
        if strategy == "dense_only":
            return await self._dense_only(query, s.dense_top_k, qfilter, plan.top_k)
        if strategy == "sparse_only":
            return await self._sparse_only(query, s.sparse_top_k, qfilter, plan.top_k)
        if strategy == "sanity_probe":
            return await self._sanity_probe(query, s.dense_top_k, qfilter)

        # Default: hybrid
        return await self._hybrid(query, s, qfilter, plan.top_k)

    async def retrieve_hybrid(
        self, query: str, filters: RetrievalFilters, top_k: int
    ) -> list[RetrievedChunk]:
        """Convenience for agent tools: always hybrid, respect filters."""
        s = get_settings().retrieval
        qfilter = to_qdrant_filter(filters)
        hits = await self._hybrid(query, s, qfilter, top_k)
        return await self._expand(hits)

    async def retrieve_candidates(
        self, query: str, filters: RetrievalFilters, top_n: int | None = None
    ) -> list[RetrievedChunk]:
        """Return fused candidates WITHOUT the rerank step.

        Lever 3 — used by the comparative sub-agent so we can rerank the
        combined two-sided pool together rather than reranking each side
        independently (which can promote a mediocre chunk from the stronger
        side over a strong chunk from the weaker side).
        """
        s = get_settings().retrieval
        qfilter = to_qdrant_filter(filters)

        qvec_task = asyncio.create_task(self.embedder.embed_query(query))
        sparse_task = asyncio.create_task(
            self.vector_store.search_sparse(
                query_text=query, top_k=s.sparse_top_k, qdrant_filter=qfilter
            )
        )
        qvec = await qvec_task
        dense_task = asyncio.create_task(
            self.vector_store.search_dense(
                query_vector=qvec, top_k=s.dense_top_k, qdrant_filter=qfilter
            )
        )
        dense, sparse = await asyncio.gather(dense_task, sparse_task)
        fused = rrf_fuse(dense, sparse, k=s.rrf_k)
        limit = top_n or s.fused_top_k
        return fused[:limit]

    async def retrieve_by_doc_ids(
        self, query: str, doc_ids: list[str], top_k: int
    ) -> list[RetrievedChunk]:
        """Dense retrieval restricted to specific ``doc_id`` values.

        Lever 1 — citation-graph expansion returns a set of docs, and we
        then look for question-relevant chunks *within* those docs. Dense
        rather than hybrid because sparse adds little on top when the doc
        set is already narrowed.
        """
        if not doc_ids:
            return []
        qvec = await self.embedder.embed_query(query)
        hits = await self.vector_store.search_by_doc_ids(
            query_vector=qvec, doc_ids=doc_ids, top_k=top_k
        )
        return await self._expand(hits)

    async def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]:
        """Public rerank — exposed so sub-agents can rerank a combined pool
        they assembled from multiple retrieval calls."""
        if not candidates:
            return []
        reranked = await self.reranker.rerank(
            query=query, candidates=candidates, top_n=top_n
        )
        return await self._expand(reranked)

    # --- strategy impls ----------------------------------------------

    async def _hybrid(self, query: str, s, qfilter, top_k: int) -> list[RetrievedChunk]:
        qvec_task = asyncio.create_task(self.embedder.embed_query(query))

        # Sparse can start without waiting for the dense vector.
        sparse_task = asyncio.create_task(
            self.vector_store.search_sparse(
                query_text=query, top_k=s.sparse_top_k, qdrant_filter=qfilter
            )
        )
        qvec = await qvec_task
        dense_task = asyncio.create_task(
            self.vector_store.search_dense(
                query_vector=qvec, top_k=s.dense_top_k, qdrant_filter=qfilter
            )
        )
        dense, sparse = await asyncio.gather(dense_task, sparse_task)

        fused = rrf_fuse(dense, sparse, k=s.rrf_k)[: s.fused_top_k]
        if not fused:
            return []
        reranked = await self.reranker.rerank(
            query=query, candidates=fused, top_n=min(top_k, s.final_top_k)
        )
        return await self._expand(reranked)

    async def _dense_only(self, query: str, k: int, qfilter, top_k: int) -> list[RetrievedChunk]:
        qvec = await self.embedder.embed_query(query)
        hits = await self.vector_store.search_dense(
            query_vector=qvec, top_k=k, qdrant_filter=qfilter
        )
        reranked = await self.reranker.rerank(query=query, candidates=hits, top_n=top_k)
        return await self._expand(reranked)

    async def _sparse_only(self, query: str, k: int, qfilter, top_k: int) -> list[RetrievedChunk]:
        hits = await self.vector_store.search_sparse(
            query_text=query, top_k=k, qdrant_filter=qfilter
        )
        reranked = await self.reranker.rerank(query=query, candidates=hits, top_n=top_k)
        return await self._expand(reranked)

    async def _sanity_probe(self, query: str, k: int, qfilter) -> list[RetrievedChunk]:
        """Used by the unanswerable path — only returns if there's anything plausible."""
        qvec = await self.embedder.embed_query(query)
        hits = await self.vector_store.search_dense(
            query_vector=qvec, top_k=min(k, 5), qdrant_filter=qfilter
        )
        return await self._expand(hits)


# --- RRF ----------------------------------------------------------------


def rrf_fuse(
    *lists: list[RetrievedChunk], k: int = 60
) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion. Preserves the richest RetrievedChunk per id."""
    score: dict[str, float] = {}
    best: dict[str, RetrievedChunk] = {}
    for lst in lists:
        for rank, rc in enumerate(lst):
            cid = rc.chunk.chunk_id
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank + 1)
            # Prefer the record that has more score fields populated.
            cur = best.get(cid)
            if cur is None or _score_fields(rc) > _score_fields(cur):
                best[cid] = rc

    merged: list[RetrievedChunk] = []
    for cid, fused_score in score.items():
        rc = best[cid]
        merged.append(
            RetrievedChunk(
                chunk=rc.chunk,
                score=fused_score,
                dense_score=rc.dense_score,
                sparse_score=rc.sparse_score,
                rerank_score=rc.rerank_score,
            )
        )
    merged.sort(key=lambda r: r.score, reverse=True)
    return merged


def _score_fields(rc: RetrievedChunk) -> int:
    return sum(x is not None for x in (rc.dense_score, rc.sparse_score, rc.rerank_score))
