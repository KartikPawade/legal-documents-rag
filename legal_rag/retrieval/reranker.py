"""Cross-encoder rerankers.

Reranking is the single highest-ROI retrieval lever per SPEC §2. Cohere in
prod, BGE (bge-reranker-v2-m3) for air-gapped / offline. Noop exists for
tests.

Post-rerank priors: every reranker calls :func:`apply_structural_boosts`
before returning. The boosts are small (0.05–0.10 on a 0–1 rerank score)
and encode two prior beliefs about legal corpora:

  * ``is_syllabus=True`` chunks are concise Court-authored holdings — prefer
    them over brief/amicus paraphrases of the same material.
  * ``is_proposition=True`` chunks are load-bearing sentences explicitly
    marked by HELD / "We conclude" / "Question presented". They are the
    literal answer for most factual questions.
"""

from __future__ import annotations

import asyncio
import logging

from legal_rag.config import get_settings
from legal_rag.domain import RetrievedChunk

log = logging.getLogger(__name__)


_SYLLABUS_BOOST = 0.08
_PROPOSITION_BOOST = 0.10


def apply_structural_boosts(results: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Add small priors for is_syllabus / is_proposition; resort by score."""
    if not results:
        return results
    out: list[RetrievedChunk] = []
    for rc in results:
        boost = 0.0
        if rc.chunk.is_syllabus:
            boost += _SYLLABUS_BOOST
        if rc.chunk.is_proposition:
            boost += _PROPOSITION_BOOST
        if boost == 0.0:
            out.append(rc)
            continue
        out.append(rc.model_copy(update={"score": rc.score + boost}))
    out.sort(key=lambda r: r.score, reverse=True)
    return out


class NoopReranker:
    async def rerank(
        self, *, query: str, candidates: list[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]:
        return apply_structural_boosts(candidates[:top_n])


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
        return apply_structural_boosts(out)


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
        return apply_structural_boosts(out)


def default_reranker():
    """Factory — picks Cohere if configured, BGE otherwise."""
    s = get_settings()
    if s.reranker.provider == "cohere" and s.cohere_api_key:
        return CohereReranker()
    if s.reranker.provider == "bge":
        return BgeReranker()
    return NoopReranker()
