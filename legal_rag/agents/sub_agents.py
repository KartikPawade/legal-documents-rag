"""Sub-agents consumed by :mod:`legal_rag.agents.executor` and the legacy
router-driven :func:`dispatch` fallback.

There are three specialists now:

* ``retrieval_sub_agent`` — single filtered hybrid retrieval. Used for every
  simple sub-query.
* ``multi_hop_sub_agent`` — citation-graph walk (lever 1). Used when the
  planner tags a sub-query with ``strategy="multi_hop"`` or when the legacy
  router sees ``QueryKind.MULTI_HOP``.
* ``aggregative_sub_agent`` — graph expansion + corpus-wide hybrid, MMR.
  Used by planner tagged ``strategy="aggregative"`` or router aggregative path.

Comparative-style questions are handled at the planner tier now: the
decomposer emits one sub-query per party and they run in parallel, which
gives better recall than a single hand-written comparative fan-out.
"""

from __future__ import annotations

import asyncio
import logging

from legal_rag.domain import (
    ClassifiedQuery,
    QueryKind,
    RetrievedChunk,
)
from legal_rag.domain.models import RetrievalPlan, merge_retrieved
from legal_rag.retrieval import HybridRetriever
from legal_rag.retrieval.anchors import DocAnchor, extract_doc_anchors
from legal_rag.retrieval.mmr import mmr_rerank
from legal_rag.retrieval.router import route
from legal_rag.storage.citation_graph import InMemoryCitationGraph

log = logging.getLogger(__name__)

# MMR lambda — relevance-dominant with diversity pressure.
_MMR_LAMBDA = 0.6


# --- retrieval sub-agent -----------------------------------------------------


async def retrieval_sub_agent(
    *, query: ClassifiedQuery, plan: RetrievalPlan, retriever: HybridRetriever
) -> list[RetrievedChunk]:
    """Single hybrid retrieval. Fast path for factual/definitional/temporal."""
    return await retriever.retrieve(query.text, plan)


# --- graph-expansion helpers -------------------------------------------------


async def _graph_expanded_doc_ids(
    *,
    query: ClassifiedQuery,
    graph: InMemoryCitationGraph,
    anchors: list[DocAnchor],
    depth: int,
    fallback_all_for_aggregative: bool = False,
) -> list[str]:
    """Return doc_ids reachable from question anchors in the citation graph.

    Aggregative questions that don't name cases ("which cases are cited by
    multiple docs?") have no extractable anchors. In that case fall back to
    seeding from every corpus doc — the graph walk then surfaces the
    most-connected cases naturally.
    """
    seeds = extract_doc_anchors(query.text, anchors)
    if not seeds and fallback_all_for_aggregative:
        seeds = [a.doc_id for a in anchors]
    if not seeds:
        return []
    neighbors = graph.expand(seeds, depth=depth)
    in_corpus = [d for d in neighbors if not d.startswith("external:")]
    return [*seeds, *[d for d in in_corpus if d not in seeds]]


# --- multi-hop sub-agent -----------------------------------------------------


async def multi_hop_sub_agent(
    *,
    query: ClassifiedQuery,
    plan: RetrievalPlan,
    retriever: HybridRetriever,
    graph: InMemoryCitationGraph,
    anchors: list[DocAnchor],
    max_hops: int = 2,
) -> list[RetrievedChunk]:
    """Graph-first + hybrid complement.

    1. Extract seeds (case names / numbers) from the sub-query.
    2. Walk the citation graph ``depth=max_hops`` from seeds.
    3. Dense search restricted to those doc_ids (graph path).
    4. Corpus-wide hybrid search in parallel.
    5. Merge both pools, rerank jointly, MMR-diversify.
    """
    expanded_doc_ids = await _graph_expanded_doc_ids(
        query=query, graph=graph, anchors=anchors, depth=max_hops
    )

    graph_task: asyncio.Task[list[RetrievedChunk]]
    if expanded_doc_ids:
        graph_task = asyncio.create_task(
            retriever.retrieve_by_doc_ids(
                query.text, expanded_doc_ids, top_k=max(plan.top_k, 8)
            )
        )
    else:
        graph_task = asyncio.create_task(asyncio.sleep(0, result=[]))

    hybrid_task = asyncio.create_task(retriever.retrieve(query.text, plan))

    graph_chunks, hybrid_chunks = await asyncio.gather(graph_task, hybrid_task)
    combined = merge_retrieved(graph_chunks, hybrid_chunks)
    top_k = max(plan.top_k, 8)
    reranked = await retriever.rerank(query.text, combined, top_n=top_k * 2)
    return mmr_rerank(reranked, k=top_k, lambda_=_MMR_LAMBDA)


# --- aggregative sub-agent ---------------------------------------------------


async def aggregative_sub_agent(
    *,
    query: ClassifiedQuery,
    plan: RetrievalPlan,
    retriever: HybridRetriever,
    graph: InMemoryCitationGraph,
    anchors: list[DocAnchor],
) -> list[RetrievedChunk]:
    """Aggregative = "across the corpus, what …".

    Dense retrieval alone is weak: the answer often needs chunks from every
    relevant doc. Combine graph expansion (bring in every citation-connected
    doc) with a wide hybrid search, then rerank + MMR.
    """
    expanded_doc_ids = await _graph_expanded_doc_ids(
        query=query, graph=graph, anchors=anchors, depth=2,
        fallback_all_for_aggregative=True,
    )

    tasks: list[asyncio.Task[list[RetrievedChunk]]] = [
        asyncio.create_task(retriever.retrieve(query.text, plan))
    ]
    if expanded_doc_ids:
        tasks.append(
            asyncio.create_task(
                retriever.retrieve_by_doc_ids(
                    query.text, expanded_doc_ids, top_k=max(plan.top_k, 12)
                )
            )
        )

    pools = await asyncio.gather(*tasks)
    combined: list[RetrievedChunk] = []
    for pool in pools:
        combined = merge_retrieved(combined, pool)
    top_k = max(plan.top_k, 12)
    reranked = await retriever.rerank(query.text, combined, top_n=top_k * 2)
    return mmr_rerank(reranked, k=top_k, lambda_=_MMR_LAMBDA)


# --- legacy router dispatcher (fallback) ------------------------------------


async def dispatch(
    *,
    query: ClassifiedQuery,
    retriever: HybridRetriever,
    graph: InMemoryCitationGraph,
    anchors: list[DocAnchor] | None = None,
) -> list[RetrievedChunk]:
    """Deterministic router fallback — used when the decomposer returns no evidence.

    Comparative queries degrade to simple retrieval here; the planner-tier
    decomposer is the proper path for multi-party decomposition.
    """
    plans = route(query, anchors=anchors or [])
    if not plans:
        return []
    anchors = anchors or []

    if query.kind == QueryKind.MULTI_HOP:
        return await multi_hop_sub_agent(
            query=query, plan=plans[0], retriever=retriever,
            graph=graph, anchors=anchors,
        )
    if query.kind == QueryKind.AGGREGATIVE:
        return await aggregative_sub_agent(
            query=query, plan=plans[0], retriever=retriever,
            graph=graph, anchors=anchors,
        )
    return await retrieval_sub_agent(
        query=query, plan=plans[0], retriever=retriever
    )
