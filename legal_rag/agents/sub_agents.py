"""Sub-agents as graph nodes.

Four specialists dispatched by the planner-or-router: retrieval,
comparative, multi_hop, aggregative. This file holds the pragmatic
function-form versions; the DeepAgent planner can override by invoking the
same primitives via tools.

Key structural properties (per SPEC §6.3 plus the retrieval-levers plan):

* **Comparative** runs TWO filtered retrievals in parallel, INTERLEAVES the
  per-side candidate pools, then reranks the combined pool ONCE. Reranking
  each side separately biases toward whichever doc has stronger lexical
  overlap with the question.

* **Multi-hop** and **aggregative** take a graph-first approach: extract
  corpus anchors from the question, expand the citation graph up to depth
  2, and retrieve within the expanded doc set — in parallel with a
  corpus-wide hybrid search for terms the graph doesn't know about.

* **Retrieval** is the simple path: one hybrid search, filters applied,
  reranker runs in-line. Fast and good for factual/definitional/temporal.
"""

from __future__ import annotations

import asyncio
import logging

from legal_rag.domain import (
    ClassifiedQuery,
    QueryKind,
    RetrievedChunk,
)
from legal_rag.domain.models import RetrievalFilters, RetrievalPlan, merge_retrieved
from legal_rag.retrieval import HybridRetriever
from legal_rag.retrieval.anchors import DocAnchor, extract_doc_anchors
from legal_rag.retrieval.mmr import mmr_rerank
from legal_rag.retrieval.router import route
from legal_rag.storage.citation_graph import InMemoryCitationGraph

log = logging.getLogger(__name__)

# Lever 4 — MMR lambda (relevance-dominant, with diversity pressure).
_MMR_LAMBDA = 0.6


# --- retrieval sub-agent (factual / definitional / temporal) ----------------


async def retrieval_sub_agent(
    *, query: ClassifiedQuery, plan: RetrievalPlan, retriever: HybridRetriever
) -> list[RetrievedChunk]:
    return await retriever.retrieve(query.text, plan)


# --- comparative sub-agent (lever 3: rerank AFTER interleave) ---------------


async def comparative_sub_agent(
    *, query: ClassifiedQuery, plans: list[RetrievalPlan], retriever: HybridRetriever
) -> list[RetrievedChunk]:
    """Two-sided comparative retrieval.

    For each party_role the planner supplied, run one **filtered candidate
    fetch** (dense+sparse+RRF, no rerank). Interleave so the top positions
    alternate sides. Then rerank the combined pool once — this lets the
    cross-encoder assess both sides' strongest candidates against each
    other rather than locking in per-side top-K before comparison.
    """
    per_side_cap = max(p.top_k for p in plans) if plans else 6
    side_pools = await asyncio.gather(
        *(
            retriever.retrieve_candidates(
                query.text, p.filters, top_n=per_side_cap * 2
            )
            for p in plans
        )
    )

    # Interleave round-robin so the reranker sees balanced context.
    interleaved: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    max_len = max((len(s) for s in side_pools), default=0)
    for i in range(max_len):
        for side in side_pools:
            if i < len(side):
                rc = side[i]
                if rc.chunk.chunk_id not in seen_ids:
                    seen_ids.add(rc.chunk.chunk_id)
                    interleaved.append(rc)

    # Rerank the unified pool.
    final_top_k = max(plans[0].top_k if plans else 6, 8)
    reranked = await retriever.rerank(
        query.text, interleaved, top_n=final_top_k * 2
    )
    # Lever 4: diversify so we don't pack the top-k with one side's chunks.
    return mmr_rerank(reranked, k=final_top_k, lambda_=_MMR_LAMBDA)


# --- graph-expansion helpers (lever 1) --------------------------------------


async def _graph_expanded_doc_ids(
    *,
    query: ClassifiedQuery,
    graph: InMemoryCitationGraph,
    anchors: list[DocAnchor],
    depth: int,
    fallback_all_for_aggregative: bool = False,
) -> list[str]:
    """Return doc_ids reachable from question anchors in the citation graph.

    For aggregative questions that don't name specific cases ("which cases
    are cited by multiple docs in the corpus?"), there are no extractable
    anchors. In that case fall back to seeding from *every* corpus doc —
    the graph walk then surfaces the most-connected cases naturally.
    """
    seeds = extract_doc_anchors(query.text, anchors)
    if not seeds and fallback_all_for_aggregative:
        seeds = [a.doc_id for a in anchors]
    if not seeds:
        return []
    neighbors = graph.expand(seeds, depth=depth)
    # Keep only intra-corpus docs — external nodes (``external:<slug>``) have
    # no chunks to retrieve from.
    in_corpus = [d for d in neighbors if not d.startswith("external:")]
    return [*seeds, *[d for d in in_corpus if d not in seeds]]


# --- multi-hop sub-agent (lever 1) ------------------------------------------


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

    Pipeline:

    1. Extract seeds from the question (case names / numbers in anchors).
    2. Walk the citation graph ``depth=max_hops`` from seeds, getting a set
       of relevant corpus doc_ids.
    3. Run a dense search restricted to those doc_ids (graph path).
    4. In parallel, run a corpus-wide hybrid search (dense+sparse+RRF+rerank).
    5. Merge the two pools with ``merge_retrieved`` (preserves higher scores,
       dedupes by chunk_id) and rerank the combined set.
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
    # Rerank over the combined graph+hybrid pool so the cross-encoder can
    # choose between structurally-retrieved and semantically-retrieved
    # candidates head-to-head.
    reranked = await retriever.rerank(query.text, combined, top_n=top_k * 2)
    return mmr_rerank(reranked, k=top_k, lambda_=_MMR_LAMBDA)


# --- aggregative sub-agent (lever 1 + wide top_k) ---------------------------


async def aggregative_sub_agent(
    *,
    query: ClassifiedQuery,
    plan: RetrievalPlan,
    retriever: HybridRetriever,
    graph: InMemoryCitationGraph,
    anchors: list[DocAnchor],
) -> list[RetrievedChunk]:
    """Aggregative = "across the corpus, what ...".

    Dense retrieval alone is weak here because the answer often needs chunks
    from *every* relevant doc. We combine a graph expansion (bring in every
    citation-connected doc) with a wide hybrid search, then rerank.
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
    # Aggregative answers literally need chunks from different docs — MMR
    # keeps the top_k from collapsing onto the most information-dense doc.
    return mmr_rerank(reranked, k=top_k, lambda_=_MMR_LAMBDA)


# --- dispatcher -------------------------------------------------------------


async def dispatch(
    *,
    query: ClassifiedQuery,
    retriever: HybridRetriever,
    graph: InMemoryCitationGraph,
    anchors: list[DocAnchor] | None = None,
) -> list[RetrievedChunk]:
    """Pick a sub-agent based on the classified query kind."""
    plans = route(query)
    if not plans:
        return []

    anchors = anchors or []

    if query.kind == QueryKind.COMPARATIVE and len(plans) > 1:
        return await comparative_sub_agent(
            query=query, plans=plans, retriever=retriever
        )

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
