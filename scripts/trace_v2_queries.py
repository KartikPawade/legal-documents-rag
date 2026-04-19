"""Trace 3 gold_v2 queries through the full agent graph and print diagnostics.

For each query we show:
  - Classifier output (query kind, parties, case_names)
  - Evidence after dispatch (doc + section + chunk_level)
  - Final synthesized claims with citations
  - Verifier outcome
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from legal_rag.embeddings import get_embedder
from legal_rag.evaluation.dataset import load_set
from legal_rag.orchestration import build_graph
from legal_rag.retrieval import HybridRetriever
from legal_rag.retrieval.anchors import DocAnchor
from legal_rag.retrieval.parent_expander import ParentExpander
from legal_rag.retrieval.reranker import default_reranker
from legal_rag.storage import InMemoryCitationGraph, PostgresDocumentStore, QdrantChunkStore


IDS = ["V2-FACT-001", "V2-HOP-001", "V2-COMP-001"]


async def main() -> None:
    qdrant = await QdrantChunkStore.connect()
    postgres = await PostgresDocumentStore.connect()
    graph = InMemoryCitationGraph()
    await graph.hydrate_from_postgres(postgres)

    embedder = get_embedder()
    retriever = HybridRetriever(
        vector_store=qdrant,
        embedder=embedder,
        reranker=default_reranker(),
        parent_expander=ParentExpander(postgres=postgres),
    )

    raw_anchors = await postgres.list_doc_anchors()
    anchors = [DocAnchor(**a) for a in raw_anchors]

    deps = {
        "qdrant": qdrant, "postgres": postgres, "graph": graph,
        "embedder": embedder, "retriever": retriever, "anchors": anchors,
    }
    runtime = build_graph()

    all_qs = {q.id: q for q in load_set(Path("evals/gold_v2.yaml"))}

    for qid in IDS:
        q = all_qs[qid]
        print("\n" + "=" * 90)
        print(f"[{qid}] kind={q.kind}")
        print(f"Q: {q.query}")
        print("=" * 90)

        config = {"configurable": {"deps": deps, "thread_id": q.id}}
        final = await runtime.ainvoke(
            {"question": q.query, "trace_id": q.id}, config=config
        )

        classified = final.get("classified")
        if classified:
            print(f"\n[classifier]")
            print(f"  kind          = {classified.kind.value}")
            print(f"  case_names    = {list(classified.case_names)}")
            print(f"  parties       = {[p.value for p in classified.parties_of_interest]}")

        qp = final.get("query_plan")
        if qp and qp.sub_queries:
            print(f"\n[planner] decomposed into {len(qp.sub_queries)} sub-quer(y|ies):")
            for i, sq in enumerate(qp.sub_queries, 1):
                party = sq.party_role.value if sq.party_role else None
                dt = sq.doc_type.value if sq.doc_type else None
                print(f"  {i}. strat={sq.strategy} top_k={sq.top_k}")
                print(f"     case={sq.case_name!r}")
                print(f"     party={party}  doc_type={dt}")
                print(f"     text={sq.text[:130]}")

        ev = final.get("evidence", []) or []
        print(f"\n[evidence] {len(ev)} chunks after dispatch/rerank/expand:")
        for i, rc in enumerate(ev[:8], 1):
            ch = rc.chunk
            tag = "PARENT" if (ch.chunk_level == 0 and ch.parent_chunk_id is None) else f"L{ch.chunk_level}"
            if ch.is_proposition: tag += "+PROP"
            if ch.is_syllabus: tag += "+SYL"
            case = (ch.metadata.case_name or "?")[:28]
            section = "/".join(ch.section_path)[:28]
            print(f"  {i}. score={rc.score:.3f} {tag:14s} {case:28s} §{section:28s}")
            print(f"     {ch.text[:140]!r}")

        synth = final.get("synth")
        print(f"\n[synthesizer]")
        if synth is None:
            print("  (no synth)")
        else:
            print(f"  refused={synth.refusal}  reason={synth.refusal_reason}")
            print(f"  summary={synth.summary[:220]}")
            print(f"  claims ({len(synth.claims)}):")
            for j, cl in enumerate(synth.claims, 1):
                print(f"    {j}. {cl.text[:140]}")
                print(f"       cites={list(cl.supporting_chunk_ids)}")

        ver = final.get("verification")
        if ver is not None:
            print(f"\n[verifier] outcome={ver.outcome.value}  answerable={ver.answerable}")
            for cv in ver.claims:
                mark = "OK" if cv.grounded else "X"
                print(f"  {mark} claim#{cv.claim_index} {cv.reason or ''}")

        print(f"\n[final]")
        print(f"  refusal        = {final.get('refusal')}")
        print(f"  refusal_reason = {final.get('refusal_reason')}")


if __name__ == "__main__":
    asyncio.run(main())
