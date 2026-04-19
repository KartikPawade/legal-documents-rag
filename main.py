"""Sample entrypoint — ask one question through the full agent graph.

Usage:
    python main.py "What did the Supreme Court hold in Macquarie?"

Prerequisites:
    - Qdrant + Postgres running (docker compose up -d qdrant postgres)
    - Corpus ingested (python -m scripts.ingest_seed)
    - .env configured with an LLM provider key

This file intentionally stays flat — it demonstrates the end-to-end wiring:
    connect stores → build retriever (with parent expansion) → compile graph
    → invoke → print structured answer.
"""

from __future__ import annotations

import asyncio
import sys
import textwrap

from legal_rag.embeddings import get_embedder
from legal_rag.orchestration import build_graph
from legal_rag.retrieval import HybridRetriever
from legal_rag.retrieval.anchors import DocAnchor
from legal_rag.retrieval.parent_expander import ParentExpander
from legal_rag.retrieval.reranker import default_reranker
from legal_rag.storage import (
    InMemoryCitationGraph,
    PostgresDocumentStore,
    QdrantChunkStore,
)


async def ask(question: str) -> None:
    # ---- connect infrastructure ------------------------------------------
    qdrant = await QdrantChunkStore.connect()
    postgres = await PostgresDocumentStore.connect()
    graph = InMemoryCitationGraph()
    await graph.hydrate_from_postgres(postgres)
    embedder = get_embedder()

    # ---- build the retriever + parent expander ---------------------------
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

    # ---- run the LangGraph agent flow ------------------------------------
    runtime = build_graph()
    config = {"configurable": {"deps": deps, "thread_id": "cli"}}
    final = await runtime.ainvoke({"question": question, "trace_id": "cli"}, config=config)

    # ---- print the answer ------------------------------------------------
    synth = final.get("synth")
    if final.get("refusal") or (synth and synth.refusal):
        reason = final.get("refusal_reason") or (synth.refusal_reason if synth else "")
        print(f"\n[refused] {reason}")
        return

    print("\n=== ANSWER ===\n")
    if synth and synth.summary:
        print(textwrap.fill(synth.summary, width=100))
    print("\n=== CLAIMS ===\n")
    for i, claim in enumerate(synth.claims, 1):
        print(f"{i}. {textwrap.fill(claim.text, width=100, subsequent_indent='   ')}")
        print(f"   cites: {list(claim.supporting_chunk_ids)}\n")


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python main.py \"<question>\"")
        sys.exit(1)
    asyncio.run(ask(" ".join(sys.argv[1:])))


if __name__ == "__main__":
    main()
