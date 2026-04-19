"""Convenience: ingest everything under data/raw/ using the production pipeline."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from legal_rag.embeddings import get_embedder
from legal_rag.ingestion import IngestionPipeline
from legal_rag.ingestion.pipeline import _iter_sources
from legal_rag.storage import InMemoryCitationGraph, PostgresDocumentStore, QdrantChunkStore


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    qdrant = await QdrantChunkStore.connect()
    postgres = await PostgresDocumentStore.connect()
    graph = InMemoryCitationGraph()
    embedder = get_embedder()
    pipe = IngestionPipeline(embedder=embedder, qdrant=qdrant, postgres=postgres, graph=graph)
    sources = _iter_sources(Path("data/raw"))
    if not sources:
        print("No sources under data/raw/")
        return
    reports = await pipe.ingest_many(sources)
    ok = sum(1 for r in reports if r.passes_minimums())
    print(f"Ingested {len(reports)}/{len(sources)} (passing: {ok})")


if __name__ == "__main__":
    asyncio.run(main())
