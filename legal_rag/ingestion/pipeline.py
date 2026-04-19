"""The ingestion driver.

Async, bounded parallelism, per-document error isolation, transactional writes
across Qdrant, Postgres, and the citation graph. One bad PDF does not fail the
batch.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import mimetypes
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from legal_rag.config import get_settings
from legal_rag.domain import Document
from legal_rag.embeddings import Embedder, get_embedder
from legal_rag.ingestion.chunker import SectionAwareChunker
from legal_rag.ingestion.enricher import EyeciteEnricher
from legal_rag.ingestion.footnote_linker import link_footnotes
from legal_rag.ingestion.parsers import default_registry as default_parser_registry
from legal_rag.ingestion.protocols import DocumentSource
from legal_rag.ingestion.quality import QualityReport, compute as compute_quality
from legal_rag.ingestion.segmenters import default_registry as default_segmenter_registry
from legal_rag.ingestion.sources import FileSource
from legal_rag.ingestion.triage import triage
from legal_rag.storage.citation_graph import InMemoryCitationGraph
from legal_rag.storage.postgres_store import PostgresDocumentStore
from legal_rag.storage.qdrant_store import QdrantChunkStore

log = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(
        self,
        *,
        embedder: Embedder,
        qdrant: QdrantChunkStore,
        postgres: PostgresDocumentStore,
        graph: InMemoryCitationGraph,
        parser_registry=None,
        segmenter_registry=None,
        chunker=None,
        enricher=None,
    ) -> None:
        self.parsers = parser_registry or default_parser_registry()
        self.segmenters = segmenter_registry or default_segmenter_registry()
        self.chunker = chunker or SectionAwareChunker()
        self.enricher = enricher or EyeciteEnricher()
        self.embedder = embedder
        self.qdrant = qdrant
        self.postgres = postgres
        self.graph = graph

    async def ingest_one(self, source: DocumentSource) -> QualityReport:
        parser = self.parsers.must_get(source.mime_type)
        raw = await parser.parse(source)

        # Stage 1: triage
        metadata = await triage(raw)
        raw = raw.model_copy(update={"metadata": metadata})

        # Stage 2: footnote linking — reattach bottom-of-page footnote text
        # to its call site BEFORE segmentation, so sections and chunks see
        # footnotes as inline ``[fnN: ...]`` markers rather than dangling
        # blocks that get split by the chunker.
        raw = link_footnotes(raw)

        # Stage 3: segment
        segmenter = self.segmenters.resolve(raw)
        seg = segmenter.segment(raw)

        # Stage 4: enrich
        enriched = await self.enricher.enrich(seg)

        # Stage 5: chunk
        chunks = self.chunker.chunk(enriched)
        if not chunks:
            log.warning("no_chunks_produced", extra={"doc_id": raw.doc_id, "source": source.name})

        # Stage 6: embed + index (transactional)
        vectors = await self.embedder.embed_texts([c.text for c in chunks]) if chunks else []
        doc_record = Document(
            doc_id=raw.doc_id,
            metadata=raw.metadata,
            page_count=len(raw.pages),
            chunk_ids=tuple(c.chunk_id for c in chunks),
            created_at=datetime.now(timezone.utc),
            schema_version=get_settings().ingestion.schema_version,
        )

        await self._transactional_upsert(doc_record, chunks, vectors, enriched)

        report = compute_quality(enriched, chunks)
        log.info("ingest_quality_report", extra=report.__dict__)
        return report

    async def ingest_many(self, sources: Iterable[DocumentSource]) -> list[QualityReport]:
        sem = asyncio.Semaphore(get_settings().ingestion.ingest_concurrency)
        sources_list = list(sources)

        async def _one(src: DocumentSource) -> QualityReport | Exception:
            async with sem:
                try:
                    return await self.ingest_one(src)
                except Exception as exc:  # noqa: BLE001 — per-document isolation
                    log.exception("ingest_failed", extra={"source": src.name})
                    return exc

        raw_results = await asyncio.gather(*(_one(s) for s in sources_list))
        return [r for r in raw_results if isinstance(r, QualityReport)]

    async def _transactional_upsert(
        self,
        doc: Document,
        chunks: list,
        vectors: list[list[float]],
        enriched,
    ) -> None:
        # Postgres first — it's the source of truth. If it fails, skip Qdrant.
        await self.postgres.upsert_document(doc, chunks)
        try:
            if chunks:
                await self.qdrant.upsert_chunks(chunks, vectors)
            self.graph.ingest(doc, enriched.citations)
        except Exception:
            log.exception("downstream_write_failed_rolling_back_postgres", extra={"doc_id": doc.doc_id})
            await self.postgres.delete_document(doc.doc_id)
            raise


# --- CLI -------------------------------------------------------------------


def _iter_sources(input_path: Path) -> list[DocumentSource]:
    if input_path.is_file():
        return [FileSource.from_path(input_path)]
    out: list[DocumentSource] = []
    for p in sorted(input_path.rglob("*")):
        if not p.is_file():
            continue
        mt, _ = mimetypes.guess_type(str(p))
        if mt in {"application/pdf"}:
            out.append(FileSource.from_path(p))
    return out


async def _run(input_path: Path) -> None:
    embedder = get_embedder()
    qdrant = await QdrantChunkStore.connect()
    postgres = await PostgresDocumentStore.connect()
    graph = InMemoryCitationGraph()

    pipe = IngestionPipeline(
        embedder=embedder,
        qdrant=qdrant,
        postgres=postgres,
        graph=graph,
    )
    sources = _iter_sources(input_path)
    if not sources:
        log.warning("no_sources_found", extra={"path": str(input_path)})
        return
    reports = await pipe.ingest_many(sources)
    ok = sum(1 for r in reports if r.passes_minimums())
    log.info("ingest_batch_complete", extra={"total": len(sources), "ok": ok})


def cli() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(prog="legal-rag-ingest")
    ap.add_argument("--input", required=True, help="File or directory to ingest")
    ap.add_argument("--collection", default=None, help="Override Qdrant collection name")
    args = ap.parse_args()
    if args.collection:
        import os
        os.environ["LEGAL_RAG__QDRANT__COLLECTION"] = args.collection
    asyncio.run(_run(Path(args.input)))


if __name__ == "__main__":
    cli()
