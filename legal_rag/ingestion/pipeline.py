"""Ingestion pipeline — unstructured.io + parent/child + SAC + propositions.

Stages (per-document):

  1. Parse — ``unstructured.partition_pdf(strategy="fast")``. Headers/Footers
     are filtered by element type. Content elements are retained for the
     segmenter.
  2. Triage — LLM-classified document metadata (case_name, doc_type, party_role).
  3. SAC — LLM-generated 1-sentence document summary stored on
     :class:`DocumentMetadata`. Halves Document Retrieval Mismatch.
  4. Footnote linking — reattach bottom-of-page footnote text to call sites.
  5. Segment — :class:`ElementSegmenter` builds sections from Title/ListItem
     elements, doc-type dispatched.
  6. Enrich — eyecite citations, statute/regulation entities.
  7. Chunk (parent-child) — :class:`ParentChildChunker` emits standalone
     chunks for small sections, and parent + children pairs for long ones.
  8. Proposition extraction — HELD / We conclude / Question-presented
     sentences become additional small proposition chunks tagged for
     reranker priors.
  9. Contextual retrieval — LLM context sentence per embed-bound chunk
     (Anthropic method).
 10. Compose embed_text — ``doc_summary | context | chunk_text`` on every chunk.
 11. Embed only chunks that will be dense-searched:
       * children (chunk_level == 1)
       * standalone parents (chunk_level == 0 AND no child points at them)
     Parents with children are NOT embedded (children carry the vectors)
     but ARE written to Postgres for parent expansion at retrieval time.
 12. Transactional upsert: Postgres (all chunks) → Qdrant (indexable chunks
     only) → citation graph. Rolls back Postgres on downstream failure.
"""

from __future__ import annotations

import asyncio
import logging
import mimetypes
import os
import tempfile
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from legal_rag.config import get_settings
from legal_rag.domain import Chunk, Document
from legal_rag.embeddings import Embedder, get_embedder
from legal_rag.ingestion.chunker import ParentChildChunker
from legal_rag.ingestion.contextual import generate_contexts
from legal_rag.ingestion.embed_text import apply_to_all as compose_embed_texts
from legal_rag.ingestion.enricher import EyeciteEnricher
from legal_rag.ingestion.footnote_linker import link_footnotes
from legal_rag.ingestion.parser import elements_to_raw_document, partition_pdf
from legal_rag.ingestion.propositions import extract_propositions
from legal_rag.ingestion.protocols import DocumentSource
from legal_rag.ingestion.quality import QualityReport, compute as compute_quality
from legal_rag.ingestion.sac import generate_doc_summary
from legal_rag.ingestion.segmenter import ElementSegmenter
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
        chunker=None,
        enricher=None,
    ) -> None:
        self.segmenter = ElementSegmenter()
        self.chunker = chunker or ParentChildChunker()
        self.enricher = enricher or EyeciteEnricher()
        self.embedder = embedder
        self.qdrant = qdrant
        self.postgres = postgres
        self.graph = graph

    async def ingest_one(self, source: DocumentSource) -> QualityReport:
        s = get_settings().ingestion
        raw_bytes = await source.read_bytes()

        # ---- Stage 1: parse with unstructured -----------------------------
        suffix = Path(source.name).suffix or ".pdf"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name
        try:
            elements = await asyncio.get_event_loop().run_in_executor(
                None, partition_pdf, tmp_path
            )
        finally:
            os.unlink(tmp_path)
        raw, content_elements = elements_to_raw_document(elements, source.name, raw_bytes)

        # ---- Stage 2: triage ---------------------------------------------
        metadata = await triage(raw)

        # ---- Stage 3: SAC — document summary -----------------------------
        doc_summary = await generate_doc_summary(raw, metadata)
        metadata = metadata.model_copy(update={"doc_summary": doc_summary})
        raw = raw.model_copy(update={"metadata": metadata})
        log.info(
            "ingest_doc_summary",
            extra={"doc_id": raw.doc_id, "summary": doc_summary[:120]},
        )

        # ---- Stage 4: footnote linking -----------------------------------
        raw = link_footnotes(raw)

        # ---- Stage 5: segment --------------------------------------------
        seg = self.segmenter.segment(raw, content_elements)
        log.info(
            "ingest_segmented",
            extra={
                "doc_id": raw.doc_id,
                "sections": len(seg.sections),
                "zones": [sec.zone.value for sec in seg.sections],
            },
        )

        # ---- Stage 6: enrich ---------------------------------------------
        enriched = await self.enricher.enrich(seg)

        # ---- Stage 7: chunk (parent-child) -------------------------------
        chunks: list[Chunk] = self.chunker.chunk(enriched)
        if not chunks:
            log.warning(
                "no_chunks_produced",
                extra={"doc_id": raw.doc_id, "source": source.name},
            )
            # Nothing to index; still persist the document record.
            doc_record = self._document_record(raw, chunks)
            await self._transactional_upsert(doc_record, chunks, [], enriched)
            return compute_quality(enriched, chunks)

        # ---- Stage 8: proposition extraction -----------------------------
        if s.enable_proposition_extraction:
            props = extract_propositions(chunks)
            if props:
                chunks = chunks + props
                log.info(
                    "ingest_propositions_added",
                    extra={"doc_id": raw.doc_id, "count": len(props)},
                )

        # ---- Stage 9: contextual retrieval (Anthropic method) ------------
        contexts: dict[str, str] = {}
        if s.enable_contextual_retrieval:
            contexts = await generate_contexts(chunks, metadata)

        # ---- Stage 10: compose embed_text --------------------------------
        chunks = compose_embed_texts(chunks, doc_summary=doc_summary, contexts=contexts)

        # ---- Stage 11: partition + embed ---------------------------------
        indexable = _pick_indexable(chunks)
        vectors: list[list[float]] = []
        if indexable:
            vectors = await self.embedder.embed_texts(
                [c.embed_text or c.text for c in indexable]
            )

        # ---- Stage 12: persist -------------------------------------------
        doc_record = self._document_record(raw, chunks)
        await self._transactional_upsert(doc_record, chunks, vectors, enriched, indexable=indexable)

        report = compute_quality(enriched, chunks)
        log.info("ingest_quality_report", extra=report.__dict__)
        return report

    def _document_record(self, raw, chunks: list[Chunk]) -> Document:
        return Document(
            doc_id=raw.doc_id,
            metadata=raw.metadata,
            page_count=len(raw.pages),
            chunk_ids=tuple(c.chunk_id for c in chunks),
            created_at=datetime.now(timezone.utc),
            schema_version=get_settings().ingestion.schema_version,
        )

    async def ingest_many(self, sources: Iterable[DocumentSource]) -> list[QualityReport]:
        sem = asyncio.Semaphore(get_settings().ingestion.ingest_concurrency)
        sources_list = list(sources)

        async def _one(src: DocumentSource) -> QualityReport | Exception:
            async with sem:
                try:
                    return await self.ingest_one(src)
                except Exception as exc:  # noqa: BLE001
                    log.exception("ingest_failed", extra={"source": src.name})
                    return exc

        raw_results = await asyncio.gather(*(_one(s) for s in sources_list))
        return [r for r in raw_results if isinstance(r, QualityReport)]

    async def _transactional_upsert(
        self,
        doc: Document,
        chunks: list[Chunk],
        vectors: list[list[float]],
        enriched,
        *,
        indexable: list[Chunk] | None = None,
    ) -> None:
        """Write: Postgres (all chunks) → Qdrant (indexable only) → graph.

        Rolls back the Postgres insert if Qdrant or the graph write fails.
        """
        await self.postgres.upsert_document(doc, chunks)
        try:
            if indexable and vectors:
                await self.qdrant.upsert_chunks(indexable, vectors)
            self.graph.ingest(doc, enriched.citations)
        except Exception:
            log.exception(
                "downstream_write_failed_rolling_back_postgres",
                extra={"doc_id": doc.doc_id},
            )
            await self.postgres.delete_document(doc.doc_id)
            raise


# ---- helpers ----------------------------------------------------------------


def _pick_indexable(chunks: list[Chunk]) -> list[Chunk]:
    """Return only chunks that should be dense/sparse-indexed in Qdrant.

    Rules:
      * Every child (chunk_level == 1) → indexed.
      * Every parent (chunk_level == 0) → indexed ONLY if no child points at it
        (i.e. it's a standalone chunk, not a parent-of-children).

    This avoids wasting embedding cost on parent text that will never be
    matched by a query — children carry the precision, parents carry the
    synthesis context (and are fetched via Postgres at retrieval time).
    """
    has_children = {c.parent_chunk_id for c in chunks if c.chunk_level == 1 and c.parent_chunk_id}
    out: list[Chunk] = []
    for c in chunks:
        if c.chunk_level == 1:
            out.append(c)
            continue
        # chunk_level == 0
        if c.chunk_id in has_children:
            continue  # parent-of-children; skip embedding
        out.append(c)
    return out


def _iter_sources(input_path: Path) -> list[DocumentSource]:
    if input_path.is_file():
        return [FileSource.from_path(input_path)]
    out: list[DocumentSource] = []
    for p in sorted(input_path.rglob("*")):
        if not p.is_file():
            continue
        mt, _ = mimetypes.guess_type(str(p))
        if mt == "application/pdf":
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


# ---- CLI entry point --------------------------------------------------------


def cli() -> None:
    """``legal-rag-ingest --input <file-or-dir> [--collection NAME]``."""
    import argparse
    import os

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(prog="legal-rag-ingest")
    ap.add_argument("--input", required=True, help="File or directory to ingest")
    ap.add_argument("--collection", default=None, help="Override Qdrant collection name")
    args = ap.parse_args()
    if args.collection:
        os.environ["LEGAL_RAG__QDRANT__COLLECTION"] = args.collection
    asyncio.run(_run(Path(args.input)))


if __name__ == "__main__":
    cli()
