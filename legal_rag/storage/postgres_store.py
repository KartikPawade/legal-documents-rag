"""Postgres authoritative document + chunk store.

Qdrant can be rebuilt from this. Two tables: ``documents`` (one row per doc,
JSONB metadata) and ``chunks`` (one row per chunk, text + structural data).
Deterministic IDs make upsert safe.
"""

from __future__ import annotations

import json
import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from legal_rag.config import get_settings
from legal_rag.domain import Chunk, Document

log = logging.getLogger(__name__)


_SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id           TEXT PRIMARY KEY,
    title            TEXT,
    doc_type         TEXT NOT NULL,
    party_role       TEXT NOT NULL,
    case_name        TEXT,
    case_number      TEXT,
    court            TEXT,
    filing_date      DATE,
    jurisdiction     TEXT,
    source_path      TEXT,
    source_url       TEXT,
    mime_type        TEXT NOT NULL,
    page_count       INTEGER NOT NULL,
    schema_version   INTEGER NOT NULL,
    metadata         JSONB NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id         TEXT PRIMARY KEY,
    doc_id           TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    text             TEXT NOT NULL,
    section_path     TEXT[] NOT NULL,
    zone             TEXT NOT NULL,
    page_start       INTEGER NOT NULL,
    page_end         INTEGER NOT NULL,
    start_offset     INTEGER NOT NULL,
    end_offset       INTEGER NOT NULL,
    token_count      INTEGER NOT NULL,
    is_syllabus      BOOLEAN NOT NULL DEFAULT false,
    has_footnote     BOOLEAN NOT NULL DEFAULT false,
    footnote_numbers INTEGER[] NOT NULL DEFAULT '{}',
    entities         JSONB NOT NULL DEFAULT '[]'::jsonb,
    citations        JSONB NOT NULL DEFAULT '[]'::jsonb,
    schema_version   INTEGER NOT NULL
);

-- Idempotent migrations for pre-existing deployments.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS has_footnote BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS footnote_numbers INTEGER[] NOT NULL DEFAULT '{}';

CREATE INDEX IF NOT EXISTS chunks_doc_id_idx ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS chunks_zone_idx   ON chunks(zone);
CREATE INDEX IF NOT EXISTS documents_case_name_idx  ON documents(case_name);
CREATE INDEX IF NOT EXISTS documents_party_role_idx ON documents(party_role);
"""


class PostgresDocumentStore:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine
        self._sessionmaker = async_sessionmaker(engine, expire_on_commit=False)

    @classmethod
    async def connect(cls) -> PostgresDocumentStore:
        s = get_settings()
        engine = create_async_engine(
            s.postgres.dsn,
            pool_size=s.postgres.pool_size,
            max_overflow=s.postgres.max_overflow,
            pool_pre_ping=True,
        )
        store = cls(engine)
        await store.ensure_schema()
        return store

    async def ensure_schema(self) -> None:
        async with self._engine.begin() as conn:
            for stmt in _SCHEMA_DDL.strip().split(";\n"):
                if stmt.strip():
                    await conn.execute(text(stmt))

    async def upsert_document(self, doc: Document, chunks: list[Chunk]) -> None:
        md = doc.metadata
        async with self._engine.begin() as conn:
            await conn.execute(
                text(
                    """
                    INSERT INTO documents
                      (doc_id, title, doc_type, party_role, case_name, case_number,
                       court, filing_date, jurisdiction, source_path, source_url,
                       mime_type, page_count, schema_version, metadata, created_at)
                    VALUES
                      (:doc_id, :title, :doc_type, :party_role, :case_name, :case_number,
                       :court, :filing_date, :jurisdiction, :source_path, :source_url,
                       :mime_type, :page_count, :schema_version, CAST(:metadata AS JSONB), :created_at)
                    ON CONFLICT (doc_id) DO UPDATE SET
                      title=EXCLUDED.title,
                      doc_type=EXCLUDED.doc_type,
                      party_role=EXCLUDED.party_role,
                      case_name=EXCLUDED.case_name,
                      case_number=EXCLUDED.case_number,
                      court=EXCLUDED.court,
                      filing_date=EXCLUDED.filing_date,
                      jurisdiction=EXCLUDED.jurisdiction,
                      source_path=EXCLUDED.source_path,
                      source_url=EXCLUDED.source_url,
                      mime_type=EXCLUDED.mime_type,
                      page_count=EXCLUDED.page_count,
                      schema_version=EXCLUDED.schema_version,
                      metadata=EXCLUDED.metadata
                    """
                ),
                {
                    "doc_id": doc.doc_id,
                    "title": md.title,
                    "doc_type": md.doc_type.value,
                    "party_role": md.party_role.value,
                    "case_name": md.case_name,
                    "case_number": md.case_number,
                    "court": md.court,
                    "filing_date": md.filing_date,
                    "jurisdiction": md.jurisdiction,
                    "source_path": md.source_path,
                    "source_url": md.source_url,
                    "mime_type": md.mime_type,
                    "page_count": doc.page_count,
                    "schema_version": doc.schema_version,
                    "metadata": json.dumps(md.extra or {}),
                    "created_at": doc.created_at,
                },
            )
            # Replace all chunks for this doc (simplest correct upsert).
            await conn.execute(text("DELETE FROM chunks WHERE doc_id = :d"), {"d": doc.doc_id})
            for ch in chunks:
                await conn.execute(
                    text(
                        """
                        INSERT INTO chunks
                          (chunk_id, doc_id, text, section_path, zone, page_start, page_end,
                           start_offset, end_offset, token_count, is_syllabus,
                           has_footnote, footnote_numbers,
                           entities, citations, schema_version)
                        VALUES
                          (:chunk_id, :doc_id, :text, :section_path, :zone, :page_start, :page_end,
                           :start_offset, :end_offset, :token_count, :is_syllabus,
                           :has_footnote, :footnote_numbers,
                           CAST(:entities AS JSONB), CAST(:citations AS JSONB), :schema_version)
                        """
                    ),
                    {
                        "chunk_id": ch.chunk_id,
                        "doc_id": ch.doc_id,
                        "text": ch.text,
                        "section_path": list(ch.section_path),
                        "zone": ch.zone.value,
                        "page_start": ch.page_start,
                        "page_end": ch.page_end,
                        "start_offset": ch.start_offset,
                        "end_offset": ch.end_offset,
                        "token_count": ch.token_count,
                        "is_syllabus": ch.is_syllabus,
                        "has_footnote": ch.has_footnote,
                        "footnote_numbers": list(ch.footnote_numbers),
                        "entities": json.dumps(
                            [
                                {"kind": e.kind, "canonical": e.canonical, "resolved_id": e.resolved_id}
                                for e in ch.entities
                            ]
                        ),
                        "citations": json.dumps(
                            [
                                {"raw": c.raw, "canonical": c.canonical, "resolved_id": c.resolved_id}
                                for c in ch.citations
                            ]
                        ),
                        "schema_version": ch.schema_version,
                    },
                )

    async def delete_document(self, doc_id: str) -> None:
        async with self._engine.begin() as conn:
            await conn.execute(text("DELETE FROM documents WHERE doc_id = :d"), {"d": doc_id})

    async def list_case_names(self) -> list[str]:
        async with self._engine.connect() as conn:
            result = await conn.execute(text(
                "SELECT DISTINCT case_name FROM documents WHERE case_name IS NOT NULL"
            ))
            return [r[0] for r in result.fetchall()]

    async def list_doc_anchors(self) -> list[dict]:
        """Return (doc_id, case_name, case_number, title) for each document.

        Consumed by the anchor extractor in the retrieval layer to resolve
        question-level entity mentions to corpus doc_ids.
        """
        async with self._engine.connect() as conn:
            rows = (await conn.execute(text(
                "SELECT doc_id, case_name, case_number, title FROM documents"
            ))).fetchall()
        return [
            {"doc_id": r[0], "case_name": r[1], "case_number": r[2], "title": r[3]}
            for r in rows
        ]
