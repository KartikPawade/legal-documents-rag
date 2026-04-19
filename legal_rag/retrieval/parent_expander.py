"""Small-to-big retrieval wrapper.

Children (``chunk_level == 1``) carry the dense/sparse vectors and are
matched against queries — they're small and precise. At synthesis time the
LLM wants broader context, so we replace each child hit with its parent
chunk (fetched from Postgres). Standalone parents (no children) pass through
unchanged.

De-duplication: multiple children of the same parent collapse into one
parent chunk, keeping the HIGHEST score among their children.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from legal_rag.domain import (
    Chunk,
    ChunkZone,
    Citation,
    DocumentMetadata,
    DocumentType,
    Entity,
    PartyRole,
    RetrievedChunk,
)
from legal_rag.storage.postgres_store import PostgresDocumentStore

log = logging.getLogger(__name__)


@dataclass
class ParentExpander:
    postgres: PostgresDocumentStore

    async def expand(
        self, retrieved: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        """Replace each child hit with its parent; dedupe by parent id.

        Preserves the original ranking order: the first appearance of a
        parent_chunk_id (or standalone chunk_id) in ``retrieved`` determines
        its position in the output.
        """
        if not retrieved:
            return []

        # Map: effective_id → RetrievedChunk that wraps a CHILD pointing here.
        # For standalone parents, effective_id == chunk_id.
        parent_ids_needed: set[str] = set()
        first_hit: dict[str, RetrievedChunk] = {}  # effective_id → best RC
        order: list[str] = []

        for rc in retrieved:
            child = rc.chunk
            effective_id = child.parent_chunk_id or child.chunk_id
            if effective_id != child.chunk_id:
                parent_ids_needed.add(effective_id)
            if effective_id not in first_hit:
                first_hit[effective_id] = rc
                order.append(effective_id)
            else:
                # Keep the highest-scoring child's rc
                if rc.score > first_hit[effective_id].score:
                    first_hit[effective_id] = rc

        if not parent_ids_needed:
            # Nothing to expand — all results are standalone chunks already.
            return [first_hit[k] for k in order]

        rows = await self.postgres.fetch_chunks_by_ids(list(parent_ids_needed))

        out: list[RetrievedChunk] = []
        for eid in order:
            child_rc = first_hit[eid]
            if eid == child_rc.chunk.chunk_id:
                # Standalone hit — keep as is.
                out.append(child_rc)
                continue
            row = rows.get(eid)
            if row is None:
                # Parent missing in Postgres (should be rare; e.g. DB rollback)
                # — keep the child rather than dropping the hit.
                log.warning("parent_expansion_missing", extra={"parent_id": eid})
                out.append(child_rc)
                continue
            parent_chunk = _row_to_chunk(row)
            out.append(
                RetrievedChunk(
                    chunk=parent_chunk,
                    score=child_rc.score,
                    dense_score=child_rc.dense_score,
                    sparse_score=child_rc.sparse_score,
                    rerank_score=child_rc.rerank_score,
                )
            )
        return out


def _row_to_chunk(row: dict) -> Chunk:
    """Reconstruct a Chunk from the fetch_chunks_by_ids row dict."""
    md = DocumentMetadata(
        title=row.get("title"),
        doc_type=DocumentType(row.get("doc_type", "other")),
        party_role=PartyRole(row.get("party_role", "unknown")),
        case_name=row.get("case_name"),
        case_number=row.get("case_number"),
        court=row.get("court"),
        filing_date=row.get("filing_date"),
        jurisdiction=row.get("jurisdiction"),
        source_path=row.get("source_path"),
        source_url=row.get("source_url"),
        mime_type=row.get("mime_type") or "application/pdf",
        doc_summary=row.get("doc_summary") or "",
    )
    return Chunk(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        text=row["text"],
        embed_text="",
        section_path=tuple(row.get("section_path") or ()),
        zone=ChunkZone(row.get("zone", "body")),
        page_start=row.get("page_start") or 0,
        page_end=row.get("page_end") or 0,
        start_offset=row.get("start_offset") or 0,
        end_offset=row.get("end_offset") or len(row["text"]),
        token_count=row.get("token_count") or max(1, len(row["text"]) // 4),
        is_syllabus=row.get("is_syllabus") or False,
        has_footnote=row.get("has_footnote") or False,
        footnote_numbers=tuple(row.get("footnote_numbers") or ()),
        entities=tuple(
            Entity(
                kind=e.get("kind", "case"),
                raw=e.get("canonical") or "",
                canonical=e.get("canonical"),
                resolved_id=e.get("resolved_id"),
            )
            for e in (row.get("entities") or [])
        ),
        citations=tuple(
            Citation(
                raw=c.get("raw", ""),
                canonical=c.get("canonical"),
                resolved_id=c.get("resolved_id"),
            )
            for c in (row.get("citations") or [])
        ),
        metadata=md,
        schema_version=row.get("schema_version") or 1,
        parent_chunk_id=row.get("parent_chunk_id"),
        chunk_level=row.get("chunk_level") or 0,
        is_proposition=row.get("is_proposition") or False,
    )
