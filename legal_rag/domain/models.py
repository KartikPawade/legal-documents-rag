"""Framework-free Pydantic v2 models that flow through every tier.

Invariants:

* All models are frozen — mutation is a bug in a caller, never a shortcut here.
* No imports from LangChain, LangGraph, Qdrant, or any framework — keep this
  package testable in isolation.
* ``doc_id`` and ``chunk_id`` are deterministic (see :func:`compute_doc_id` and
  :func:`compute_chunk_id`) so re-ingestion is idempotent and schema bumps are
  catchable via version columns.
"""

from __future__ import annotations

import hashlib
from datetime import date, datetime
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt

from legal_rag.domain.enums import (
    ChunkZone,
    DocumentType,
    PartyRole,
    QueryKind,
    RetrievalStrategy,
    VerificationOutcome,
)

# --- ID helpers ---------------------------------------------------------------


def compute_doc_id(content: bytes, schema_version: int) -> str:
    h = hashlib.sha256()
    h.update(content)
    h.update(b"|v")
    h.update(str(schema_version).encode())
    return h.hexdigest()[:32]


def compute_chunk_id(doc_id: str, section_path: tuple[str, ...], start_offset: int) -> str:
    h = hashlib.sha256()
    h.update(doc_id.encode())
    h.update(b"|")
    h.update("/".join(section_path).encode())
    h.update(b"|")
    h.update(str(start_offset).encode())
    return h.hexdigest()[:16]


# --- Base ---------------------------------------------------------------------


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


# --- Ingestion artifacts ------------------------------------------------------


class RawPage(_Frozen):
    page_number: NonNegativeInt
    text: str
    char_boxes: list[tuple[float, float, float, float]] | None = None
    width: float | None = None
    height: float | None = None


class DocumentMetadata(_Frozen):
    """Minimum metadata every document carries regardless of schema."""

    title: str | None = None
    doc_type: DocumentType = DocumentType.OTHER
    party_role: PartyRole = PartyRole.UNKNOWN
    case_name: str | None = None
    case_number: str | None = None
    court: str | None = None
    filing_date: date | None = None
    jurisdiction: str | None = None
    source_url: str | None = None
    source_path: str | None = None
    mime_type: str = "application/octet-stream"
    # Factual 1-sentence summary (≤200 chars) generated at ingest.
    # Prefixed into chunk.embed_text at ingest so chunks from different
    # docs with identical boilerplate (statute quotes, Rule 10b-5 text)
    # embed distinctly — halves Document Retrieval Mismatch per Stanford.
    doc_summary: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)


class RawDocument(_Frozen):
    """Output of a ``Parser``. Flat page representation + metadata."""

    doc_id: str
    metadata: DocumentMetadata
    pages: list[RawPage]
    full_text: str


class Section(_Frozen):
    """Node in the document section tree."""

    path: tuple[str, ...]
    title: str
    zone: ChunkZone
    page_start: NonNegativeInt
    page_end: NonNegativeInt
    start_offset: NonNegativeInt
    end_offset: NonNegativeInt
    children: tuple["Section", ...] = ()


class Entity(_Frozen):
    kind: str  # "case" | "statute" | "regulation" | "party" | "court" | "judge"
    raw: str
    canonical: str | None = None
    resolved_id: str | None = None  # intra-corpus doc_id OR "external:<slug>"
    attrs: dict[str, Any] = Field(default_factory=dict)


class Citation(_Frozen):
    """A legal citation extracted from a chunk. A citation IS an Entity of kind=case."""

    raw: str
    canonical: str | None = None
    reporter: str | None = None
    volume: int | None = None
    page: int | None = None
    resolved_id: str | None = None  # intra-corpus doc_id or "external:<slug>"
    source_chunk_id: str | None = None


class SegmentedDocument(_Frozen):
    """Output of a ``Segmenter``. Adds the section tree and zone labels."""

    raw: RawDocument
    sections: tuple[Section, ...]
    # Parsed but not yet resolved (tables of authorities, etc.)
    prefetched_citations: tuple[Citation, ...] = ()


class EnrichedDocument(_Frozen):
    """Output of an ``Enricher``. Adds entities and resolved citations."""

    segmented: SegmentedDocument
    entities: tuple[Entity, ...] = ()
    citations: tuple[Citation, ...] = ()


# --- The final retrievable unit ----------------------------------------------


class Chunk(_Frozen):
    """The final retrievable unit written to Qdrant + Postgres.

    Parent/child model:
      * ``chunk_level == 0``: PARENT / leaf chunk. Returned to the synthesizer.
        If it has children (chunk_level=1 chunks pointing at it), it is NOT
        embedded in Qdrant — the children carry the dense vectors.
      * ``chunk_level == 1``: CHILD. Small (~250 tok) retrieval-time chunk.
        Embedded in Qdrant. At retrieval time the hybrid retriever replaces
        each child hit with its parent for synthesis.
      * ``parent_chunk_id``: None for top-level parents; set to the parent's
        chunk_id for children.

    Standalone short chunks (section body ≤ child target) live as parents
    with no children; they are embedded directly.
    """

    chunk_id: str
    doc_id: str
    text: str
    # Index-time representation. Built as:
    #   doc_summary + " | " + contextual_prefix + chunk_text
    # Falls back to ``text`` when empty.
    embed_text: str = ""
    section_path: tuple[str, ...]
    zone: ChunkZone
    page_start: NonNegativeInt
    page_end: NonNegativeInt
    start_offset: NonNegativeInt
    end_offset: NonNegativeInt
    token_count: NonNegativeInt
    is_syllabus: bool = False
    has_footnote: bool = False
    footnote_numbers: tuple[int, ...] = ()
    entities: tuple[Entity, ...] = ()
    citations: tuple[Citation, ...] = ()
    metadata: DocumentMetadata
    schema_version: int
    # --- parent/child indexing ---
    parent_chunk_id: str | None = None   # set on children, None on parents
    chunk_level: int = 0                 # 0 = parent/leaf, 1 = child
    is_proposition: bool = False         # load-bearing HELD/conclude sentence


class Document(_Frozen):
    """Authoritative document record (Postgres)."""

    doc_id: str
    metadata: DocumentMetadata
    page_count: NonNegativeInt
    chunk_ids: tuple[str, ...]
    created_at: datetime
    schema_version: int


# --- Retrieval ---------------------------------------------------------------


class RetrievedChunk(_Frozen):
    chunk: Chunk
    score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    rerank_score: float | None = None


class RetrievalFilters(_Frozen):
    doc_types: tuple[DocumentType, ...] | None = None
    party_roles: tuple[PartyRole, ...] | None = None
    case_names: tuple[str, ...] | None = None
    case_numbers: tuple[str, ...] | None = None
    is_syllabus: bool | None = None
    zones: tuple[ChunkZone, ...] | None = None
    # Joined ``section_path`` prefix, e.g. ``("Argument", "B")`` — narrows the
    # search to a specific sub-tree when the planner can tell us which one.
    section_path_prefix: tuple[str, ...] | None = None


class RetrievalPlan(_Frozen):
    strategy: RetrievalStrategy
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)
    top_k: int = 8
    # For hybrid_party_split: the two role sets to fan out on.
    party_splits: tuple[tuple[PartyRole, ...], ...] | None = None


# --- Agent state: queries, plans, claims, verification -----------------------


class ClassifiedQuery(_Frozen):
    text: str
    kind: QueryKind
    parties_of_interest: tuple[PartyRole, ...] = ()
    case_names: tuple[str, ...] = ()
    reasoning: str | None = None


# --- Planner: decomposed sub-queries + plan ---------------------------------


class SubQuery(_Frozen):
    """A single sub-question produced by the decomposer.

    Carries retrieval hints (filter fields) so the executor can scope the
    search. An empty hint = no filter applied for that field. Keep the text
    self-contained — the executor embeds ``text`` directly, without the
    surrounding question context.
    """

    text: str
    # Retrieval scope hints (push-down filters). All optional.
    case_name: str | None = None
    party_role: PartyRole | None = None
    doc_type: DocumentType | None = None
    section_path_prefix: tuple[str, ...] | None = None
    # Execution strategy: "hybrid" (default), "multi_hop" (walk citation
    # graph), or "aggregative" (corpus-wide). Planner picks.
    strategy: str = "hybrid"
    # Planner's rationale — useful for debugging and verifier feedback.
    rationale: str | None = None
    # Retrieval width for this sub-query.
    top_k: NonNegativeInt = 6


class QueryPlan(_Frozen):
    """Output of the decomposer. Drives parallel sub-agent execution."""

    sub_queries: tuple[SubQuery, ...]
    # One-line planner rationale for traces.
    notes: str | None = None


class PlannedStep(_Frozen):
    """One unit of work produced by the planner."""

    sub_agent: str  # "retrieval_agent" | "comparative_agent" | "multi_hop_agent"
    goal: str
    retrieval_plan: RetrievalPlan | None = None
    depends_on: tuple[str, ...] = ()


class Claim(_Frozen):
    """A single grounded statement in the final answer."""

    text: str
    supporting_chunk_ids: tuple[str, ...]


class SynthesizedAnswer(_Frozen):
    question: str
    claims: tuple[Claim, ...]
    summary: str = ""  # optional short paraphrase for the user
    refusal: bool = False
    refusal_reason: str | None = None


class ClaimVerification(_Frozen):
    claim_index: int
    grounded: bool
    reason: str | None = None


class VerificationReport(_Frozen):
    outcome: VerificationOutcome
    claims: tuple[ClaimVerification, ...]
    answerable: bool
    notes: str | None = None


# --- Reducers exported for the orchestration layer ---------------------------


def merge_retrieved(
    left: list[RetrievedChunk], right: list[RetrievedChunk]
) -> list[RetrievedChunk]:
    """LangGraph reducer: concurrent-safe merge of retrieved-chunk lists.

    Deduplicates by chunk_id, preferring the higher-scoring copy.
    """
    by_id: dict[str, RetrievedChunk] = {}
    for rc in (*left, *right):
        existing = by_id.get(rc.chunk.chunk_id)
        if existing is None or rc.score > existing.score:
            by_id[rc.chunk.chunk_id] = rc
    return sorted(by_id.values(), key=lambda r: r.score, reverse=True)


# Public re-export for Annotated[...] in state typedicts.
RetrievedEvidence = Annotated[list[RetrievedChunk], merge_retrieved]
