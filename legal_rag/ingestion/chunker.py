"""Section-aware chunker.

Three invariants enforced as executable code (SPEC §4.2 Stage 5):

1. A chunk never crosses a section boundary.
2. Paragraph and sentence boundaries are respected.
3. Every chunk carries ``section_path``, page range, offsets, zone, and
   inherited document metadata.

Non-retrievable zones (Table of Contents, Table of Authorities) are skipped.
Syllabus chunks are tagged via ``is_syllabus=True`` so the synthesizer can
attribute correctly.

Two correctness fixes vs. the first cut:

* Entity/citation attribution uses **overlap** semantics (any overlap with
  the chunk span), not strict containment. Previously a citation straddling
  a chunk boundary was orphaned from both chunks.
* Near-duplicate chunks are dropped via MinHash+LSH after chunking, before
  embeddings are computed. The overlap window between consecutive chunks
  produces semantically identical passages without this step.

Footnote markers of the form ``[fn N: ...]`` — emitted by
:mod:`legal_rag.ingestion.footnote_linker` — are detected so the chunk can
carry ``has_footnote=True`` + ``footnote_numbers`` for synthesis attribution.

Entity scan uses Aho-Corasick when :mod:`pyahocorasick` is installed; the
fallback is a per-entity ``str.find`` scan that was O(N·M).
"""

from __future__ import annotations

import logging
import re

from legal_rag.config import get_settings
from legal_rag.domain import (
    Chunk,
    ChunkZone,
    EnrichedDocument,
    Entity,
    RetrievalStrategy,  # noqa: F401 — imported for type-narrowing elsewhere
    Section,
)
from legal_rag.domain.models import Citation, compute_chunk_id

log = logging.getLogger(__name__)

# Non-retrievable zones by title.
_SKIP_TITLES = {"Table of Contents", "Table of Authorities"}

# ~1 token / 4 chars of English; accurate enough for chunk sizing.
_CHARS_PER_TOKEN = 4

# Inline footnote marker produced by the footnote linker:
#   [fn 3: The Court... ]
_FN_MARKER_RE = re.compile(r"\[fn\s*(\d{1,3})\s*:", re.IGNORECASE)


class SectionAwareChunker:
    """Slices a document into retrievable chunks, respecting structural boundaries."""

    def chunk(self, enriched: EnrichedDocument) -> list[Chunk]:
        s = get_settings().ingestion
        target_chars = s.chunk_target_tokens * _CHARS_PER_TOKEN
        overlap_chars = s.chunk_overlap_tokens * _CHARS_PER_TOKEN

        seg = enriched.segmented
        raw = seg.raw
        text = raw.full_text
        metadata = raw.metadata

        # O(N + total_matches) entity / citation indexes.
        entities_in_range = _index_entities_aho(enriched, text)
        citations_in_range = _index_citations_aho(enriched.citations, text)

        chunks: list[Chunk] = []
        for section in seg.sections:
            if section.title in _SKIP_TITLES:
                continue

            body = text[section.start_offset : section.end_offset]
            if not body.strip():
                continue

            for local_start, local_end in _slice_section(body, target_chars, overlap_chars):
                global_start = section.start_offset + local_start
                global_end = section.start_offset + local_end
                chunk_text = text[global_start:global_end].strip()
                if not chunk_text:
                    continue
                page_start, page_end = _page_range(raw, global_start, global_end)
                ents = _overlap_entities(entities_in_range, global_start, global_end)
                cits = _overlap_citations(citations_in_range, global_start, global_end)
                fn_nums = sorted({int(m.group(1)) for m in _FN_MARKER_RE.finditer(chunk_text)})
                chunk_id = compute_chunk_id(raw.doc_id, section.path, global_start)
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=raw.doc_id,
                        text=chunk_text,
                        section_path=section.path,
                        zone=section.zone,
                        page_start=page_start,
                        page_end=page_end,
                        start_offset=global_start,
                        end_offset=global_end,
                        token_count=max(1, len(chunk_text) // _CHARS_PER_TOKEN),
                        is_syllabus=(section.zone == ChunkZone.SYLLABUS),
                        has_footnote=bool(fn_nums),
                        footnote_numbers=tuple(fn_nums),
                        entities=tuple(ents),
                        citations=tuple(cits),
                        metadata=metadata,
                        schema_version=s.schema_version,
                    )
                )
        return _dedupe_near_duplicates(chunks, threshold=s.dedup_jaccard_threshold)


# --- slicing -----------------------------------------------------------------

_PARA_SPLIT = re.compile(r"\n\s*\n+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _slice_section(body: str, target_chars: int, overlap_chars: int) -> list[tuple[int, int]]:
    """Return ``(start, end)`` char offsets (into ``body``) for each chunk.

    Paragraph-first: pack paragraphs into chunks up to ``target_chars``. If a
    single paragraph is larger than 1.5x target, fall to sentence packing.
    """
    out: list[tuple[int, int]] = []
    if not body.strip():
        return out

    paragraphs: list[tuple[int, int]] = []
    cursor = 0
    for m in _PARA_SPLIT.finditer(body):
        if m.start() > cursor:
            paragraphs.append((cursor, m.start()))
        cursor = m.end()
    if cursor < len(body):
        paragraphs.append((cursor, len(body)))
    if not paragraphs:
        paragraphs = [(0, len(body))]

    max_chars = int(target_chars * 1.5)
    buf_start: int | None = None
    buf_end = 0
    for p_start, p_end in paragraphs:
        p_len = p_end - p_start
        if p_len > max_chars:
            if buf_start is not None:
                out.append((buf_start, buf_end))
                buf_start = None
            out.extend(_sentence_pack(body, p_start, p_end, target_chars, overlap_chars))
            continue

        if buf_start is None:
            buf_start = p_start
            buf_end = p_end
            continue

        if (p_end - buf_start) > max_chars:
            out.append((buf_start, buf_end))
            overlap_from = max(buf_start, buf_end - overlap_chars)
            buf_start = overlap_from if overlap_from < p_start else p_start
            buf_end = p_end
        else:
            buf_end = p_end

    if buf_start is not None:
        out.append((buf_start, buf_end))

    return out


def _sentence_pack(
    body: str, start: int, end: int, target: int, overlap: int
) -> list[tuple[int, int]]:
    segment = body[start:end]
    split_points = [0]
    for m in _SENTENCE_SPLIT.finditer(segment):
        split_points.append(m.end())
    split_points.append(len(segment))

    out: list[tuple[int, int]] = []
    i = 0
    while i < len(split_points) - 1:
        j = i + 1
        while j < len(split_points) and (split_points[j] - split_points[i]) < target:
            j += 1
        j = min(j, len(split_points) - 1)
        out.append((start + split_points[i], start + split_points[j]))
        if j >= len(split_points) - 1:
            break
        back = split_points[j] - overlap
        next_i = i + 1
        for k in range(i + 1, j + 1):
            if split_points[k] <= back:
                next_i = k
        i = next_i
    return out


# --- metadata helpers --------------------------------------------------------


def _page_range(raw, global_start: int, global_end: int) -> tuple[int, int]:
    cursor = 0
    page_start = 0
    page_end = 0
    found_start = False
    for i, p in enumerate(raw.pages):
        end = cursor + len(p.text)
        if not found_start and cursor <= global_start <= end:
            page_start = i
            found_start = True
        if cursor <= global_end <= end:
            page_end = i
            break
        cursor = end + 1  # account for the \n page separator
    else:
        page_end = len(raw.pages) - 1
    return page_start, page_end


# --- Aho-Corasick / fallback entity indexing --------------------------------


def _index_entities_aho(
    enriched: EnrichedDocument, full_text: str
) -> list[tuple[int, int, Entity]]:
    entries = [(ent.raw, ent) for ent in enriched.entities if ent.raw]
    return _aho_scan(entries, full_text)


def _index_citations_aho(
    citations: tuple[Citation, ...], full_text: str
) -> list[tuple[int, int, Citation]]:
    entries = [(c.raw, c) for c in citations if c.raw]
    return _aho_scan(entries, full_text)


def _aho_scan(entries, full_text: str):
    """Multi-pattern substring scan. Aho-Corasick when available."""
    if not entries:
        return []
    try:
        import ahocorasick  # type: ignore

        A = ahocorasick.Automaton()
        for i, (needle, obj) in enumerate(entries):
            A.add_word(needle, (i, needle, obj))
        A.make_automaton()
        out = []
        for end_idx, (_, needle, obj) in A.iter(full_text):
            start_idx = end_idx - len(needle) + 1
            out.append((start_idx, end_idx + 1, obj))
        return out
    except ImportError:
        # Fallback: O(N·M) find loop. Fine for single-doc ingestion; swap at
        # scale by installing pyahocorasick.
        out = []
        for needle, obj in entries:
            start = 0
            while True:
                idx = full_text.find(needle, start)
                if idx == -1:
                    break
                out.append((idx, idx + len(needle), obj))
                start = idx + max(1, len(needle))
        return out


def _overlap_entities(
    indexed: list[tuple[int, int, Entity]], lo: int, hi: int
) -> list[Entity]:
    # "Any overlap" semantics: a citation/entity that straddles a chunk
    # boundary is attributed to BOTH chunks. Both are legitimate references
    # — strict containment would orphan it from both.
    return [e for (s, eo, e) in indexed if eo > lo and s < hi]


def _overlap_citations(
    indexed: list[tuple[int, int, Citation]], lo: int, hi: int
) -> list[Citation]:
    return [c for (s, eo, c) in indexed if eo > lo and s < hi]


# --- near-duplicate dedup ---------------------------------------------------


def _three_shingles(text: str) -> list[str]:
    """3-word shingles, lowercased, whitespace-normalized."""
    words = re.findall(r"\w+", text.lower())
    return [" ".join(words[i : i + 3]) for i in range(len(words) - 2)]


def _dedupe_near_duplicates(chunks: list[Chunk], threshold: float) -> list[Chunk]:
    """Drop any chunk whose 3-shingle Jaccard with a kept neighbor is >= threshold.

    When :mod:`datasketch` is not installed this is a no-op — preserves all
    chunks rather than silently skipping the step.
    """
    if not chunks:
        return chunks
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError:
        log.warning("datasketch_missing — skipping near-duplicate dedup")
        return chunks

    lsh = MinHashLSH(threshold=threshold, num_perm=64)
    hashes: dict[int, MinHash] = {}
    kept: list[Chunk] = []
    for i, c in enumerate(chunks):
        shingles = _three_shingles(c.text)
        if len(shingles) < 5:
            # Too short to meaningfully shingle; keep unconditionally.
            kept.append(c)
            continue
        m = MinHash(num_perm=64)
        for sh in shingles:
            m.update(sh.encode("utf-8"))
        matches = lsh.query(m)
        if matches:
            # Duplicate of a previously kept chunk — drop it.
            continue
        lsh.insert(str(i), m)
        hashes[i] = m
        kept.append(c)

    dropped = len(chunks) - len(kept)
    if dropped:
        log.info(
            "chunker_dedup_dropped",
            extra={"dropped": dropped, "kept": len(kept), "threshold": threshold},
        )
    return kept
