"""Parent/child chunker — small-to-big retrieval.

What it produces per section:

  * If the section body is short (≤ ``standalone_max_tokens``):
      one chunk with ``chunk_level=0``, ``parent_chunk_id=None``.
      That chunk is embedded directly and returned to the synthesizer.

  * Otherwise, a 2-level family:
      - One PARENT chunk (``chunk_level=0``) covering up to
        ``parent_target_tokens``. Multiple parents are emitted if the section
        is bigger. Parents are NOT embedded in Qdrant (children carry the
        dense vectors) — but they ARE stored in Postgres so the retriever
        can return them to the synthesizer.
      - N CHILD chunks (``chunk_level=1``), each ~``child_target_tokens``,
        that point at their parent via ``parent_chunk_id``. Only children
        are dense/sparse-indexed.

Complaint sections (zone=PARAGRAPH, title "Paragraphs ¶N-¶M") get a second
splitting pass: children are created at ``\\d+\\.`` boundaries so every
numbered paragraph becomes its own retrieval unit.

Entities and citations are attached to both parents and children (parents
get the union across children; children get their overlapping subset).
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
    Section,
)
from legal_rag.domain.models import Citation, compute_chunk_id

log = logging.getLogger(__name__)

_CHARS_PER_TOKEN = 4
_SKIP_TITLES = {"Table of Contents", "Table of Authorities"}
_FN_MARKER_RE = re.compile(r"\[fn\s*(\d{1,3})\s*:", re.IGNORECASE)
_PARA_SPLIT = re.compile(r"\n\s*\n+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
# Numbered paragraph marker at start-of-line: "12. The defendant ..."
_NUMBERED_PARA_RE = re.compile(r"(?m)^\s*(\d{1,3})\.\s")


class ParentChildChunker:
    """Produces a flat ``list[Chunk]`` containing parents AND children.

    Both are persisted to Postgres. Only children (``chunk_level=1``) plus
    standalone parents (no children) are embedded in Qdrant — see pipeline.
    """

    def chunk(self, enriched: EnrichedDocument) -> list[Chunk]:
        s = get_settings().ingestion
        parent_chars = s.parent_target_tokens * _CHARS_PER_TOKEN
        child_chars = s.child_target_tokens * _CHARS_PER_TOKEN
        child_overlap = s.child_overlap_tokens * _CHARS_PER_TOKEN
        standalone_max = s.standalone_max_tokens * _CHARS_PER_TOKEN

        seg = enriched.segmented
        raw = seg.raw
        text = raw.full_text
        metadata = raw.metadata

        # Global indexes for efficient overlap lookups.
        entities_in_range = _index_by_substring(
            [(e.raw, e) for e in enriched.entities if e.raw], text
        )
        citations_in_range = _index_by_substring(
            [(c.raw, c) for c in enriched.citations if c.raw], text
        )

        chunks: list[Chunk] = []
        for section in seg.sections:
            if section.title in _SKIP_TITLES:
                continue
            body = text[section.start_offset:section.end_offset]
            if not body.strip():
                continue

            # Decide: standalone (small section) or parent/child split.
            if len(body) <= standalone_max:
                chunks.extend(
                    self._emit_standalone(
                        section, raw, metadata, entities_in_range,
                        citations_in_range, s.schema_version,
                    )
                )
            else:
                chunks.extend(
                    self._emit_parent_child(
                        section, raw, metadata,
                        parent_chars=parent_chars,
                        child_chars=child_chars,
                        child_overlap=child_overlap,
                        entities_idx=entities_in_range,
                        citations_idx=citations_in_range,
                        schema_version=s.schema_version,
                    )
                )
        # Dedup only among CHILDREN — parents are structural and shouldn't be
        # dropped even if their first child overlaps with a neighbour's child.
        return _dedupe_children(chunks, threshold=s.dedup_jaccard_threshold)

    # ---------- emitters --------------------------------------------------

    def _emit_standalone(
        self,
        section: Section,
        raw,
        metadata,
        entities_idx,
        citations_idx,
        schema_version: int,
    ) -> list[Chunk]:
        """Short section → single chunk, level 0, no parent."""
        text = raw.full_text
        gs, ge = section.start_offset, section.end_offset
        body = text[gs:ge].strip()
        if not body:
            return []
        return [
            _build_chunk(
                raw=raw,
                metadata=metadata,
                section=section,
                global_start=gs,
                global_end=ge,
                text=body,
                chunk_level=0,
                parent_chunk_id=None,
                entities_idx=entities_idx,
                citations_idx=citations_idx,
                schema_version=schema_version,
            )
        ]

    def _emit_parent_child(
        self,
        section: Section,
        raw,
        metadata,
        *,
        parent_chars: int,
        child_chars: int,
        child_overlap: int,
        entities_idx,
        citations_idx,
        schema_version: int,
    ) -> list[Chunk]:
        """Long section → 1+ parents, each with N children."""
        text = raw.full_text
        # Slice the section body into parent-sized windows.
        parent_spans = _slice_by_paragraph(
            text, section.start_offset, section.end_offset, parent_chars
        )
        out: list[Chunk] = []
        for p_start, p_end in parent_spans:
            parent_text = text[p_start:p_end].strip()
            if not parent_text:
                continue
            parent_chunk = _build_chunk(
                raw=raw,
                metadata=metadata,
                section=section,
                global_start=p_start,
                global_end=p_end,
                text=parent_text,
                chunk_level=0,
                parent_chunk_id=None,
                entities_idx=entities_idx,
                citations_idx=citations_idx,
                schema_version=schema_version,
            )
            out.append(parent_chunk)

            # Generate children within this parent.
            child_spans = self._child_spans(
                text, p_start, p_end,
                target_chars=child_chars,
                overlap_chars=child_overlap,
                is_numbered_para_section=(section.zone == ChunkZone.PARAGRAPH),
            )
            for c_start, c_end in child_spans:
                c_text = text[c_start:c_end].strip()
                if not c_text:
                    continue
                child = _build_chunk(
                    raw=raw,
                    metadata=metadata,
                    section=section,
                    global_start=c_start,
                    global_end=c_end,
                    text=c_text,
                    chunk_level=1,
                    parent_chunk_id=parent_chunk.chunk_id,
                    entities_idx=entities_idx,
                    citations_idx=citations_idx,
                    schema_version=schema_version,
                )
                out.append(child)
        return out

    # ---------- child-span strategy --------------------------------------

    def _child_spans(
        self,
        text: str,
        parent_start: int,
        parent_end: int,
        *,
        target_chars: int,
        overlap_chars: int,
        is_numbered_para_section: bool,
    ) -> list[tuple[int, int]]:
        """Return child spans as absolute offsets into ``text``.

        For numbered-paragraph sections (complaints) we split strictly at the
        ``\\d+\\.`` markers so every ¶ is its own retrieval unit. Otherwise we
        use paragraph-first packing identical to v1.
        """
        if is_numbered_para_section:
            return _split_by_numbered_paragraph(text, parent_start, parent_end)
        # Generic text: paragraph-first packing.
        local_spans = _slice_by_paragraph_with_overlap(
            text, parent_start, parent_end,
            target_chars=target_chars, overlap_chars=overlap_chars,
        )
        return local_spans


# --- span utilities ---------------------------------------------------------


def _slice_by_paragraph(
    text: str, start: int, end: int, target_chars: int
) -> list[tuple[int, int]]:
    """Pack paragraphs up to ``target_chars`` — no overlap (parent boundaries)."""
    body = text[start:end]
    if not body.strip():
        return []
    paragraphs = _paragraphs(body)
    if not paragraphs:
        return [(start, end)]

    out: list[tuple[int, int]] = []
    buf_start: int | None = None
    buf_end = 0
    for p_start, p_end in paragraphs:
        p_len = p_end - p_start
        if p_len >= target_chars * 1.5:
            # Paragraph itself exceeds target — emit previous buffer, then
            # emit this paragraph as its own parent (will be further split
            # into children by sentence packing).
            if buf_start is not None:
                out.append((start + buf_start, start + buf_end))
                buf_start = None
            out.append((start + p_start, start + p_end))
            continue
        if buf_start is None:
            buf_start, buf_end = p_start, p_end
            continue
        if (p_end - buf_start) > target_chars:
            out.append((start + buf_start, start + buf_end))
            buf_start, buf_end = p_start, p_end
        else:
            buf_end = p_end
    if buf_start is not None:
        out.append((start + buf_start, start + buf_end))
    return out


def _slice_by_paragraph_with_overlap(
    text: str, start: int, end: int, *, target_chars: int, overlap_chars: int
) -> list[tuple[int, int]]:
    """Paragraph-first packing, with overlap between consecutive windows."""
    body = text[start:end]
    if not body.strip():
        return []
    paragraphs = _paragraphs(body)
    if not paragraphs:
        return [(start, end)]

    max_chars = int(target_chars * 1.5)
    out: list[tuple[int, int]] = []
    buf_start: int | None = None
    buf_end = 0
    for p_start, p_end in paragraphs:
        p_len = p_end - p_start
        if p_len > max_chars:
            if buf_start is not None:
                out.append((buf_start, buf_end))
                buf_start = None
            # Fall to sentence packing for oversized paragraphs.
            out.extend(_sentence_pack(body, p_start, p_end, target_chars, overlap_chars))
            continue
        if buf_start is None:
            buf_start, buf_end = p_start, p_end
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
    # Translate local spans back to absolute offsets.
    return [(start + a, start + b) for a, b in out]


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


def _paragraphs(body: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    cursor = 0
    for m in _PARA_SPLIT.finditer(body):
        if m.start() > cursor:
            out.append((cursor, m.start()))
        cursor = m.end()
    if cursor < len(body):
        out.append((cursor, len(body)))
    return out


def _split_by_numbered_paragraph(
    text: str, parent_start: int, parent_end: int,
) -> list[tuple[int, int]]:
    """Split a complaint parent into per-numbered-paragraph children.

    Uses the global ``_NUMBERED_PARA_RE`` anchored at start-of-line. Returns
    ABSOLUTE offsets into ``text``. If no numbered markers are found, falls
    back to a single span covering the parent.
    """
    body = text[parent_start:parent_end]
    matches = list(_NUMBERED_PARA_RE.finditer(body))
    if not matches:
        return [(parent_start, parent_end)]
    out: list[tuple[int, int]] = []
    for i, m in enumerate(matches):
        start = parent_start + m.start()
        end = parent_start + (matches[i + 1].start() if i + 1 < len(matches) else len(body))
        if end > start:
            out.append((start, end))
    return out


# --- chunk construction ------------------------------------------------------


def _build_chunk(
    *,
    raw,
    metadata,
    section: Section,
    global_start: int,
    global_end: int,
    text: str,
    chunk_level: int,
    parent_chunk_id: str | None,
    entities_idx,
    citations_idx,
    schema_version: int,
) -> Chunk:
    """Construct a Chunk with its metadata and structural fields populated."""
    page_start, page_end = _page_range(raw, global_start, global_end)
    ents = _overlap_entries(entities_idx, global_start, global_end)
    cits = _overlap_entries(citations_idx, global_start, global_end)
    fn_nums = sorted({int(m.group(1)) for m in _FN_MARKER_RE.finditer(text)})
    # Use global_start + level in the hash so parents and children with the
    # same offset get distinct chunk_ids. We include chunk_level by encoding
    # it into the section_path tuple at hash time.
    level_path = section.path + (f"L{chunk_level}",)
    chunk_id = compute_chunk_id(raw.doc_id, level_path, global_start)
    return Chunk(
        chunk_id=chunk_id,
        doc_id=raw.doc_id,
        text=text,
        embed_text="",  # composed later by the pipeline (SAC + context + text)
        section_path=section.path,
        zone=section.zone,
        page_start=page_start,
        page_end=page_end,
        start_offset=global_start,
        end_offset=global_end,
        token_count=max(1, len(text) // _CHARS_PER_TOKEN),
        is_syllabus=(section.zone == ChunkZone.SYLLABUS),
        has_footnote=bool(fn_nums),
        footnote_numbers=tuple(fn_nums),
        entities=tuple(ents),
        citations=tuple(cits),
        metadata=metadata,
        schema_version=schema_version,
        parent_chunk_id=parent_chunk_id,
        chunk_level=chunk_level,
        is_proposition=False,
    )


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
        cursor = end + 1  # \n page separator
    else:
        page_end = len(raw.pages) - 1
    return page_start, page_end


# --- substring indexing (simple; Aho-Corasick would be faster at scale) ----


def _index_by_substring(
    entries: list[tuple[str, object]], full_text: str
) -> list[tuple[int, int, object]]:
    out: list[tuple[int, int, object]] = []
    for needle, obj in entries:
        if not needle:
            continue
        start = 0
        while True:
            idx = full_text.find(needle, start)
            if idx == -1:
                break
            out.append((idx, idx + len(needle), obj))
            start = idx + max(1, len(needle))
    return out


def _overlap_entries(indexed, lo: int, hi: int):
    return [obj for (s, e, obj) in indexed if e > lo and s < hi]


# --- dedup -----------------------------------------------------------------


def _dedupe_children(chunks: list[Chunk], threshold: float) -> list[Chunk]:
    """Drop near-duplicate CHILD chunks; never drop parents."""
    if not chunks:
        return chunks
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError:
        log.warning("datasketch_missing — skipping child-dedup")
        return chunks

    parents = [c for c in chunks if c.chunk_level == 0]
    children = [c for c in chunks if c.chunk_level == 1]
    if not children:
        return chunks

    lsh = MinHashLSH(threshold=threshold, num_perm=64)
    kept_children: list[Chunk] = []
    for i, c in enumerate(children):
        shingles = _three_shingles(c.text)
        if len(shingles) < 5:
            kept_children.append(c)
            continue
        m = MinHash(num_perm=64)
        for sh in shingles:
            m.update(sh.encode("utf-8"))
        if lsh.query(m):
            continue
        lsh.insert(str(i), m)
        kept_children.append(c)

    dropped = len(children) - len(kept_children)
    if dropped:
        log.info(
            "chunker_dedup_dropped",
            extra={"dropped": dropped, "kept_children": len(kept_children)},
        )
    # Preserve original order: parents and children interleaved by offset.
    kept = set(id(c) for c in parents) | set(id(c) for c in kept_children)
    return [c for c in chunks if id(c) in kept]


def _three_shingles(text: str) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    return [" ".join(words[i:i + 3]) for i in range(len(words) - 2)]
