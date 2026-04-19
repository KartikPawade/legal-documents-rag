"""Anthropic-style contextual retrieval — LLM-generated chunk context.

For each chunk we ask a small LLM: *In one or two sentences, how does this
chunk fit into the whole document?* The response is prepended to the chunk's
``embed_text`` (never to ``chunk.text``). Anthropic's published numbers:

  * Standalone (raw chunk embed):            baseline
  * + contextual prefix:                     ~35% fewer retrieval failures
  * + contextual prefix + BM25:              ~49% fewer
  * + contextual prefix + BM25 + rerank:     ~67% fewer

Our system already has BM42 + Cohere reranker → the full stack compounds.

Design notes:
  * We only generate context for CHILDREN (``chunk_level == 1``) and
    standalone-parent chunks. Parents with children are not embedded, so
    their context would be wasted tokens.
  * We run with a concurrency cap to stay under provider rate limits.
  * Failure on any single chunk falls back to an empty context — the chunk
    will still embed, just without the Anthropic boost.
"""

from __future__ import annotations

import asyncio
import logging

from legal_rag.domain import Chunk, DocumentMetadata
from legal_rag.llm import get_chat_model, has_llm_credentials

log = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are helping to build a legal retrieval system. For the chunk below, "
    "write ONE short sentence (≤150 characters) that describes (a) which "
    "section / argument the chunk is from and (b) the specific legal point, "
    "claim, or fact the chunk addresses. Write ONLY the sentence — no prefix, "
    "no quotation marks, no bullets. This context will be prepended to the "
    "chunk before embedding."
)

_MAX_CHUNK_CHARS = 3000  # truncate over-long chunks to keep the call cheap
_CONCURRENCY = 6


async def generate_contexts(
    chunks: list[Chunk],
    doc_metadata: DocumentMetadata,
) -> dict[str, str]:
    """Return ``{chunk_id: context_sentence}`` for chunks that need context.

    Chunks that don't need context (parents with children, missing credentials)
    get an empty string. Caller composes embed_text with doc_summary + context.
    """
    out: dict[str, str] = {}

    if not has_llm_credentials():
        log.info("contextual_retrieval_skipped: no_llm_credentials")
        return out

    # Which chunks need context? Only those that will be embedded.
    needs = [
        c for c in chunks
        if c.chunk_level == 1 or _is_standalone_parent(c, chunks)
    ]
    if not needs:
        return out

    sem = asyncio.Semaphore(_CONCURRENCY)

    async def _one(chunk: Chunk) -> tuple[str, str]:
        async with sem:
            try:
                ctx = await _generate_one(chunk, doc_metadata)
                return chunk.chunk_id, ctx
            except Exception as exc:  # noqa: BLE001
                log.warning(
                    "contextual_generate_failed",
                    extra={"chunk_id": chunk.chunk_id, "err": str(exc)},
                )
                return chunk.chunk_id, ""

    results = await asyncio.gather(*(_one(c) for c in needs))
    for cid, ctx in results:
        if ctx:
            out[cid] = ctx
    log.info(
        "contextual_retrieval_done",
        extra={"generated": len(out), "requested": len(needs)},
    )
    return out


async def _generate_one(chunk: Chunk, md: DocumentMetadata) -> str:
    model = get_chat_model("guardrail")
    body = chunk.text[:_MAX_CHUNK_CHARS]
    section = "/".join(chunk.section_path) or "?"
    user = (
        f"{_SYSTEM_PROMPT}\n\n"
        f"Document: {md.case_name or md.title or md.source_path or '?'}\n"
        f"Doc type: {md.doc_type.value}\n"
        f"Section: {section}\n\n"
        f"Chunk:\n{body}"
    )
    result = await model.ainvoke(user)
    text = (getattr(result, "content", None) or str(result)).strip()
    # Strip any leading "Context:" or quotes the model may emit.
    text = text.strip("\"'` ").removeprefix("Context:").strip()
    text = " ".join(text.split())
    if len(text) > 200:
        text = text[:197].rsplit(" ", 1)[0] + "…"
    return text


def _is_standalone_parent(chunk: Chunk, all_chunks: list[Chunk]) -> bool:
    """A parent is standalone when no child points at it."""
    if chunk.chunk_level != 0:
        return False
    # Any child with parent_chunk_id == this.chunk_id means this parent is
    # being dense-searched via its children, not directly.
    return not any(
        c.chunk_level == 1 and c.parent_chunk_id == chunk.chunk_id
        for c in all_chunks
    )
