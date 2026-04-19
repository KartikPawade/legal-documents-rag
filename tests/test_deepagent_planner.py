"""DeepAgent planner integration test.

Runs the graph with ``enable_deepagent_planner=True`` against a fake
retriever and a real OpenAI planner model. Skipped when no LLM key is
configured so CI stays offline-safe.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import pytest

from legal_rag.domain import (
    ChunkZone,
    DocumentMetadata,
    DocumentType,
    PartyRole,
    RetrievedChunk,
)
from legal_rag.domain.models import Chunk

def _has_llm_key() -> bool:
    # Cover both env-var and .env-loaded settings.
    if os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY"):
        return True
    try:
        from legal_rag.config import get_settings
        s = get_settings()
        return bool(s.openai_api_key or s.anthropic_api_key)
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_llm_key(), reason="no LLM key configured")


@dataclass
class _FakeRetriever:
    canned: list[RetrievedChunk]

    async def retrieve(self, query, plan):  # noqa: ANN001
        return self.canned

    async def retrieve_hybrid(self, query, filters, top_k):  # noqa: ANN001
        return self.canned[: max(top_k, 1)]


@dataclass
class _FakeGraph:
    def neighbors(self, doc_id, direction="out"):  # noqa: ANN001
        return []


def _mk_retrieved(chunk_id: str, text: str) -> RetrievedChunk:
    md = DocumentMetadata(
        title="Petitioner Brief",
        doc_type=DocumentType.PETITIONER_BRIEF,
        party_role=PartyRole.PETITIONER,
        case_name="Test v. Case",
        mime_type="application/pdf",
    )
    chunk = Chunk(
        chunk_id=chunk_id,
        doc_id="d" * 32,
        text=text,
        section_path=("Argument",),
        zone=ChunkZone.ARGUMENT,
        page_start=0,
        page_end=0,
        start_offset=0,
        end_offset=len(text),
        token_count=max(1, len(text) // 4),
        metadata=md,
        schema_version=1,
    )
    return RetrievedChunk(chunk=chunk, score=0.9, dense_score=0.9)


@pytest.mark.asyncio
async def test_deepagent_path_gathers_evidence(monkeypatch) -> None:
    monkeypatch.setenv("LEGAL_RAG__AGENT__ENABLE_DEEPAGENT_PLANNER", "true")
    # Reset cached settings so the new env var takes effect.
    from legal_rag.config import get_settings
    get_settings.cache_clear()

    from legal_rag.orchestration import build_graph
    runtime = build_graph()

    retrieved = [
        _mk_retrieved("aa" * 8, "Petitioner argued that the disclosure was adequate."),
        _mk_retrieved("bb" * 8, "The brief states that risk factors are forward-looking."),
    ]
    deps = {"retriever": _FakeRetriever(retrieved), "graph": _FakeGraph()}

    final = await runtime.ainvoke(
        {"question": "What did the petitioner argue in the brief?"},
        config={"configurable": {"deps": deps, "thread_id": "deepagent-test"}},
    )
    evidence = final.get("evidence") or []
    # DeepAgent may or may not retrieve depending on its decisions — but our
    # fallback to the router dispatcher guarantees non-empty evidence for a
    # valid question.
    assert len(evidence) >= 1, "evidence pool should not be empty"
    synth = final.get("synth")
    assert synth is not None
    # Either a grounded answer OR a refusal — both are valid terminal states.
    assert synth.refusal or len(synth.claims) >= 1
