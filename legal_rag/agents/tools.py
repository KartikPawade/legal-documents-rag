"""Thin LangChain tools over the retrieval layer and citation graph.

Tools read runtime context from ``config["configurable"]`` — not module-level
globals — so concurrent requests don't step on each other and tests can inject
fakes. Every tool is async, and every tool returns JSON-serialisable data
(dicts, not Pydantic models) so LangGraph checkpointers round-trip cleanly.
"""

from __future__ import annotations

from typing import Annotated, Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from legal_rag.domain import PartyRole
from legal_rag.domain.models import RetrievalFilters


def _deps(config: RunnableConfig) -> dict[str, Any]:
    cfg = (config or {}).get("configurable", {}) or {}
    deps = cfg.get("deps")
    if deps is None:
        raise RuntimeError("tools called without 'deps' in config['configurable']")
    return deps


def _collector(config: RunnableConfig) -> list | None:
    """Optional mutable list for the planner to aggregate RetrievedChunk objects.

    When the DeepAgent planner runs, it places a list in
    ``config["configurable"]["evidence_collector"]``; retrieval tools append
    their hits there so the planner node can drain it into graph state without
    parsing the agent's message history.
    """
    cfg = (config or {}).get("configurable", {}) or {}
    return cfg.get("evidence_collector")


def _rc_to_dict(rc) -> dict[str, Any]:
    return {
        "chunk_id": rc.chunk.chunk_id,
        "doc_id": rc.chunk.doc_id,
        "text": rc.chunk.text,
        "section_path": list(rc.chunk.section_path),
        "zone": rc.chunk.zone.value,
        "page_start": rc.chunk.page_start,
        "page_end": rc.chunk.page_end,
        "is_syllabus": rc.chunk.is_syllabus,
        "score": rc.score,
        "dense_score": rc.dense_score,
        "sparse_score": rc.sparse_score,
        "rerank_score": rc.rerank_score,
        "metadata": {
            "case_name": rc.chunk.metadata.case_name,
            "case_number": rc.chunk.metadata.case_number,
            "doc_type": rc.chunk.metadata.doc_type.value,
            "party_role": rc.chunk.metadata.party_role.value,
            "court": rc.chunk.metadata.court,
            "title": rc.chunk.metadata.title,
        },
        "citations": [
            {"raw": c.raw, "canonical": c.canonical, "resolved_id": c.resolved_id}
            for c in rc.chunk.citations
        ],
    }


def build_tools() -> list:
    @tool
    async def hybrid_search(
        query: Annotated[str, "Natural-language query"],
        top_k: Annotated[int, "How many final chunks to return"] = 8,
        config: RunnableConfig | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid dense+sparse retrieval with rerank. No filters applied."""
        deps = _deps(config)
        retriever = deps["retriever"]
        chunks = await retriever.retrieve_hybrid(query, RetrievalFilters(), top_k)
        sink = _collector(config)
        if sink is not None:
            sink.extend(chunks)
        return [_rc_to_dict(rc) for rc in chunks]

    @tool
    async def filtered_search(
        query: Annotated[str, "Natural-language query"],
        party_role: Annotated[
            str | None,
            "One of: petitioner, respondent, amicus_for_petitioner, amicus_for_respondent, court, sec",
        ] = None,
        case_name: Annotated[str | None, "e.g., 'Facebook v. Amalgamated Bank'"] = None,
        is_syllabus: Annotated[bool | None, "True restricts to opinion syllabus"] = None,
        section_path_prefix: Annotated[
            str | None,
            "Slash-joined section path prefix (e.g. 'Argument/B' or "
            "'Argument/B/3') — restricts retrieval to that sub-tree. Only set "
            "when the question targets a specific argument/sub-section.",
        ] = None,
        top_k: int = 6,
        config: RunnableConfig | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid retrieval with metadata push-down filters (party, case, syllabus, section_path)."""
        deps = _deps(config)
        retriever = deps["retriever"]
        party_tuple = (PartyRole(party_role),) if party_role else None
        cases = (case_name,) if case_name else None
        section_tuple = (
            tuple(section_path_prefix.split("/")) if section_path_prefix else None
        )
        filters = RetrievalFilters(
            party_roles=party_tuple,
            case_names=cases,
            is_syllabus=is_syllabus,
            section_path_prefix=section_tuple,
        )
        chunks = await retriever.retrieve_hybrid(query, filters, top_k)
        sink = _collector(config)
        if sink is not None:
            sink.extend(chunks)
        return [_rc_to_dict(rc) for rc in chunks]

    @tool
    async def get_citations_from_chunk(
        chunk_id: Annotated[str, "chunk_id returned by a retrieval tool"],
        config: RunnableConfig | None = None,
    ) -> list[dict[str, Any]]:
        """Return the resolved citations found in a retrieved chunk."""
        deps = _deps(config)
        pg = deps["postgres"]
        # Minimal query — payload is already in Qdrant but Postgres is authoritative.
        from sqlalchemy import text
        async with pg._engine.connect() as conn:
            row = (await conn.execute(
                text("SELECT citations FROM chunks WHERE chunk_id = :c"),
                {"c": chunk_id},
            )).first()
        if row is None or row[0] is None:
            return []
        return list(row[0])

    @tool
    async def get_document_neighbors(
        doc_id: Annotated[str, "Source doc_id"],
        direction: Annotated[str, "out | in | both"] = "out",
        config: RunnableConfig | None = None,
    ) -> list[str]:
        """Neighbors in the citation graph."""
        deps = _deps(config)
        graph = deps["graph"]
        return graph.neighbors(doc_id, direction=direction)

    return [
        hybrid_search,
        filtered_search,
        get_citations_from_chunk,
        get_document_neighbors,
    ]
