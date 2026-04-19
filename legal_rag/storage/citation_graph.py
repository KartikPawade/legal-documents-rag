"""In-process citation graph (NetworkX).

Same protocol as a future Neo4j-backed graph: swapping is a wiring change, not
an agent-code change. Nodes are docs (``doc_id`` intra-corpus or
``external:<slug>``); edges carry ``raw`` citation text and the source chunk_id.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import networkx as nx

from legal_rag.domain import Citation, Document


class InMemoryCitationGraph:
    def __init__(self) -> None:
        self._g: nx.MultiDiGraph = nx.MultiDiGraph()

    # --- writes ---

    def ingest(self, doc: Document, citations: Iterable[Citation]) -> None:
        """Add a document node + one outgoing edge per resolved citation."""
        self._g.add_node(
            doc.doc_id,
            kind="document",
            case_name=doc.metadata.case_name,
            doc_type=doc.metadata.doc_type.value,
            party_role=doc.metadata.party_role.value,
        )
        for c in citations:
            target = c.resolved_id or f"external:{_slug(c.canonical or c.raw)}"
            if target not in self._g:
                self._g.add_node(target, kind="external", canonical=c.canonical)
            self._g.add_edge(
                doc.doc_id,
                target,
                raw=c.raw,
                canonical=c.canonical,
                source_chunk_id=c.source_chunk_id,
            )

    def link_doc_to_doc(self, src: str, dst: str, **attrs: Any) -> None:
        self._g.add_edge(src, dst, **attrs)

    async def hydrate_from_postgres(self, postgres) -> int:
        """Rebuild the graph from the persisted document + chunk data.

        The graph is in-process state; it is populated during ingestion but
        otherwise empty on service restart. This helper rebuilds the edge
        set from the ``citations`` JSONB column on chunks.

        Returns the number of edges added.
        """
        from sqlalchemy import text

        async with postgres._engine.connect() as conn:
            docs = (await conn.execute(text(
                "SELECT doc_id, doc_type, party_role, case_name FROM documents"
            ))).fetchall()
            for d in docs:
                self._g.add_node(
                    d[0],
                    kind="document",
                    doc_type=d[1],
                    party_role=d[2],
                    case_name=d[3],
                )
            rows = (await conn.execute(text(
                "SELECT chunk_id, doc_id, citations FROM chunks "
                "WHERE jsonb_array_length(citations) > 0"
            ))).fetchall()

        import re as _re

        def _slug(s: str) -> str:
            return _re.sub(r"[^a-z0-9]+", "-", (s or "").lower()).strip("-")[:80]

        edges_added = 0
        for chunk_id, doc_id, cits in rows:
            for c in cits or []:
                target = c.get("resolved_id") or (
                    f"external:{_slug(c.get('canonical') or c.get('raw') or '')}"
                )
                if target not in self._g:
                    self._g.add_node(
                        target, kind="external", canonical=c.get("canonical")
                    )
                self._g.add_edge(
                    doc_id, target,
                    raw=c.get("raw"),
                    canonical=c.get("canonical"),
                    source_chunk_id=chunk_id,
                )
                edges_added += 1
        return edges_added

    # --- reads ---

    def neighbors(self, doc_id: str, direction: str = "out") -> list[str]:
        if doc_id not in self._g:
            return []
        if direction == "out":
            return list(self._g.successors(doc_id))
        if direction == "in":
            return list(self._g.predecessors(doc_id))
        if direction == "both":
            return list(set(self._g.successors(doc_id)) | set(self._g.predecessors(doc_id)))
        raise ValueError(f"direction must be out|in|both, got {direction!r}")

    def edges(self, doc_id: str) -> list[dict[str, Any]]:
        if doc_id not in self._g:
            return []
        out: list[dict[str, Any]] = []
        for _, dst, data in self._g.out_edges(doc_id, data=True):
            out.append({"target": dst, **data})
        return out

    def documents_citing(self, target_doc_id: str) -> list[str]:
        if target_doc_id not in self._g:
            return []
        return list(self._g.predecessors(target_doc_id))

    def common_citations(self, doc_ids: list[str]) -> list[str]:
        """Return nodes cited by every doc in ``doc_ids`` (for aggregative queries)."""
        if not doc_ids:
            return []
        sets = [set(self._g.successors(d)) for d in doc_ids if d in self._g]
        if not sets:
            return []
        result = set.intersection(*sets)
        return sorted(result)

    def expand(self, seed_doc_ids: list[str], depth: int = 2) -> list[str]:
        """Return all nodes reachable from ``seed_doc_ids`` within ``depth``
        edges (out-direction), plus predecessors (docs citing the seeds).

        Used by the multi-hop / aggregative retrieval path: "start from the
        documents the question anchors on, walk the citation graph, and
        bring back every connected document" — surfaces chunks dense
        retrieval can't find because the connection is structural, not
        semantic.
        """
        if not seed_doc_ids:
            return []
        frontier = {d for d in seed_doc_ids if d in self._g}
        visited: set[str] = set(frontier)
        for _ in range(max(0, depth)):
            next_frontier: set[str] = set()
            for node in frontier:
                for succ in self._g.successors(node):
                    if succ not in visited:
                        visited.add(succ)
                        next_frontier.add(succ)
                for pred in self._g.predecessors(node):
                    if pred not in visited:
                        visited.add(pred)
                        next_frontier.add(pred)
            frontier = next_frontier
            if not frontier:
                break
        # Drop the seeds themselves and keep intra-corpus nodes plus externals.
        return sorted(visited - set(seed_doc_ids))


def _slug(text: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:80]
