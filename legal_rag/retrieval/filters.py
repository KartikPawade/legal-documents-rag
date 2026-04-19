"""Translate :class:`RetrievalFilters` into a Qdrant Filter object.

Push-down only: all filtering is done inside the vector index. Post-filter
retrieval destroys recall.
"""

from __future__ import annotations

from legal_rag.domain.models import RetrievalFilters


def to_qdrant_filter(f: RetrievalFilters | None):
    if f is None:
        return None
    from qdrant_client.http import models as rest

    must = []
    should = []

    if f.doc_types:
        should.extend(
            rest.FieldCondition(key="doc_type", match=rest.MatchValue(value=dt.value))
            for dt in f.doc_types
        )
    if f.party_roles:
        should.extend(
            rest.FieldCondition(key="party_role", match=rest.MatchValue(value=pr.value))
            for pr in f.party_roles
        )
    if f.case_names:
        should.extend(
            rest.FieldCondition(key="case_name", match=rest.MatchValue(value=cn))
            for cn in f.case_names
        )
    if f.case_numbers:
        should.extend(
            rest.FieldCondition(key="case_number", match=rest.MatchValue(value=cn))
            for cn in f.case_numbers
        )
    if f.zones:
        should.extend(
            rest.FieldCondition(key="zone", match=rest.MatchValue(value=z.value))
            for z in f.zones
        )
    if f.is_syllabus is not None:
        must.append(rest.FieldCondition(key="is_syllabus", match=rest.MatchValue(value=f.is_syllabus)))

    if f.section_path_prefix:
        prefix_joined = "/".join(f.section_path_prefix)
        # MatchText does tokenised text matching. We use MatchValue against
        # the keyword-indexed ``section_path_joined`` for exact prefix match
        # OR-joined with the exact parent section name via MatchAny — both
        # forms are needed because planner hints may be a top-level title
        # ("Argument") or a full prefix ("Argument/B/3").
        should.append(
            rest.FieldCondition(
                key="section_path_joined",
                match=rest.MatchText(text=prefix_joined),
            )
        )

    if not must and not should:
        return None
    return rest.Filter(must=must or None, should=should or None)
