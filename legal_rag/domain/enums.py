"""Categorical types. StrEnum round-trips through JSON and LangGraph checkpointers."""

from __future__ import annotations

from enum import StrEnum


class DocumentType(StrEnum):
    PETITIONER_BRIEF = "petitioner_brief"
    RESPONDENT_BRIEF = "respondent_brief"
    AMICUS_FOR_PETITIONER = "amicus_for_petitioner"
    AMICUS_FOR_RESPONDENT = "amicus_for_respondent"
    REPLY_BRIEF = "reply_brief"
    SUPREME_COURT_OPINION = "supreme_court_opinion"
    APPELLATE_OPINION = "appellate_opinion"
    DISTRICT_COURT_OPINION = "district_court_opinion"
    SEC_COMPLAINT = "sec_complaint"
    CONTRACT = "contract"
    REGULATION = "regulation"
    OTHER = "other"


class PartyRole(StrEnum):
    PETITIONER = "petitioner"
    RESPONDENT = "respondent"
    AMICUS_FOR_PETITIONER = "amicus_for_petitioner"
    AMICUS_FOR_RESPONDENT = "amicus_for_respondent"
    COURT = "court"
    SEC = "sec"
    DEFENDANT = "defendant"
    UNKNOWN = "unknown"


class ChunkZone(StrEnum):
    BODY = "body"
    SYLLABUS = "syllabus"
    OPINION = "opinion"  # post-syllabus opinion-of-the-Court body
    FOOTNOTE = "footnote"
    APPENDIX = "appendix"
    SIGNATURE = "signature"
    QUESTION_PRESENTED = "question_presented"
    INTEREST = "interest"  # "Interest of the <party>" (typical amicus prologue)
    STATEMENT = "statement"
    ARGUMENT = "argument"
    CONCLUSION = "conclusion"
    PARAGRAPH = "paragraph"  # numbered complaint paragraph


class QueryKind(StrEnum):
    FACTUAL = "factual"
    DEFINITIONAL = "definitional"
    COMPARATIVE = "comparative"
    MULTI_HOP = "multi_hop"
    TEMPORAL = "temporal"
    AGGREGATIVE = "aggregative"
    UNANSWERABLE = "unanswerable"


class RetrievalStrategy(StrEnum):
    DENSE_ONLY = "dense_only"
    SPARSE_ONLY = "sparse_only"
    HYBRID = "hybrid"
    HYBRID_PARTY_SPLIT = "hybrid_party_split"
    HYBRID_PLUS_GRAPH = "hybrid_plus_graph"
    SANITY_PROBE = "sanity_probe"


class VerificationOutcome(StrEnum):
    GROUNDED = "grounded"
    UNGROUNDED = "ungrounded"
    UNANSWERABLE = "unanswerable"
