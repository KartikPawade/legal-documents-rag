"""Stage-1 triage. Reads the first ~3KB and classifies the document.

Runs BEFORE expensive operations (full parse, embed, index) so misclassified
documents fail fast. Uses Claude Haiku via structured output; falls back to
regex heuristics if the LLM is unavailable.
"""

from __future__ import annotations

import logging
import re
from datetime import date

from pydantic import BaseModel, Field

from legal_rag.domain import DocumentMetadata, DocumentType, PartyRole, RawDocument
from legal_rag.llm import get_chat_model, has_llm_credentials

log = logging.getLogger(__name__)


class _TriageResult(BaseModel):
    doc_type: DocumentType = DocumentType.OTHER
    party_role: PartyRole = PartyRole.UNKNOWN
    case_name: str | None = None
    case_number: str | None = None
    court: str | None = None
    filing_date: date | None = None
    jurisdiction: str | None = None
    title: str | None = None
    reasoning: str = Field(default="")


_TRIAGE_PROMPT = """You are classifying a legal document from its first few pages.

Return STRUCTURED output. Determine:
- doc_type: one of: {doc_types}
- party_role: one of: {party_roles}
- case_name, case_number, court, filing_date (ISO YYYY-MM-DD), jurisdiction, title

Be conservative. If you are not sure of a field, leave it null.

Critical distinctions:
- A "petitioner brief" argues the appellant/petitioner's side.
- A "respondent brief" argues the opposing side.
- An "amicus" brief is filed by a non-party; identify which side it supports.

Document preview:
\"\"\"
{preview}
\"\"\"
"""


async def triage(raw: RawDocument) -> DocumentMetadata:
    """Return a filled :class:`DocumentMetadata`.

    LLM-first with a cheap regex fallback so ingestion still works in CI
    without API keys.
    """
    preview = _preview(raw)

    llm_result: _TriageResult | None = None
    if has_llm_credentials():
        try:
            llm_result = await _llm_triage(preview)
        except Exception as exc:  # noqa: BLE001
            log.warning("triage_llm_failed", extra={"error": str(exc)})

    heuristic = _regex_triage(preview)

    # Anti-hallucination: if the LLM proposes a case_name and it isn't
    # reflected in the preview text, replace with the heuristic value (or
    # None) before merging.
    if llm_result is not None and llm_result.case_name and heuristic.case_name:
        if not _case_name_in_preview(llm_result.case_name, preview):
            log.info(
                "triage_llm_case_name_unverifiable",
                extra={"llm": llm_result.case_name, "heuristic": heuristic.case_name},
            )
            llm_result = llm_result.model_copy(update={"case_name": None})

    merged = _merge(heuristic, llm_result)

    return raw.metadata.model_copy(
        update={
            "title": merged.title or raw.metadata.title,
            "doc_type": merged.doc_type,
            "party_role": merged.party_role,
            "case_name": merged.case_name,
            "case_number": merged.case_number,
            "court": merged.court,
            "filing_date": merged.filing_date,
            "jurisdiction": merged.jurisdiction,
        }
    )


def _preview(raw: RawDocument) -> str:
    head = raw.full_text[:4000]
    return head


async def _llm_triage(preview: str) -> _TriageResult:
    model = get_chat_model("guardrail")
    prompt = _TRIAGE_PROMPT.format(
        doc_types=", ".join(d.value for d in DocumentType),
        party_roles=", ".join(p.value for p in PartyRole),
        preview=preview,
    )
    result = await model.with_structured_output(_TriageResult).ainvoke(prompt)
    if isinstance(result, _TriageResult):
        return result
    return _TriageResult.model_validate(result)


# --- regex fallback ---

_AMICUS_RE = re.compile(r"brief\s+.*amicus\s+curiae", re.IGNORECASE | re.DOTALL)
_PETITIONER_RE = re.compile(r"BRIEF FOR (THE )?PETITIONER", re.IGNORECASE)
_RESPONDENT_RE = re.compile(r"BRIEF FOR (THE )?RESPONDENT", re.IGNORECASE)
_OPINION_HEADER = re.compile(r"SUPREME COURT OF THE UNITED STATES|Circuit", re.IGNORECASE)
_COMPLAINT_HEADER = re.compile(
    r"SECURITIES AND EXCHANGE COMMISSION|COMPLAINT FOR", re.IGNORECASE
)
_NO_RE = re.compile(r"\bNo\.\s*([\w-]+)")
# Terminate at the first number, "ET AL.", or "No." token — not at the first
# comma. Older pattern captured "MOAB PARTNERS" instead of
# "MOAB PARTNERS, L. P." because L. P. sits after a comma.
_V_RE = re.compile(
    r"\b([A-Z][A-Za-z\-\.\&\, ]+?)\s+v\.\s+"
    r"([A-Z][A-Za-z\-\.\&\, ]+?)"
    r"(?=\s+(?:\d|ET AL\.|ETAL\.|No\.|Petitioner|Respondent)|\n)"
)


def _regex_triage(text: str) -> _TriageResult:
    doc_type = DocumentType.OTHER
    party_role = PartyRole.UNKNOWN

    if _AMICUS_RE.search(text):
        if re.search(r"supporting (petitioner|petitioners)", text, re.IGNORECASE):
            doc_type = DocumentType.AMICUS_FOR_PETITIONER
            party_role = PartyRole.AMICUS_FOR_PETITIONER
        elif re.search(r"supporting (respondent|respondents)", text, re.IGNORECASE):
            doc_type = DocumentType.AMICUS_FOR_RESPONDENT
            party_role = PartyRole.AMICUS_FOR_RESPONDENT
    elif _PETITIONER_RE.search(text):
        doc_type = DocumentType.PETITIONER_BRIEF
        party_role = PartyRole.PETITIONER
    elif _RESPONDENT_RE.search(text):
        doc_type = DocumentType.RESPONDENT_BRIEF
        party_role = PartyRole.RESPONDENT
    elif _OPINION_HEADER.search(text) and "opinion" in text.lower():
        doc_type = DocumentType.SUPREME_COURT_OPINION
        party_role = PartyRole.COURT
    elif _COMPLAINT_HEADER.search(text):
        doc_type = DocumentType.SEC_COMPLAINT
        party_role = PartyRole.SEC

    case_number = None
    m = _NO_RE.search(text)
    if m:
        case_number = m.group(1)

    case_name = None
    m = _V_RE.search(text)
    if m:
        case_name = f"{m.group(1).strip()} v. {m.group(2).strip()}"

    return _TriageResult(
        doc_type=doc_type,
        party_role=party_role,
        case_name=case_name,
        case_number=case_number,
    )


def _case_name_in_preview(name: str | None, preview: str) -> bool:
    """True if enough of the LLM's case_name words appear in the preview.

    Used as an anti-hallucination sanity check on the LLM output. We require
    the first and last non-generic tokens of the proposed name to be
    present. Matches are case-insensitive.
    """
    if not name:
        return False
    tokens = [t for t in re.findall(r"[A-Za-z]{3,}", name) if t.lower() not in {"inc", "corp", "ltd", "llc", "the", "and"}]
    if not tokens:
        return True
    haystack = preview.lower()
    return all(t.lower() in haystack for t in (tokens[0], tokens[-1]))


def _merge(heuristic: _TriageResult, llm: _TriageResult | None) -> _TriageResult:
    """Merge regex heuristic with LLM output.

    Rule: the REGEX wins on ``doc_type`` and ``party_role`` when it has a
    confident opinion (non-OTHER / non-UNKNOWN). The LLM is too eager to
    classify any Supreme Court document as "supreme_court_opinion" even when
    the document is clearly a brief filed at the Court — the regex catches
    "BRIEF FOR PETITIONER" / "AMICUS CURIAE" strings which are definitive.

    The LLM wins on factual fields — case_name, case_number, court, date,
    jurisdiction, title — where regex is limited.
    """
    if llm is None:
        return heuristic

    def pick(llm_v, heur_v, sentinel=None):
        if llm_v not in (None, sentinel):
            return llm_v
        return heur_v

    # Regex-confident categorical dominance.
    if heuristic.doc_type != DocumentType.OTHER:
        doc_type = heuristic.doc_type
    else:
        doc_type = llm.doc_type
    if heuristic.party_role != PartyRole.UNKNOWN:
        party_role = heuristic.party_role
    else:
        party_role = llm.party_role

    return _TriageResult(
        doc_type=doc_type,
        party_role=party_role,
        case_name=pick(llm.case_name, heuristic.case_name),
        case_number=pick(llm.case_number, heuristic.case_number),
        court=pick(llm.court, heuristic.court),
        filing_date=pick(llm.filing_date, heuristic.filing_date),
        jurisdiction=pick(llm.jurisdiction, heuristic.jurisdiction),
        title=pick(llm.title, heuristic.title),
    )
