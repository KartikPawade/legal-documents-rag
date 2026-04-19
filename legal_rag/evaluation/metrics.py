"""Custom evaluation metrics.

Cheap, deterministic, text-level metrics. RAGAS metrics (faithfulness,
answer_relevancy, context_precision/recall, answer_correctness) are computed
separately — see :mod:`legal_rag.evaluation.ragas_runner`.
"""

from __future__ import annotations

from dataclasses import dataclass

from legal_rag.domain import RetrievedChunk, SynthesizedAnswer


@dataclass
class MetricResult:
    name: str
    value: float
    details: dict


# --- grounding / citations --------------------------------------------------


def citation_accuracy(
    synth: SynthesizedAnswer, evidence_texts_by_id: dict[str, str]
) -> MetricResult:
    """Per-claim minimum: a claim passes only if ALL its cited chunk_ids exist.

    Per-cite averaging masked fabricated ids — one real id out of five would
    score 0.8.  Here a single missing id fails the whole claim.
    """
    if synth.refusal:
        return MetricResult(name="citation_accuracy", value=1.0, details={"refused": True})
    if not synth.claims:
        return MetricResult(name="citation_accuracy", value=0.0, details={})

    passed = 0
    failed_claims: list[int] = []
    hallucinated_ids: list[str] = []
    for idx, claim in enumerate(synth.claims):
        if not claim.supporting_chunk_ids:
            failed_claims.append(idx)
            continue
        bad = [cid for cid in claim.supporting_chunk_ids if cid not in evidence_texts_by_id]
        if bad:
            failed_claims.append(idx)
            hallucinated_ids.extend(bad)
        else:
            passed += 1
    value = passed / len(synth.claims)
    return MetricResult(
        name="citation_accuracy",
        value=value,
        details={
            "total_claims": len(synth.claims),
            "passed": passed,
            "failed_claims": failed_claims,
            "hallucinated_ids": hallucinated_ids,
        },
    )


# --- refusal ---------------------------------------------------------------


def refusal_accuracy(refused: bool, expected_refuse: bool) -> MetricResult:
    correct = (refused and expected_refuse) or (not refused and not expected_refuse)
    return MetricResult(
        name="refusal_accuracy",
        value=1.0 if correct else 0.0,
        details={"refused": refused, "expected_refuse": expected_refuse},
    )


# --- party attribution -----------------------------------------------------


def party_attribution_accuracy(
    synth: SynthesizedAnswer,
    evidence_party_by_id: dict[str, str],
    expected_parties: set[str],
) -> MetricResult:
    if synth.refusal or not expected_parties:
        return MetricResult(name="party_attribution_accuracy", value=1.0, details={})

    total = 0
    ok = 0
    for claim in synth.claims:
        text_lower = claim.text.lower()
        mentioned = {p for p in expected_parties if p in text_lower}
        if not mentioned:
            continue
        cited_parties = {evidence_party_by_id.get(cid) for cid in claim.supporting_chunk_ids}
        cited_parties.discard(None)
        total += 1
        if mentioned & cited_parties:
            ok += 1
    value = ok / total if total else 1.0
    return MetricResult(
        name="party_attribution_accuracy",
        value=value,
        details={"attributed": total, "matched": ok},
    )


# --- text containment ------------------------------------------------------


def must_contain_coverage(
    synth: SynthesizedAnswer, phrases: list[str]
) -> MetricResult:
    """Fraction of required phrases that appear in the answer text.

    Combines the summary + all claim texts into one blob and checks
    case-insensitive substring match. Refusals score 0 because the required
    phrases aren't present.
    """
    if not phrases:
        return MetricResult(name="must_contain_coverage", value=1.0, details={})
    blob = (synth.summary or "") + " " + " ".join(c.text for c in synth.claims)
    blob_lower = blob.lower()
    hits = [p for p in phrases if p.lower() in blob_lower]
    value = len(hits) / len(phrases)
    return MetricResult(
        name="must_contain_coverage",
        value=value,
        details={"required": phrases, "hit": hits},
    )


def must_not_contain_violation(
    synth: SynthesizedAnswer, phrases: list[str]
) -> MetricResult:
    """0 if the answer contains any forbidden phrase (worst); 1 if none."""
    if not phrases:
        return MetricResult(name="must_not_contain_violation", value=1.0, details={})
    blob = (synth.summary or "") + " " + " ".join(c.text for c in synth.claims)
    blob_lower = blob.lower()
    hits = [p for p in phrases if p.lower() in blob_lower]
    value = 0.0 if hits else 1.0
    return MetricResult(
        name="must_not_contain_compliance",
        value=value,
        details={"forbidden": phrases, "violated": hits},
    )


# --- retrieval coverage ----------------------------------------------------


def expected_docs_coverage(
    evidence: list[RetrievedChunk],
    expected_doc_ids: list[str],
    doc_id_alias_resolver,
) -> MetricResult:
    """Fraction of expected docs (by canonical alias) that appear in evidence.

    The gold set uses human aliases like ``macquarie_opinion``; we resolve
    those to the real ingested doc_id via ``doc_id_alias_resolver`` (a dict).
    """
    if not expected_doc_ids:
        return MetricResult(name="expected_docs_coverage", value=1.0, details={})
    retrieved_doc_ids = {rc.chunk.doc_id for rc in evidence}
    expected_real = {
        doc_id_alias_resolver.get(alias) for alias in expected_doc_ids
    }
    expected_real.discard(None)
    if not expected_real:
        return MetricResult(
            name="expected_docs_coverage",
            value=0.0,
            details={"note": "no aliases resolved", "expected": expected_doc_ids},
        )
    hits = expected_real & retrieved_doc_ids
    value = len(hits) / len(expected_real)
    return MetricResult(
        name="expected_docs_coverage",
        value=value,
        details={
            "expected": sorted(expected_real),
            "retrieved": sorted(retrieved_doc_ids),
            "hit_count": len(hits),
        },
    )
