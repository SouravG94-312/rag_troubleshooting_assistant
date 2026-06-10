"""Rule-based query analysis for automotive retrieval."""

import re
from dataclasses import dataclass

KNOWN_MODELS = ("Actros", "Cascadia", "BharatBenz", "Vela", "Trailwind", "Astra")


@dataclass(frozen=True)
class QuerySignals:
    """Structured signals extracted from a user query."""

    fault_code: str | None = None
    model: str | None = None
    year: int | None = None
    part_number: str | None = None
    intent: str = "general"


def analyze_query(query: str) -> QuerySignals:
    """Extract simple automotive metadata and intent using deterministic rules."""
    fault_code = _match_value(r"\bFC-\d{3,6}\b|\b[PCBU]\d{4}\b", query)
    year_text = _match_value(r"\b(?:19|20)\d{2}\b", query)
    part_number = _extract_part_number(query, fault_code)
    model = next(
        (model for model in KNOWN_MODELS if re.search(rf"\b{re.escape(model)}\b", query, re.I)),
        None,
    )

    return QuerySignals(
        fault_code=fault_code.upper() if fault_code else None,
        model=model,
        year=int(year_text) if year_text else None,
        part_number=part_number.upper() if part_number else None,
        intent=_classify_intent(query, fault_code, part_number),
    )


def _classify_intent(query: str, fault_code: str | None, part_number: str | None) -> str:
    lowered = query.lower()
    if any(word in lowered for word in ("warranty", "covered", "coverage", "claim")):
        return "warranty"
    if any(phrase in lowered for phrase in ("which part", "part compatible", "compatible with")):
        return "parts_lookup"
    if part_number and any(word in lowered for word in ("part", "replace", "compatible")):
        return "parts_lookup"
    if fault_code:
        return "fault_code"
    if any(
        word in lowered
        for word in ("check", "diagnose", "repair", "issue", "problem", "symptom", "not start")
    ):
        return "troubleshooting"
    return "general"


def _extract_part_number(query: str, fault_code: str | None) -> str | None:
    candidates = re.findall(
        r"\b(?=[A-Z0-9-]{6,}\b)(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9-]*\d)"
        r"[A-Z0-9]+(?:-[A-Z0-9]+)*\b",
        query,
        re.I,
    )
    for candidate in candidates:
        if fault_code and candidate.upper() == fault_code.upper():
            continue
        if re.fullmatch(r"(?:19|20)\d{2}", candidate):
            continue
        return candidate
    return None


def _match_value(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text, re.I)
    return match.group(0) if match else None
