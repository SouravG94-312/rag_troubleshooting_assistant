"""Tests for rule-based query analysis and metadata filters."""

from app.retrieval import UserContext, analyze_query, build_access_filter


def test_extracts_fault_code_model_year_and_intent() -> None:
    signals = analyze_query("My Actros 2023 is showing FC-1024. What should I check?")

    assert signals.fault_code == "FC-1024"
    assert signals.model == "Actros"
    assert signals.year == 2023
    assert signals.part_number is None
    assert signals.intent == "fault_code"


def test_classifies_warranty_and_parts_queries() -> None:
    warranty = analyze_query("Is fuel injector covered under warranty in EU?")
    parts = analyze_query("Which part is compatible with Actros 2022 fuel system?")

    assert warranty.intent == "warranty"
    assert parts.intent == "parts_lookup"
    assert parts.model == "Actros"
    assert parts.year == 2022


def test_extracts_part_number() -> None:
    signals = analyze_query("Is part A4720701234 compatible with Actros?")

    assert signals.part_number == "A4720701234"
    assert signals.intent == "parts_lookup"


def test_builds_chroma_compatible_access_filter() -> None:
    user = UserContext("user-1", "service_advisor", "EU", "dealer-1")
    signals = analyze_query("My Actros 2023 is showing FC-1024.")

    access_filter = build_access_filter(user, signals)

    assert access_filter == {"doc_status": {"$eq": "active"}}


def test_filter_omits_optional_query_metadata_when_missing() -> None:
    access_filter = build_access_filter(
        UserContext("user-1", "technician", "US", "dealer-1"),
        analyze_query("Tell me about vehicle maintenance"),
    )
    assert access_filter == {"doc_status": {"$eq": "active"}}
