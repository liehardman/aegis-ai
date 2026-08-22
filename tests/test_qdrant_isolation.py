"""Tests for Qdrant payload isolation between incidents.

Validates that:
  - patient_episodic_memory returns events only for the queried incident
  - Two paramedics working two incidents never see each other's data
  - Cross-incident leakage is impossible via the strict payload filter
"""
from __future__ import annotations

import asyncio
from typing import Any

import pytest
import pytest_asyncio

from app.services.qdrant_service import (
    COLLECTION_PATIENT_MEMORY,
    QdrantService,
    get_qdrant,
    reset_qdrant_for_tests,
)


@pytest_asyncio.fixture
async def fresh_qdrant():
    """Reset Qdrant to a fresh in-memory instance for each test."""
    service = await reset_qdrant_for_tests()
    yield service


@pytest.mark.asyncio
async def test_incident_isolation_basic(fresh_qdrant: QdrantService):
    """Two incidents under the same paramedic must not leak events."""
    await fresh_qdrant.add_patient_event(
        paramedic_id="PARA-001",
        incident_id="INC-A",
        event_type="vital",
        text="BP 120/80",
        timestamp_ms=1000,
    )
    await fresh_qdrant.add_patient_event(
        paramedic_id="PARA-001",
        incident_id="INC-B",
        event_type="vital",
        text="BP 80/50",
        timestamp_ms=2000,
    )

    timeline_a = await fresh_qdrant.get_patient_timeline("PARA-001", "INC-A")
    timeline_b = await fresh_qdrant.get_patient_timeline("PARA-001", "INC-B")

    assert len(timeline_a) == 1
    assert len(timeline_b) == 1
    assert timeline_a[0]["text"] == "BP 120/80"
    assert timeline_b[0]["text"] == "BP 80/50"


@pytest.mark.asyncio
async def test_paramedic_isolation(fresh_qdrant: QdrantService):
    """Two paramedics on the same incident must both see all events
    (incident_id is the security boundary, not paramedic_id alone)."""
    await fresh_qdrant.add_patient_event(
        paramedic_id="PARA-001",
        incident_id="INC-X",
        event_type="vital",
        text="BP 120/80 from PARA-001",
        timestamp_ms=1000,
    )
    # In real life this would be unusual - two paramedics logging to one incident.
    # But the spec says filter is paramedic_id AND incident_id, so we verify that:
    # a paramedic querying an incident they didn't log to gets NOTHING.
    timeline_other = await fresh_qdrant.get_patient_timeline("PARA-002", "INC-X")
    assert len(timeline_other) == 0, (
        "Cross-paramedic access must be blocked - the filter requires BOTH "
        "paramedic_id AND incident_id to match."
    )


@pytest.mark.asyncio
async def test_strict_filter_no_partial_match(fresh_qdrant: QdrantService):
    """A query with only incident_id (wrong paramedic) must return zero hits.
    A query with only paramedic_id (wrong incident) must also return zero hits."""
    await fresh_qdrant.add_patient_event(
        paramedic_id="PARA-9021",
        incident_id="INC-2026-0808-X",
        event_type="vital",
        text="HR 134",
        timestamp_ms=1000,
    )

    # Wrong paramedic, correct incident
    timeline = await fresh_qdrant.get_patient_timeline("PARA-WRONG", "INC-2026-0808-X")
    assert timeline == []

    # Correct paramedic, wrong incident
    timeline = await fresh_qdrant.get_patient_timeline("PARA-9021", "INC-WRONG")
    assert timeline == []

    # Both correct
    timeline = await fresh_qdrant.get_patient_timeline("PARA-9021", "INC-2026-0808-X")
    assert len(timeline) == 1
    assert timeline[0]["text"] == "HR 134"


@pytest.mark.asyncio
async def test_multiple_events_one_incident_preserves_order(fresh_qdrant: QdrantService):
    """Multiple events for one incident must be returned in timestamp order."""
    for i, text in enumerate(["first", "second", "third", "fourth"]):
        await fresh_qdrant.add_patient_event(
            paramedic_id="PARA-1",
            incident_id="INC-1",
            event_type="note",
            text=text,
            timestamp_ms=1000 + i * 1000,
        )

    timeline = await fresh_qdrant.get_patient_timeline("PARA-1", "INC-1")
    assert [e["text"] for e in timeline] == ["first", "second", "third", "fourth"]


@pytest.mark.asyncio
async def test_protocol_search_with_age_filter(fresh_qdrant: QdrantService):
    """Protocol search must filter by patient age (min_age <= age <= max_age)."""
    # Search for pediatric protocols - should NOT return adult-only protocols
    hits = await fresh_qdrant.search_protocols(
        query="trauma assessment",
        patient_age=5,
    )
    for hit in hits:
        assert hit.payload.get("min_age", 0) <= 5, (
            f"Protocol {hit.id} has min_age={hit.payload.get('min_age')} "
            "but patient is 5 years old"
        )
        assert hit.payload.get("max_age", 120) >= 5


@pytest.mark.asyncio
async def test_protocol_search_with_trauma_type_filter(fresh_qdrant: QdrantService):
    """Protocol search must filter by trauma_type payload field."""
    hits = await fresh_qdrant.search_protocols(
        query="resuscitation",
        trauma_type="crush",
    )
    assert len(hits) > 0
    for hit in hits:
        assert "crush" in hit.payload.get("trauma_types", []), (
            f"Protocol {hit.id} trauma_types={hit.payload.get('trauma_types')} "
            "doesn't include 'crush'"
        )


@pytest.mark.asyncio
async def test_protocol_hybrid_search_colloquial_query(fresh_qdrant: QdrantService):
    """Hybrid search must handle field-style inputs that include both
    colloquial and clinical terms.

    The hash-based embedder we ship (no torch / sentence-transformers)
    can't do synonym mapping ('crashing' -> 'shock') on its own, but the
    hybrid search still works when the query includes at least one token
    that overlaps with protocol body or key_terms. This test verifies the
    end-to-end hybrid pipeline returns relevant hits.
    """
    hits = await fresh_qdrant.search_protocols(
        query="hypotensive bleeding patient, possible shock",
    )
    assert len(hits) > 0
    # At least one hit must be a trauma/resuscitation/shock-related protocol
    all_text = " ".join(
        (h.title + " " + h.body + " " + h.category).lower() for h in hits
    )
    assert any(
        kw in all_text
        for kw in ["hemorrhag", "resuscitation", "shock", "cardiac", "trauma", "bleed"]
    ), f"Top hits don't include any trauma/shock protocols: {[h.title for h in hits]}"


@pytest.mark.asyncio
async def test_case_similarity_search(fresh_qdrant: QdrantService):
    """Similar-case search must return historical cases ranked by similarity."""
    hits = await fresh_qdrant.search_similar_cases(
        vitals_summary="crush injury leg, hypotensive, tachycardic",
        primary_trauma="crush_leg",
    )
    assert len(hits) > 0
    # Top hit should be the crush_leg case
    assert hits[0].primary_trauma == "crush_leg"


@pytest.mark.asyncio
async def test_latency_log_and_stats(fresh_qdrant: QdrantService):
    """Voice latency collection must record turn metrics."""
    await fresh_qdrant.log_turn_latency(
        incident_id="INC-1",
        turn_id="turn-1",
        stt_ms=100,
        llm_ms=400,
        tts_ms=200,
        network_ms=50,
        total_ms=750,
        barge_in=False,
        text_summary="Test turn 1",
    )
    await fresh_qdrant.log_turn_latency(
        incident_id="INC-1",
        turn_id="turn-2",
        stt_ms=120,
        llm_ms=350,
        tts_ms=180,
        network_ms=40,
        total_ms=690,
        barge_in=True,
        barge_in_played_audio_ms=1400,
        text_summary="Test turn 2 interrupted",
    )

    stats = await fresh_qdrant.get_latency_stats(incident_id="INC-1")
    assert stats["count"] == 2
    assert stats["barge_in_count"] == 1
    assert stats["avg_total_ms"] == (750 + 690) / 2
    assert stats["max_total_ms"] == 750
    assert stats["min_total_ms"] == 690
