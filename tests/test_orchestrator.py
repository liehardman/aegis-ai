"""Tests for the new orchestrator features:
  - Tool argument validation (TOOL_REQUIRED_ARGS / validate_tool_args)
  - Urgency tier elevation (detect_urgency_tier)
"""
from __future__ import annotations

import pytest

from app.services.llm_orchestrator import (
    TOOL_REQUIRED_ARGS,
    detect_urgency_tier,
    validate_tool_args,
)


# =============================================================================
# validate_tool_args
# =============================================================================


def test_validate_args_passes_when_all_required_present():
    err = validate_tool_args("search_protocol", {"query": "crush injury"})
    assert err is None


def test_validate_args_fails_when_required_missing():
    err = validate_tool_args("search_protocol", {})
    assert err is not None
    assert "query" in err
    assert "search_protocol" in err


def test_validate_args_fails_when_required_empty_string():
    err = validate_tool_args("search_protocol", {"query": ""})
    assert err is not None
    assert "query" in err


def test_validate_args_fails_when_required_none():
    err = validate_tool_args("log_patient_event", {"event_type": "vital", "text": None})
    assert err is not None
    assert "text" in err


def test_validate_args_passes_for_no_required_args():
    err = validate_tool_args("get_patient_timeline", {})
    assert err is None


def test_validate_args_for_alert_er_team():
    err = validate_tool_args("alert_er_team", {"hospital_id": "HOSP-001"})
    assert err is not None
    assert "alert_reason" in err

    err = validate_tool_args(
        "alert_er_team",
        {"hospital_id": "HOSP-001", "alert_reason": "GSW chest, SBP 70"},
    )
    assert err is None


def test_validate_args_unknown_tool_returns_none():
    # Unknown tools have no required args defined -> pass validation
    err = validate_tool_args("nonexistent_tool", {})
    assert err is None


def test_all_tools_have_required_args_entry():
    """Every tool in TOOL_RISK must also have an entry in TOOL_REQUIRED_ARGS."""
    from app.services.llm_orchestrator import TOOL_RISK
    for tool_name in TOOL_RISK:
        assert tool_name in TOOL_REQUIRED_ARGS, (
            f"Tool {tool_name} missing from TOOL_REQUIRED_ARGS"
        )


# =============================================================================
# detect_urgency_tier
# =============================================================================


def test_urgency_calm_for_no_signals():
    assert detect_urgency_tier("patient is comfortable, no complaints") == "calm"


def test_urgency_elevated_for_borderline_bp():
    assert detect_urgency_tier("BP is 95 over 60") == "elevated"


def test_urgency_urgent_for_hypotension():
    assert detect_urgency_tier("BP 82 over 50, pulse 134") == "urgent"


def test_urgency_critical_for_severe_hypotension():
    assert detect_urgency_tier("BP 65 over 40") == "critical"


def test_urgency_critical_for_cardiac_arrest_keywords():
    assert detect_urgency_tier("patient is in cardiac arrest") == "critical"
    assert detect_urgency_tier("not breathing, no pulse") == "critical"
    assert detect_urgency_tier("unresponsive") == "critical"


def test_urgency_urgent_for_gunshot_wound():
    assert detect_urgency_tier("gunshot wound to the chest") == "urgent"


def test_urgency_urgent_for_severe_bleeding():
    assert detect_urgency_tier("patient is profusely bleeding out") == "urgent"


def test_urgency_urgent_for_tachycardia():
    assert detect_urgency_tier("heart rate is 135") == "urgent"


def test_urgency_critical_for_brady_below_40():
    assert detect_urgency_tier("pulse 35, patient pale") == "critical"


def test_urgency_critical_for_low_gcs():
    assert detect_urgency_tier("GCS 6, intubate now") == "critical"


def test_urgency_urgent_for_moderate_gcs():
    assert detect_urgency_tier("GCS 11, responds to pain") == "urgent"


def test_urgency_critical_for_low_spo2():
    assert detect_urgency_tier("SpO2 is 82 percent") == "critical"


def test_urgency_urgent_for_borderline_spo2():
    assert detect_urgency_tier("sats 88 on room air") == "urgent"


def test_urgency_never_downgrades():
    """Once critical, the tier must not drop back down."""
    text1 = "BP 60 over 40, crashing"  # critical
    text2 = "patient says feels fine now"  # calm
    tier1 = detect_urgency_tier(text1, "calm")
    assert tier1 == "critical"
    tier2 = detect_urgency_tier(text2, tier1)
    assert tier2 == "critical", "Tier must not downgrade from critical"


def test_urgency_compounds_across_messages():
    """Multiple signals in one message should pick the highest tier."""
    text = "GSW to chest, BP 65 over 40, GCS 7, SpO2 80"
    tier = detect_urgency_tier(text)
    assert tier == "critical"


def test_urgency_handles_over_format():
    """BP spoken as 'X over Y' should parse correctly."""
    assert detect_urgency_tier("BP 85 over 55") == "urgent"
    assert detect_urgency_tier("blood pressure 65 over 40") == "critical"


def test_urgency_handles_slash_format():
    """BP written as 'X/Y' should also parse."""
    assert detect_urgency_tier("BP 85/55") == "urgent"


def test_urgency_keyword_takes_precedence_over_normal_vitals():
    """If keywords say critical but vitals look normal, keyword wins."""
    text = "patient had cardiac arrest but now BP 120 over 80"
    tier = detect_urgency_tier(text)
    assert tier == "critical"
