"""Tests for the content extraction + fallback response helpers."""
from __future__ import annotations

import json

from app.services.llm_orchestrator import (
    SessionState,
    _build_fallback_response,
    _extract_content,
)


# =============================================================================
# _extract_content
# =============================================================================


def test_extract_content_from_string():
    assert _extract_content("Administer 1L saline.") == "Administer 1L saline."


def test_extract_content_from_none():
    assert _extract_content(None) == ""


def test_extract_content_from_empty_string():
    assert _extract_content("") == ""


def test_extract_content_from_list_of_text_parts():
    raw = [
        {"type": "text", "text": "Administer "},
        {"type": "text", "text": "1L saline."},
    ]
    assert _extract_content(raw) == "Administer  1L saline."


def test_extract_content_from_list_skips_non_text_parts():
    raw = [
        {"type": "text", "text": "Hello"},
        {"type": "image_url", "image_url": {"url": "data:..."}},
        {"type": "text", "text": "world"},
    ]
    assert _extract_content(raw) == "Hello world"


def test_extract_content_from_list_of_plain_strings():
    raw = ["Hello", "world"]
    assert _extract_content(raw) == "Hello world"


def test_extract_content_from_empty_list():
    assert _extract_content([]) == ""


def test_extract_content_from_unexpected_type_falls_back_to_str():
    assert _extract_content(42) == "42"


# =============================================================================
# _build_fallback_response
# =============================================================================


def _make_session(messages=None):
    s = SessionState(
        session_id="test",
        paramedic_id="P1",
        incident_id="I1",
    )
    s.initialize()
    if messages:
        s.messages.extend(messages)
    return s


def test_fallback_with_no_tool_results():
    session = _make_session()
    result = _build_fallback_response(session)
    assert "Acknowledged" in result or "Standing by" in result


def test_fallback_with_tool_results():
    import json
    session = _make_session([
        {"role": "user", "content": "What's the protocol for crush injury?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "search_protocol", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "name": "search_protocol", "content": json.dumps({
            "success": True,
            "summary": "Crush Injury Resuscitation Protocol [HIGH]: Administer 1L NS wide open.",
            "data": {},
        })},
    ])
    result = _build_fallback_response(session)
    assert "Protocol" in result
    assert "Crush Injury" in result or "NS wide open" in result


def test_fallback_with_no_tool_results_uses_empty_turn_fallback():
    """When no tools ran this turn, fallback should give a contextual response,
    NOT repeat old tool results from previous turns."""
    session = _make_session([
        {"role": "user", "content": "first turn - search protocols"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "search_protocol", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "name": "search_protocol", "content": json.dumps({
            "success": True,
            "summary": "Old protocol result from previous turn",
            "data": {},
        })},
        {"role": "assistant", "content": "Old response"},
        # New turn - user says something but LLM returns empty
        {"role": "user", "content": "alert the hospital"},
        {"role": "assistant", "content": ""},  # empty content, no tool calls
    ])
    result = _build_fallback_response(session)
    # Should NOT reference the old protocol result
    assert "Old protocol result" not in result
    assert "Protocol" not in result
    # Should give a contextual response about alerting
    assert "alert" in result.lower() or "didn't catch" in result.lower() or "repeat" in result.lower()


def test_fallback_only_uses_current_turn_tool_results():
    """Fallback should only use tool results from AFTER the most recent user message."""
    session = _make_session([
        {"role": "user", "content": "first turn"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "search_protocol", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "name": "search_protocol", "content": json.dumps({
            "success": True,
            "summary": "OLD protocol - should NOT appear",
            "data": {},
        })},
        {"role": "assistant", "content": "OLD response"},
        # New turn - new user message
        {"role": "user", "content": "new turn"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "2", "function": {"name": "log_patient_event", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "2", "name": "log_patient_event", "content": json.dumps({
            "success": True,
            "summary": "NEW vital logged",
            "data": {},
        })},
    ])
    result = _build_fallback_response(session)
    assert "NEW vital logged" in result or "Vitals logged" in result
    assert "OLD protocol" not in result


def test_fallback_truncates_long_tool_summaries():
    import json
    long_summary = "A" * 300
    session = _make_session([
        {"role": "user", "content": "test"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "search_protocol", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "name": "search_protocol", "content": json.dumps({
            "success": True,
            "summary": long_summary,
            "data": {},
        })},
    ])
    result = _build_fallback_response(session)
    # The summary portion should be truncated
    assert "..." in result
    assert len(result) < 300


def test_fallback_skips_error_tool_results():
    """When all tool results this turn are errors, fallback should use the
    empty-turn fallback (contextual response), NOT reference the errors."""
    session = _make_session([
        {"role": "user", "content": "test"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "search_protocol", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "name": "search_protocol", "content": json.dumps({
            "success": False,
            "summary": "Error: missing required argument 'query'",
            "data": {},
        })},
    ])
    result = _build_fallback_response(session)
    # Should NOT include the error summary
    assert "Error" not in result
    assert "missing required argument" not in result
    # Should fall through to empty-turn fallback (contextual response)
    assert len(result) > 0
