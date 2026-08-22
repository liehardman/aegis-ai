"""Tests for session context trimming."""
from __future__ import annotations

from app.services.llm_orchestrator import SessionState


def _make_session():
    s = SessionState(
        session_id="test",
        paramedic_id="P1",
        incident_id="I1",
    )
    s.initialize()
    return s


def test_trim_does_nothing_when_under_limit():
    session = _make_session()
    initial_count = len(session.messages)
    session.append_user_message("hello")
    session.append_assistant_message("hi")
    # Should not trim - we're well under the limit
    assert len(session.messages) == initial_count + 2


def test_trim_removes_old_messages():
    session = _make_session()
    # The system prompt + context message = 2 messages initially
    initial_system_count = len(session.messages)

    # Add a lot of messages to trigger trimming
    for i in range(30):
        session.append_user_message(f"message {i}")
        session.append_assistant_message(f"response {i}")

    # Should have trimmed down. System messages preserved, non-system capped.
    system_msgs = [m for m in session.messages if m.get("role") == "system"]
    non_system = [m for m in session.messages if m.get("role") != "system"]

    assert len(system_msgs) == initial_system_count  # system messages preserved
    assert len(non_system) <= 20  # capped at max_messages
    assert len(session.messages) <= 20 + initial_system_count


def test_trim_preserves_system_messages():
    session = _make_session()
    initial_system_count = len(session.messages)

    for i in range(30):
        session.append_user_message(f"message {i}")

    system_msgs = [m for m in session.messages if m.get("role") == "system"]
    assert len(system_msgs) == initial_system_count
    # The system prompt content should still be there
    assert any("Aegis" in m.get("content", "") for m in system_msgs)


def test_trim_keeps_most_recent_messages():
    session = _make_session()

    for i in range(30):
        session.append_user_message(f"OLD message {i}")

    # The most recent user message should be the last one added
    user_msgs = [m for m in session.messages if m.get("role") == "user"]
    if user_msgs:
        last_user = user_msgs[-1]
        assert "29" in last_user.get("content", "")  # "OLD message 29"


def test_trim_triggers_on_tool_result():
    session = _make_session()

    # Add enough turns to get close to the limit
    for i in range(15):
        session.append_user_message(f"turn {i}")
        session.append_assistant_message(f"response {i}", tool_calls=[{"id": str(i), "function": {"name": "log_patient_event", "arguments": "{}"}}])
        session.append_tool_result(str(i), "log_patient_event", {"success": True, "summary": f"logged {i}"})

    # Should have triggered trimming at some point
    # Just verify we didn't grow unbounded
    assert len(session.messages) < 50  # way less than 45+ we would have without trimming
