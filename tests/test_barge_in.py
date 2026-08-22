"""Tests for the audio playback head tracker + barge-in truncation math.

Covers:
  - truncate_text_to_index: char-index based truncation
  - truncate_text_by_audio_ms: ms-based estimation fallback
  - resolve_barge_in: top-level resolver prefers client index when present
  - word-boundary snapping: never store partial words like "Fent"
  - empty/edge cases
"""
from __future__ import annotations

import pytest

from app.core.audio_tracker import (
    DEFAULT_CHARS_PER_SECOND,
    _snap_to_word_boundary,
    resolve_barge_in,
    session_turns,
    truncate_text_by_audio_ms,
    truncate_text_to_index,
)


# =============================================================================
# truncate_text_to_index
# =============================================================================


def test_truncate_basic():
    text = "Administer 100mg Fentanyl IV slowly over two minutes."
    # "Administer 100mg Fentanyl IV" is 28 chars
    result = truncate_text_to_index(text, 28)
    assert result.heard_text == "Administer 100mg Fentanyl IV"
    assert result.discarded_text == "slowly over two minutes."
    assert result.heard_chars == 28
    assert result.total_chars == len(text)


def test_truncate_mid_word_snaps_back():
    """Cutting inside 'Fentanyl' (chars 14-22) must snap to 'Fent' boundary."""
    text = "Administer 100mg Fentanyl IV"
    # Index 18 lands inside "Fentanyl" (which starts at index 17, "F" is at 17)
    # "Administer 100mg " = 17 chars, then "Fentanyl" begins
    result = truncate_text_to_index(text, 18)
    # Should snap back to position 17 (start of "Fentanyl") -> heard = "Administer 100mg"
    assert "Fent" not in result.heard_text
    assert result.heard_text.rstrip().endswith("100mg")
    assert result.discarded_text.startswith("Fentanyl")


def test_truncate_at_exact_word_boundary_no_snap():
    text = "Administer 100mg Fentanyl IV"
    # Position 16 is the space before "Fentanyl" - char 15 is "g" of "100mg"
    # Index 17 is the start of "Fentanyl"
    result = truncate_text_to_index(text, 17)
    # Should land exactly at "Fentanyl" start, heard = "Administer 100mg"
    assert result.heard_text == "Administer 100mg"


def test_truncate_at_zero():
    text = "Some response text."
    result = truncate_text_to_index(text, 0)
    assert result.heard_text == ""
    assert result.discarded_text == text
    assert result.heard_chars == 0


def test_truncate_past_end_clamps():
    text = "Short."
    result = truncate_text_to_index(text, 9999)
    assert result.heard_chars == len(text)
    assert result.heard_text == text
    assert result.discarded_text == ""


def test_truncate_empty_text():
    result = truncate_text_to_index("", 100)
    assert result.heard_text == ""
    assert result.discarded_text == ""
    assert result.heard_chars == 0
    assert result.total_chars == 0


def test_truncate_no_snap_when_disabled():
    text = "Administer 100mg Fentanyl"
    # Without snapping, we keep partial chars
    # text[:18] = "Administer 100mg F" (ends with first char of "Fentanyl")
    result = truncate_text_to_index(text, 18, snap_to_word=False)
    assert result.heard_text.endswith("F")
    assert result.discarded_text == "entanyl"


# =============================================================================
# truncate_text_by_audio_ms (fallback path)
# =============================================================================


def test_audio_ms_estimate_basic():
    text = "Administer 100mg Fentanyl IV slowly."  # 36 chars
    # At 16 cps, 1000 ms = 16 chars -> heard should be first 16 chars
    # 16 chars = "Administer 100mg" - the snap should keep the full word
    # since char 16 is a space (word boundary)
    result = truncate_text_by_audio_ms(text, 1000, chars_per_second=16.0)
    assert result.truncation_method.startswith("audio_ms_estimate")
    assert result.heard_text.startswith("Administer")
    # text[16] is " " (space) so 16 is a clean word boundary
    assert result.heard_text == "Administer 100mg"


def test_audio_ms_estimate_zero_ms():
    text = "Some response."
    result = truncate_text_by_audio_ms(text, 0)
    assert result.heard_text == ""
    assert result.discarded_text == text


def test_audio_ms_estimate_negative():
    text = "Some response."
    result = truncate_text_by_audio_ms(text, -50)
    assert result.heard_text == ""


def test_audio_ms_estimate_past_end():
    text = "Hi."
    # 10 seconds at 16 cps = 160 chars, way past 3-char text
    result = truncate_text_by_audio_ms(text, 10000)
    assert result.heard_chars == len(text)
    assert result.discarded_text == ""


# =============================================================================
# resolve_barge_in (top-level resolver)
# =============================================================================


def test_resolve_prefers_client_index():
    text = "Administer 100mg Fentanyl IV slowly over two minutes."
    # Client says index 28 (precise); ms says 50 (would estimate ~1 char)
    result = resolve_barge_in(text, played_audio_ms=50, heard_text_index=28)
    assert result.heard_text == "Administer 100mg Fentanyl IV"
    assert result.truncation_method.startswith("client_index")


def test_resolve_falls_back_to_ms_when_index_missing():
    text = "Administer 100mg Fentanyl IV slowly."
    # No heard_text_index provided
    result = resolve_barge_in(text, played_audio_ms=1000)
    assert result.truncation_method.startswith("audio_ms_estimate")


def test_resolve_falls_back_to_ms_when_index_negative():
    text = "Administer 100mg Fentanyl IV slowly."
    result = resolve_barge_in(text, played_audio_ms=1000, heard_text_index=-1)
    assert result.truncation_method.startswith("audio_ms_estimate")


# =============================================================================
# _snap_to_word_boundary helper
# =============================================================================


def test_snap_at_space_returns_same():
    text = "Hello world"
    # Index 6 is "w" (start of "world") - actually lands on word boundary
    # (text[5] is space, so index 6 is start of "world")
    assert _snap_to_word_boundary(text, 6) == 6


def test_snap_inside_word():
    text = "Hello world"
    # Index 8 lands inside "world" (w-o-r-l-d at 6,7,8,9,10)
    # Should snap back to 6 (start of "world")
    assert _snap_to_word_boundary(text, 8) == 6


def test_snap_at_start_of_text():
    text = "Hello"
    assert _snap_to_word_boundary(text, 2) == 0


def test_snap_at_end_of_text():
    text = "Hello world"
    assert _snap_to_word_boundary(text, 20) == len(text)


# =============================================================================
# SessionTurnRegistry
# =============================================================================


def test_session_registry_lifecycle():
    session_turns.clear()
    state = session_turns.start_turn(
        session_id="test-1",
        full_text="Hello world.",
        started_at_ms=1000,
        chars_per_second=10,
    )
    assert state.full_text == "Hello world."
    assert state.heard_text_index == 0
    assert not state.finalized

    state.update_heard_index(5)
    assert state.heard_text_index == 5

    # Monotonic - cannot rewind
    state.update_heard_index(3)
    assert state.heard_text_index == 5

    # Out-of-range clamps
    state.update_heard_index(999)
    assert state.heard_text_index == len("Hello world.")

    # Finalize removes the turn
    finalized = session_turns.finalize_turn("test-1")
    assert finalized is state
    assert session_turns.get_turn("test-1") is None


def test_session_registry_clear():
    session_turns.start_turn("a", "hi", 1)
    session_turns.start_turn("b", "hi", 1)
    assert len(session_turns.turns) == 2
    session_turns.clear()
    assert len(session_turns.turns) == 0
