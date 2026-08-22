"""Audio playback head tracker & interruption delta state truncator.

This implements the "Audio-Heard Delta Tracker" from the Aegis spec:

    1. LLM generates a full text response.
    2. Server streams audio chunks to the client.
    3. Client plays audio and tracks the exact ms position when the user
       interrupts (barge-in).
    4. Client sends {event: "BARGE_IN", played_audio_ms: <int>, heard_text_index: <int>}.
    5. Orchestrator prunes the assistant state buffer so memory only reflects
       what the paramedic actually heard.

We expose two pure helpers:

  * `truncate_text_to_index(text, char_index)`  -> safe substring by char index
  * `truncate_text_by_audio_ms(text, played_ms, chars_per_second)` -> estimate

Plus a small `AudioHeadState` dataclass for in-flight turn tracking.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


# Average English TTS speaking rate. Rime Coda ~ 16 chars/sec at default pace,
# Mist v3 ~ 18 chars/sec under urgency. We use a conservative default and let
# the caller override.
DEFAULT_CHARS_PER_SECOND = 16.0


# We treat sentence terminators as soft truncation anchors: if a barge-in lands
# mid-word, we walk back to the last word boundary so the saved context is a
# coherent phrase rather than a partial word.
_WORD_BOUNDARY_RE = re.compile(r"\S+\s*$")


@dataclass
class AudioHeadState:
    """In-flight tracking state for one assistant turn.

    Attributes:
        full_text: the complete LLM-generated response text.
        started_at_ms: server-side timestamp (ms since epoch) when first audio
            chunk was dispatched.
        chars_per_second: estimated TTS cadence for this turn (varies with
            urgency tier).
    """

    full_text: str
    started_at_ms: float
    chars_per_second: float = DEFAULT_CHARS_PER_SECOND
    heard_text_index: int = 0
    finalized: bool = False

    def update_heard_index(self, char_index: int) -> None:
        """Update the safe-head pointer as audio plays out.

        Always monotonically increasing — we never rewind the head during a
        single turn.
        """
        clamped = max(0, min(char_index, len(self.full_text)))
        if clamped > self.heard_text_index:
            self.heard_text_index = clamped


@dataclass
class TurnTruncationResult:
    """Result of a barge-in truncation."""

    heard_text: str
    discarded_text: str
    heard_chars: int
    total_chars: int
    played_audio_ms: int
    truncation_method: str  # "client_index" | "audio_ms_estimate" | "word_boundary"


def _snap_to_word_boundary(text: str, raw_index: int) -> int:
    """Walk `raw_index` back to the previous word boundary.

    Semantics: `heard_text_index = N` means the user heard `text[:N]`.
    If that cut point lands:
      - on a whitespace char -> the previous word ended cleanly, return N
      - just after a whitespace char (start of new word) -> previous word
        ended cleanly, return N
      - mid-word -> walk back to the start of the current word so we never
        store a partial word like "Fent" from "Fentanyl". The partial word
        is discarded entirely.

    Returns 0 if the index falls inside the very first word.
    """
    if raw_index <= 0:
        return 0
    if raw_index >= len(text):
        return len(text)
    # Char at raw_index is whitespace -> previous word ended cleanly
    if text[raw_index].isspace():
        return raw_index
    # Char before raw_index is whitespace -> we're at the start of a new word,
    # so the previous word ended cleanly
    if text[raw_index - 1].isspace():
        return raw_index
    # Otherwise we're mid-word: walk back to the start of the current word
    # (just after the last whitespace) and use that as the cut point - this
    # discards the partial word entirely.
    boundary = text.rfind(" ", 0, raw_index)
    return boundary + 1 if boundary != -1 else 0


def truncate_text_to_index(
    text: str, char_index: int, snap_to_word: bool = True
) -> TurnTruncationResult:
    """Truncate `text` at `char_index`, keeping only what was actually heard.

    Args:
        text: full LLM response text.
        char_index: client-reported heard-text char index.
        snap_to_word: if True, snap the cut point to the previous word boundary
            so we don't store partial words like "Fent" from "Fentanyl".

    Returns:
        TurnTruncationResult with heard_text / discarded_text populated.
    """
    if not text:
        return TurnTruncationResult(
            heard_text="",
            discarded_text="",
            heard_chars=0,
            total_chars=0,
            played_audio_ms=0,
            truncation_method="client_index",
        )

    raw_index = max(0, min(char_index, len(text)))
    final_index = _snap_to_word_boundary(text, raw_index) if snap_to_word else raw_index

    heard = text[:final_index].rstrip()
    discarded = text[final_index:].strip()

    method = "client_index" + ("+word_boundary" if snap_to_word and final_index != raw_index else "")

    return TurnTruncationResult(
        heard_text=heard,
        discarded_text=discarded,
        heard_chars=final_index,
        total_chars=len(text),
        played_audio_ms=0,
        truncation_method=method,
    )


def truncate_text_by_audio_ms(
    text: str,
    played_audio_ms: int,
    chars_per_second: float = DEFAULT_CHARS_PER_SECOND,
    snap_to_word: bool = True,
) -> TurnTruncationResult:
    """Estimate the heard-text index from played_audio_ms when the client
    cannot provide a precise char index.

    Used as a fallback path: some clients only report ms played. We multiply
    by chars_per_second to estimate how far into the text the playback had
    progressed.
    """
    if played_audio_ms <= 0 or not text:
        return TurnTruncationResult(
            heard_text="",
            discarded_text=text,
            heard_chars=0,
            total_chars=len(text),
            played_audio_ms=played_audio_ms,
            truncation_method="audio_ms_estimate",
        )

    estimated_chars = int((played_audio_ms / 1000.0) * chars_per_second)
    estimated_chars = max(0, min(estimated_chars, len(text)))

    final_index = _snap_to_word_boundary(text, estimated_chars) if snap_to_word else estimated_chars

    heard = text[:final_index].rstrip()
    discarded = text[final_index:].strip()

    method = "audio_ms_estimate" + ("+word_boundary" if snap_to_word and final_index != estimated_chars else "")

    return TurnTruncationResult(
        heard_text=heard,
        discarded_text=discarded,
        heard_chars=final_index,
        total_chars=len(text),
        played_audio_ms=played_audio_ms,
        truncation_method=method,
    )


def resolve_barge_in(
    full_text: str,
    played_audio_ms: int,
    heard_text_index: Optional[int] = None,
    chars_per_second: float = DEFAULT_CHARS_PER_SECOND,
) -> TurnTruncationResult:
    """Top-level barge-in resolver.

    Prefers a precise client-reported `heard_text_index` when available;
    otherwise falls back to estimating from `played_audio_ms`.

    This is the function the WebSocket handler calls when the client sends a
    BARGE_IN event.
    """
    if heard_text_index is not None and heard_text_index >= 0:
        result = truncate_text_to_index(full_text, heard_text_index)
        result.played_audio_ms = played_audio_ms
        return result
    return truncate_text_by_audio_ms(
        full_text, played_audio_ms, chars_per_second=chars_per_second
    )


# --- Session-level turn registry ---------------------------------------------
#
# Each active paramedic session can have at most one in-flight assistant turn
# (no overlapping audio). We track them in a process-local dict keyed by
# session_id. This is intentionally simple — a production deployment would
# move this to Redis.


@dataclass
class _SessionTurnRegistry:
    """In-process registry of in-flight assistant turns per session."""

    turns: dict[str, AudioHeadState] = field(default_factory=dict)

    def start_turn(
        self,
        session_id: str,
        full_text: str,
        started_at_ms: float,
        chars_per_second: float = DEFAULT_CHARS_PER_SECOND,
    ) -> AudioHeadState:
        state = AudioHeadState(
            full_text=full_text,
            started_at_ms=started_at_ms,
            chars_per_second=chars_per_second,
        )
        self.turns[session_id] = state
        return state

    def get_turn(self, session_id: str) -> Optional[AudioHeadState]:
        return self.turns.get(session_id)

    def finalize_turn(self, session_id: str) -> Optional[AudioHeadState]:
        return self.turns.pop(session_id, None)

    def clear(self) -> None:
        self.turns.clear()


# Module-level singleton. The FastAPI handler will read/write this directly.
session_turns = _SessionTurnRegistry()
