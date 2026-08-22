"""Pydantic schemas for WebSocket messages, REST bodies, and tool calls.

These define the wire format between the JS client and the FastAPI server.
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# =============================================================================
# WebSocket client -> server messages
# =============================================================================


class WSStartSession(BaseModel):
    type: Literal["start_session"] = "start_session"
    paramedic_id: str
    incident_id: str
    patient_age: Optional[int] = None
    patient_sex: Optional[str] = None


class WSTranscript(BaseModel):
    """Transcribed paramedic speech (from browser Web Speech API)."""

    type: Literal["transcript"] = "transcript"
    text: str
    is_final: bool = True
    paramedic_id: str
    incident_id: str


class WSBargeIn(BaseModel):
    """Mid-sentence interruption signal from the client."""

    type: Literal["barge_in"] = "barge_in"
    played_audio_ms: int
    heard_text_index: Optional[int] = None
    session_id: str


class WSConfirm(BaseModel):
    """Verbal confirmation for a high-trust tool call."""

    type: Literal["confirm"] = "confirm"
    session_id: str
    pending_action_id: str


class WSCancel(BaseModel):
    """Cancel a pending high-trust action."""

    type: Literal["cancel"] = "cancel"
    session_id: str
    pending_action_id: str


class WSTextInput(BaseModel):
    """Keyboard input fallback (for testing without mic)."""

    type: Literal["text_input"] = "text_input"
    text: str
    paramedic_id: str
    incident_id: str


class WSCloseSession(BaseModel):
    type: Literal["close_session"] = "close_session"
    session_id: str


# =============================================================================
# WebSocket server -> client messages
# =============================================================================


class WSAssistantText(BaseModel):
    """Chunk of assistant text the LLM produced.

    `is_partial=True` means this is a streaming token chunk; `is_partial=False`
    means this is the final assembled text for the turn.
    """

    type: Literal["assistant_text"] = "assistant_text"
    text: str
    is_partial: bool = False
    session_id: str
    turn_id: str


class WSAudioChunk(BaseModel):
    """Base64-encoded PCM audio chunk from Rime (or fallback synth).

    The client decodes and plays this. `is_first=True` indicates the first
    byte of a new turn (low-latency benchmark point). `is_final=True` marks
    the last chunk.
    """

    type: Literal["audio_chunk"] = "audio_chunk"
    audio_b64: str
    sample_rate: int
    is_first: bool = False
    is_final: bool = False
    session_id: str
    turn_id: str
    text_offset_start: int = 0
    text_offset_end: int = 0


class WSToolCall(BaseModel):
    """A tool call the LLM wants to invoke. If risk_level is high, client
    must verbally confirm before execution."""

    type: Literal["tool_call"] = "tool_call"
    action_id: str
    tool: str
    args: dict[str, Any]
    risk_level: Literal["low", "medium", "high", "critical"]
    summary: str  # human-readable description for UI / voice confirmation
    session_id: str


class WSToolResult(BaseModel):
    """Result of an executed tool call, sent back to the client for context."""

    type: Literal["tool_result"] = "tool_result"
    action_id: str
    tool: str
    success: bool
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)
    session_id: str


class WSWeyaDispatch(BaseModel):
    """Notification that Weya AI dispatched a multi-channel message."""

    type: Literal["weya_dispatch"] = "weya_dispatch"
    channels: list[str]  # ["whatsapp", "twilio_pstn", "er_webhook", ...]
    payload_summary: str
    full_payload: dict[str, Any]
    session_id: str


class WSConfirmationRequest(BaseModel):
    """Server asks the client to verbally confirm a high-trust action."""

    type: Literal["confirmation_request"] = "confirmation_request"
    action_id: str
    prompt_text: str  # e.g. "Confirming: alert ER Trauma Team Alpha. Say CONFIRM or CANCEL."
    session_id: str


class WSBargeInAck(BaseModel):
    """Server acknowledges a barge-in and reports what was preserved/discarded."""

    type: Literal["barge_in_ack"] = "barge_in_ack"
    session_id: str
    heard_text: str
    discarded_text: str
    heard_chars: int
    total_chars: int
    truncation_method: str


class WSError(BaseModel):
    type: Literal["error"] = "error"
    message: str
    code: str = "internal_error"
    session_id: Optional[str] = None


class WSState(BaseModel):
    """Periodic state snapshot for the UI."""

    type: Literal["state"] = "state"
    session_id: str
    incident_id: str
    paramedic_id: str
    patient_summary: dict[str, Any] = Field(default_factory=dict)
    pending_action: Optional[dict[str, Any]] = None
    urgency_tier: Literal["calm", "elevated", "urgent", "critical"] = "calm"


class WSReady(BaseModel):
    type: Literal["ready"] = "ready"
    session_id: str
    rime_available: bool
    openrouter_available: bool
