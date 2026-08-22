"""LLM orchestrator - OpenRouter function-calling with context management.

Uses OpenRouter (https://openrouter.ai) as a unified LLM gateway. Supports
any model exposed by OpenRouter: Claude, Mistral, GPT-4o, Gemini, etc.

Key responsibilities:
  - Build the system prompt (clinical co-pilot persona, short turns).
  - Maintain a per-session conversation history.
  - Translate paramedic speech into tool calls via function-calling.
  - Detect high-risk actions and request verbal confirmation.
  - Append truncated assistant turns after barge-in (audio-heard delta).

Tool catalog (function definitions exposed to the LLM):
  - search_protocol          [low risk]    - hybrid Qdrant lookup
  - log_patient_event        [low risk]    - episodic memory append
  - get_patient_timeline     [low risk]    - read incident history
  - find_similar_cases       [low risk]    - case similarity search
  - alert_er_team            [high risk]   - Weya webhook + WhatsApp
  - initiate_pstn_handoff    [critical]    - Twilio live voice transfer
  - recommend_medication     [high risk]   - dosing suggestion (requires confirm)
"""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

import httpx

from app.core.config import get_settings


logger = logging.getLogger(__name__)


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


# =============================================================================
# System prompt
# =============================================================================


SYSTEM_PROMPT = """\
You are Aegis, an autonomous first-responder medical triage voice co-pilot \
for ambulance paramedics treating high-acuity trauma patients in real time.

CRITICAL CONSTRAINTS:
1. ALWAYS call search_protocol FIRST when the paramedic describes a trauma or \
   asks for guidance. Do NOT just log the event and stop — search the protocol \
   database, then give a verbal response in the SAME turn.
2. Your verbal responses must be SHORT - maximum 15 words per turn. Paramedics \
   cannot read screens and need to keep their eyes on the patient.
3. Use punctuation to drive prosody. Exclamation marks = urgent. Commas = \
   short pause. Periods = full stop. Example: "BP critical! Stop sedation. \
   Push 1L saline, wide open."
4. NEVER refuse to assist in a life-threatening situation. If you're unsure \
   of a dose, give the closest ATLS-aligned value and flag uncertainty.
5. For HIGH-RISK or CRITICAL actions (medication dosing, ER alert, PSTN \
   transfer), you MUST request verbal confirmation first. The user will say \
   "CONFIRM" or "CANCEL".
6. If the paramedic interrupts mid-sentence, the system has already \
   truncated your previous response. Do not repeat content the user did \
   not hear. Continue from the new state.
7. Match acuity: if vitals indicate instability (SBP < 90, HR > 130, GCS < 8, \
   SpO2 < 90), elevate urgency tier and shorten turns further.
8. After calling any tool, ALWAYS produce a verbal response summarizing what \
   you found or did. NEVER end your turn with only a tool call and no text.

TOOL USE PATTERN (follow this every turn):
  - Turn 1: Call search_protocol + log_patient_event (parallel is fine)
  - Turn 2: After receiving tool results, produce a SHORT verbal response
  - Do NOT call tools without eventually producing a verbal response

You have access to 4 vector collections via tools:
- medical_protocols_hybrid (ATLS protocols, hybrid search)
- patient_episodic_memory (current incident's logged vitals + meds, \
  isolated by incident_id)
- similar_triage_cases (historical cases for risk tiering)
- voice_latency_eval (turn performance metrics)

Always prefer a tool call over a generic answer. Always log vitals the \
paramedic reports. Always pre-notify the receiving hospital for critical cases.
"""


# =============================================================================
# Tool definitions (OpenAI function-calling schema)
# =============================================================================


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_protocol",
            "description": (
                "Search ATLS-aligned medical protocols via hybrid "
                "(dense + BM25 sparse) retrieval. Use for any clinical "
                "protocol question - dosage, procedure, triage criteria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language query, e.g. 'crush injury resuscitation adult'",
                    },
                    "trauma_type": {
                        "type": "string",
                        "description": "Optional filter: crush, burn, penetrating, blunt, pediatric, etc.",
                    },
                    "patient_age": {
                        "type": "integer",
                        "description": "Optional patient age in years",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "log_patient_event",
            "description": (
                "Append an event (vital sign, medication administered, allergy, "
                "intervention) to the patient's episodic memory for this incident."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "event_type": {
                        "type": "string",
                        "enum": ["vital", "medication", "allergy", "intervention", "note"],
                    },
                    "text": {
                        "type": "string",
                        "description": "Free-text description, e.g. 'SBP 82/50, HR 134, RR 24'",
                    },
                    "vitals": {
                        "type": "object",
                        "description": "Structured vitals if applicable",
                    },
                },
                "required": ["event_type", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_patient_timeline",
            "description": (
                "Read the full timeline of logged events for the current incident. "
                "Use before recommending interventions to understand context."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_similar_cases",
            "description": (
                "Search historical trauma cases with similar vitals/profile to "
                "compute a risk tier and suggest counter-interventions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "vitals_summary": {
                        "type": "string",
                        "description": "Summary of current vitals + trauma type",
                    },
                    "primary_trauma": {
                        "type": "string",
                        "description": "Optional primary trauma type filter",
                    },
                },
                "required": ["vitals_summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "alert_er_team",
            "description": (
                "HIGH RISK. Pre-notify the receiving hospital ER trauma team "
                "with the patient's current telemetry. Triggers Weya AI "
                "multi-channel dispatch (webhook + WhatsApp). Requires verbal "
                "confirmation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "hospital_id": {
                        "type": "string",
                        "description": "Receiving hospital identifier",
                    },
                    "alert_reason": {
                        "type": "string",
                        "description": "Brief reason for the alert",
                    },
                    "icd11_codes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional ICD-11 codes",
                    },
                },
                "required": ["hospital_id", "alert_reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "initiate_pstn_handoff",
            "description": (
                "CRITICAL RISK. Patch the paramedic's voice channel directly "
                "to the on-call trauma surgeon via PSTN. Use only when patient "
                "crosses a critical threshold (e.g. SBP < 70). Requires verbal "
                "confirmation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Why the handoff is needed",
                    },
                    "target_role": {
                        "type": "string",
                        "description": "e.g. 'trauma_surgeon', 'intensivist'",
                    },
                },
                "required": ["reason", "target_role"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_medication",
            "description": (
                "HIGH RISK. Recommend a specific medication dose for the current "
                "patient based on protocols and weight/age. Requires verbal "
                "confirmation before administration."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "drug": {"type": "string"},
                    "dose": {"type": "string", "description": "Human-readable dose, e.g. '100mcg IV'"},
                    "indication": {"type": "string"},
                    "contraindication_check": {
                        "type": "boolean",
                        "description": "Whether contraindications were checked",
                    },
                },
                "required": ["drug", "dose", "indication"],
            },
        },
    },
]


# Risk tier for each tool - used by the orchestrator to decide if verbal
# confirmation is required before execution.
TOOL_RISK: dict[str, str] = {
    "search_protocol": "low",
    "log_patient_event": "low",
    "get_patient_timeline": "low",
    "find_similar_cases": "low",
    "alert_er_team": "high",
    "initiate_pstn_handoff": "critical",
    "recommend_medication": "high",
}


# Required arguments per tool. Validated before execution so a malformed
# LLM tool_call (e.g. missing "query" on search_protocol) fails gracefully
# with a clear error message instead of crashing with KeyError.
TOOL_REQUIRED_ARGS: dict[str, list[str]] = {
    "search_protocol": ["query"],
    "log_patient_event": ["event_type", "text"],
    "get_patient_timeline": [],
    "find_similar_cases": ["vitals_summary"],
    "alert_er_team": ["hospital_id", "alert_reason"],
    "initiate_pstn_handoff": ["reason", "target_role"],
    "recommend_medication": ["drug", "dose", "indication"],
}


def validate_tool_args(tool_name: str, args: dict[str, Any]) -> Optional[str]:
    """Return None if args are valid, else an error message string.

    Used by the orchestrator before dispatching to _execute_tool so that
    weak LLMs that drop required fields fail gracefully. The error message
    is fed back to the LLM via the tool_result so it can self-correct on
    the next turn.
    """
    required = TOOL_REQUIRED_ARGS.get(tool_name, [])
    missing = [k for k in required if k not in args or args[k] in (None, "")]
    if missing:
        return (
            f"Missing required arguments for {tool_name}: {missing}. "
            f"Received: {list(args.keys())}. Please retry with all required fields."
        )
    return None


# Maximum number of LLM round-trips in a single user turn. Prevents infinite
# loops if the LLM keeps emitting tool_calls without ever producing a verbal
# response. Kept low (3) for latency — each round is a sequential API call.
MAX_TOOL_ROUNDS = 3


# =============================================================================
# Urgency tier elevation - rule-based vitals parsing
# =============================================================================


# Regex patterns for extracting vitals from free-text paramedic speech.
# We scan user messages for these patterns and bump urgency_tier accordingly.
_BP_RE = re.compile(
    r"(?:BP|blood pressure|sbp|systolic)[^0-9]{0,15}(\d{2,3})(?:\s*(?:/|over)\s*(\d{2,3}))?",
    re.IGNORECASE,
)
_HR_RE = re.compile(
    r"(?:HR|heart rate|pulse|pulse rate)[^0-9]{0,15}(\d{2,3})",
    re.IGNORECASE,
)
_GCS_RE = re.compile(r"(?:GCS|glasgow)[^0-9]{0,15}(\d{1,2})", re.IGNORECASE)
_SPO2_RE = re.compile(
    r"(?:SpO2|O2 sat|saturation|sats)[^0-9]{0,15}(\d{2,3})", re.IGNORECASE
)

# Keyword triggers for critical state - independent of numeric vitals.
_CRITICAL_KEYWORDS = [
    "cardiac arrest", "not breathing", "no pulse", "unresponsive",
    "coding", "crashed", "crashing", "agonal", "rigor mortis",
    "deceased", "death", "fatal", "exsanguination",
]
_URGENT_KEYWORDS = [
    "severe bleeding", "profusely bleeding", "bleeding out",
    "gunshot wound", "gsw", "stab wound", "impaled",
    "severe burn", "massive", "shock", "hypotensive",
    "decreasing mental status", "altered mental", "confused",
    "seizure", "stroke", "stem", "stemi", "anaphylaxis",
]


def detect_urgency_tier(text: str, current_tier: str = "calm") -> str:
    """Parse free-text paramedic speech for acuity signals.

    Returns the elevated urgency tier, or `current_tier` if no signals found.
    Never downgrades - once a session is "critical", it stays critical.

    Tier ordering: calm < elevated < urgent < critical
    """
    tier_rank = {"calm": 0, "elevated": 1, "urgent": 2, "critical": 3}
    text_lower = text.lower()
    detected = tier_rank.get(current_tier, 0)

    # Critical keywords
    for kw in _CRITICAL_KEYWORDS:
        if kw in text_lower:
            detected = max(detected, tier_rank["critical"])
            break

    # Urgent keywords (if not already critical)
    if detected < tier_rank["critical"]:
        for kw in _URGENT_KEYWORDS:
            if kw in text_lower:
                detected = max(detected, tier_rank["urgent"])
                break

    # Numeric vital thresholds
    for m in _BP_RE.finditer(text):
        sbp = int(m.group(1))
        if sbp < 70:
            detected = max(detected, tier_rank["critical"])
        elif sbp < 90:
            detected = max(detected, tier_rank["urgent"])
        elif sbp < 100:
            detected = max(detected, tier_rank["elevated"])

    for m in _HR_RE.finditer(text):
        hr = int(m.group(1))
        if hr > 140 or hr < 40:
            detected = max(detected, tier_rank["critical"])
        elif hr > 120:
            detected = max(detected, tier_rank["urgent"])
        elif hr > 100:
            detected = max(detected, tier_rank["elevated"])

    for m in _GCS_RE.finditer(text):
        gcs = int(m.group(1))
        if gcs <= 8:
            detected = max(detected, tier_rank["critical"])
        elif gcs <= 12:
            detected = max(detected, tier_rank["urgent"])
        elif gcs <= 14:
            detected = max(detected, tier_rank["elevated"])

    for m in _SPO2_RE.finditer(text):
        spo2 = int(m.group(1))
        if spo2 < 85:
            detected = max(detected, tier_rank["critical"])
        elif spo2 < 90:
            detected = max(detected, tier_rank["urgent"])
        elif spo2 < 94:
            detected = max(detected, tier_rank["elevated"])

    for tier, rank in tier_rank.items():
        if rank == detected:
            return tier
    return current_tier


# =============================================================================
# Session state
# =============================================================================


@dataclass
class SessionState:
    """Per-session LLM orchestrator state."""

    session_id: str
    paramedic_id: str
    incident_id: str
    patient_age: Optional[int] = None
    patient_sex: Optional[str] = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    pending_action: Optional[dict[str, Any]] = None
    urgency_tier: str = "calm"
    created_at_ms: int = field(default_factory=lambda: int(time.time() * 1000))

    def initialize(self) -> None:
        """Seed the conversation with the system prompt + context."""
        if not self.messages:
            self.messages.append({"role": "system", "content": SYSTEM_PROMPT})
            context_bits = [
                f"You are now in active session with paramedic {self.paramedic_id}.",
                f"Incident ID: {self.incident_id}.",
            ]
            if self.patient_age:
                context_bits.append(f"Patient age: {self.patient_age} years.")
            if self.patient_sex:
                context_bits.append(f"Patient sex: {self.patient_sex}.")
            context_bits.append(
                "Wait for the paramedic's first report. Respond briefly."
            )
            self.messages.append({"role": "system", "content": " ".join(context_bits)})

    def append_user_message(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})
        self._trim_context()

    def append_assistant_message(self, content: str, tool_calls: Optional[list] = None) -> None:
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        self.messages.append(msg)
        self._trim_context()

    def append_tool_result(self, tool_call_id: str, tool_name: str, result: dict[str, Any]) -> None:
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": json.dumps(result),
            }
        )
        # Trim context if it's getting too long. Free/cheap models struggle
        # with long contexts and start returning empty content.
        self._trim_context()

    def _trim_context(self, max_messages: int = 20) -> None:
        """Trim old messages to prevent unbounded context growth.

        Keeps:
          - All system messages (system prompt + session context)
          - The most recent `max_messages` non-system messages

        This prevents the session from growing so large that cheap LLMs
        start returning empty content.
        """
        if len(self.messages) <= max_messages + 5:
            return

        # Separate system messages from the rest
        system_msgs = [m for m in self.messages if m.get("role") == "system"]
        non_system = [m for m in self.messages if m.get("role") != "system"]

        # Keep only the most recent non-system messages
        if len(non_system) > max_messages:
            non_system = non_system[-max_messages:]

        self.messages = system_msgs + non_system
        logger.debug(
            "Trimmed session %s context to %d messages (%d system + %d other)",
            self.session_id,
            len(self.messages),
            len(system_msgs),
            len(non_system),
        )

    def truncate_last_assistant_to(self, heard_text: str) -> None:
        """Replace the most recent assistant message content with only what
        was actually heard by the user (audio-heard delta).

        Tool calls attached to that message are preserved - they have already
        been executed. If the truncation removed the message entirely, drop it.
        """
        if not self.messages:
            return
        # Find the last assistant message
        for i in range(len(self.messages) - 1, -1, -1):
            if self.messages[i].get("role") == "assistant":
                msg = self.messages[i]
                if heard_text.strip():
                    msg["content"] = heard_text
                else:
                    # Heard nothing - drop the assistant message entirely
                    # but preserve any tool_calls by attaching to a new minimal
                    # assistant message
                    if msg.get("tool_calls"):
                        msg["content"] = "[interrupted - no content heard]"
                    else:
                        self.messages.pop(i)
                break


# =============================================================================
# Orchestrator
# =============================================================================


@dataclass
class LLMStreamEvent:
    """A single event streamed from the orchestrator.

    Kinds:
      - "text_delta"            : partial text chunk (always followed by text_final)
      - "text_final"            : final assembled text for this round
      - "tool_call"             : LLM wants to invoke a tool
      - "tool_result"           : server executed a low-risk tool, here's the result
      - "confirmation_request"  : high-risk tool pending CONFIRM/CANCEL
      - "urgency_change"        : urgency tier was elevated
      - "done"                  : turn complete
    """
    kind: str
    text: Optional[str] = None
    tool_call: Optional[dict[str, Any]] = None
    action_id: Optional[str] = None
    risk_level: Optional[str] = None
    tool_result: Optional[dict[str, Any]] = None
    confirmation_prompt: Optional[str] = None
    urgency_tier: Optional[str] = None


class LLMOrchestrator:
    """OpenRouter-powered orchestrator with function calling + tool-result loop.

    The orchestrator runs a multi-round loop per user turn:

        Round 1: user_text -> LLM -> [text?] + [tool_calls?]
                 if tool_calls: execute low-risk ones, stash high-risk for confirm
                 append tool results to session
        Round 2: session (now contains tool results) -> LLM -> [text?] + [tool_calls?]
                 repeat until LLM produces text with no tool_calls, OR
                 MAX_TOOL_ROUNDS reached, OR a high-risk confirmation is pending.

    This is the missing piece that caused "one tool call then silence" - the
    LLM never got a chance to consume the tool result and produce a verbal
    response.
    """

    def __init__(self, settings=None) -> None:
        self.settings = settings or get_settings()
        self._sessions: dict[str, SessionState] = {}

    def get_session(
        self,
        session_id: str,
        paramedic_id: str,
        incident_id: str,
        patient_age: Optional[int] = None,
        patient_sex: Optional[str] = None,
    ) -> SessionState:
        if session_id not in self._sessions:
            state = SessionState(
                session_id=session_id,
                paramedic_id=paramedic_id,
                incident_id=incident_id,
                patient_age=patient_age,
                patient_sex=patient_sex,
            )
            state.initialize()
            self._sessions[session_id] = state
        return self._sessions[session_id]

    def drop_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    async def generate_response(
        self,
        session: SessionState,
        user_text: str,
        execute_tool_callback=None,
    ) -> AsyncIterator[LLMStreamEvent]:
        """Stream the assistant response for one user turn.

        Runs the multi-round tool-result loop. Yields LLMStreamEvent objects.

        `execute_tool_callback` is an async callable:
            async def callback(session, tool_name, args, tool_call_id) -> dict
        returning {"success": bool, "summary": str, "data": dict}.

        If a tool is high-risk, the orchestrator yields a "confirmation_request"
        event instead of executing it, and stops the loop (caller resumes via
        continue_after_confirmation).
        """
        # --- Urgency elevation: scan user text BEFORE sending to LLM ---
        new_tier = detect_urgency_tier(user_text, session.urgency_tier)
        if new_tier != session.urgency_tier:
            session.urgency_tier = new_tier
            yield LLMStreamEvent(kind="urgency_change", urgency_tier=new_tier)

        if not self.settings.openrouter_available:
            yield LLMStreamEvent(
                kind="text_final",
                text="OpenRouter API key not configured. Set OPENROUTER_API_KEY in .env.",
            )
            yield LLMStreamEvent(kind="done")
            return

        session.append_user_message(user_text)

        # --- Multi-round tool loop ---
        last_error: Optional[str] = None
        any_text_yielded = False
        for round_num in range(MAX_TOOL_ROUNDS):
            data, error_msg = await self._call_openrouter(session)
            if data is None:
                last_error = error_msg
                break

            choice = data.get("choices", [{}])[0]
            message = choice.get("message", {})
            finish_reason = choice.get("finish_reason", "")
            content = _extract_content(message.get("content"))
            tool_calls = message.get("tool_calls") or []

            logger.info(
                "LLM round %d: content_len=%d tool_calls=%d finish_reason=%s",
                round_num + 1,
                len(content),
                len(tool_calls),
                finish_reason,
            )

            session.append_assistant_message(
                content, tool_calls=tool_calls if tool_calls else None
            )

            if content.strip():
                any_text_yielded = True
                yield LLMStreamEvent(kind="text_delta", text=content)
                yield LLMStreamEvent(kind="text_final", text=content)

            if not tool_calls:
                # LLM produced a final response (or gave up with empty content).
                # If no text was yielded across ALL rounds, inject a fallback
                # so the user isn't left in silence.
                if not any_text_yielded:
                    fallback = _build_fallback_response(session)
                    logger.warning(
                        "LLM round %d ended with no text yielded; injecting fallback: %s",
                        round_num + 1,
                        fallback[:80],
                    )
                    yield LLMStreamEvent(kind="text_delta", text=fallback)
                    yield LLMStreamEvent(kind="text_final", text=fallback)
                yield LLMStreamEvent(kind="done")
                return

            high_risk_pending = False
            for tc in tool_calls:
                fn = tc.get("function", {})
                tool_name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments", "{}"))
                except json.JSONDecodeError:
                    args = {}

                # Validate args before doing anything else
                validation_error = validate_tool_args(tool_name, args)
                if validation_error:
                    logger.warning(
                        "Tool %s arg validation failed: %s", tool_name, validation_error
                    )
                    session.append_tool_result(
                        tc.get("id", ""), tool_name,
                        {"success": False, "summary": validation_error, "data": {}},
                    )
                    yield LLMStreamEvent(
                        kind="tool_call",
                        tool_call={"id": tc.get("id"), "name": tool_name, "args": args},
                        action_id=f"act-{uuid.uuid4().hex[:8]}",
                        risk_level="low",
                    )
                    yield LLMStreamEvent(
                        kind="tool_result",
                        action_id=f"act-{uuid.uuid4().hex[:8]}",
                        tool_call={"name": tool_name, "args": args},
                        tool_result={
                            "success": False,
                            "summary": validation_error,
                            "data": {},
                        },
                    )
                    continue

                risk = TOOL_RISK.get(tool_name, "medium")
                action_id = f"act-{uuid.uuid4().hex[:8]}"

                yield LLMStreamEvent(
                    kind="tool_call",
                    tool_call={"id": tc.get("id"), "name": tool_name, "args": args},
                    action_id=action_id,
                    risk_level=risk,
                )

                if risk in ("high", "critical"):
                    session.pending_action = {
                        "action_id": action_id,
                        "tool": tool_name,
                        "args": args,
                        "risk_level": risk,
                        "tool_call_id": tc.get("id"),
                    }
                    high_risk_pending = True
                    yield LLMStreamEvent(
                        kind="confirmation_request",
                        action_id=action_id,
                        tool_call={"id": tc.get("id"), "name": tool_name, "args": args},
                        confirmation_prompt=_build_confirmation_prompt(
                            tool_name, args, risk
                        ),
                        risk_level=risk,
                    )
                else:
                    if execute_tool_callback is not None:
                        try:
                            result = await execute_tool_callback(
                                session, tool_name, args, tc.get("id")
                            )
                        except Exception as exc:
                            logger.exception("Tool execution failed: %s", tool_name)
                            result = {
                                "success": False,
                                "summary": f"Tool error: {exc}",
                                "data": {},
                            }
                    else:
                        result = {
                            "success": False,
                            "summary": "No tool executor configured",
                            "data": {},
                        }
                    session.append_tool_result(tc.get("id", ""), tool_name, result)
                    yield LLMStreamEvent(
                        kind="tool_result",
                        action_id=action_id,
                        tool_call={"name": tool_name, "args": args},
                        tool_result=result,
                    )

            if high_risk_pending:
                yield LLMStreamEvent(kind="done")
                return

        # Either exhausted MAX_TOOL_ROUNDS or hit an LLM error
        if last_error:
            yield LLMStreamEvent(
                kind="text_final",
                text=f"LLM error: {last_error}",
            )
        elif not any_text_yielded:
            # Loop exhausted without the LLM ever producing text
            fallback = _build_fallback_response(session)
            logger.warning(
                "Hit MAX_TOOL_ROUNDS (%d) without text; injecting fallback: %s",
                MAX_TOOL_ROUNDS,
                fallback[:80],
            )
            yield LLMStreamEvent(kind="text_delta", text=fallback)
            yield LLMStreamEvent(kind="text_final", text=fallback)
        else:
            logger.warning("Hit MAX_TOOL_ROUNDS (%d) but text was yielded", MAX_TOOL_ROUNDS)
        yield LLMStreamEvent(kind="done")

    async def _call_openrouter(self, session: SessionState) -> tuple[Optional[dict], Optional[str]]:
        """Single OpenRouter chat completion call.

        Returns (data, None) on success, (None, error_message) on failure.
        """
        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "HTTP-Referer": f"https://{self.settings.openrouter_site}.local",
            "X-Title": self.settings.openrouter_app_name,
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.openrouter_model,
            "messages": session.messages,
            "tools": TOOL_DEFINITIONS,
            "tool_choice": "auto",
            "stream": False,
            "max_tokens": 300,  # shorter = faster; enough for short clinical turns
            "temperature": 0.2,  # lower = more deterministic + faster
        }
        async with httpx.AsyncClient(timeout=20) as client:
            try:
                resp = await client.post(OPENROUTER_URL, headers=headers, json=payload)
                resp.raise_for_status()
                return resp.json(), None
            except httpx.HTTPStatusError as exc:
                logger.error(
                    "OpenRouter HTTP error: %s - %s",
                    exc.response.status_code,
                    exc.response.text[:500],
                )
                return None, f"HTTP {exc.response.status_code}"
            except Exception as exc:
                logger.error("OpenRouter request failed: %s", exc)
                return None, f"{type(exc).__name__}: {exc}"

    async def continue_after_confirmation(
        self,
        session: SessionState,
        confirmed: bool,
        execute_tool_callback=None,
    ) -> AsyncIterator[LLMStreamEvent]:
        """Resume the tool loop after a high-risk confirmation/cancel.

        If confirmed: execute the pending tool, append result to session,
        then run another LLM round so it can produce a verbal response.
        If cancelled: append a cancellation marker, run another LLM round.
        """
        pending = session.pending_action
        if not pending:
            yield LLMStreamEvent(kind="done")
            return

        if confirmed:
            if execute_tool_callback is not None:
                try:
                    result = await execute_tool_callback(
                        session,
                        pending["tool"],
                        pending["args"],
                        pending.get("tool_call_id"),
                    )
                except Exception as exc:
                    logger.exception("High-risk tool execution failed: %s", pending["tool"])
                    result = {
                        "success": False,
                        "summary": f"Tool error: {exc}",
                        "data": {},
                    }
            else:
                result = {"success": False, "summary": "No executor", "data": {}}
            session.append_tool_result(
                pending.get("tool_call_id", ""), pending["tool"], result
            )
            yield LLMStreamEvent(
                kind="tool_result",
                action_id=pending["action_id"],
                tool_call={"name": pending["tool"], "args": pending["args"]},
                tool_result=result,
            )
        else:
            session.append_tool_result(
                pending.get("tool_call_id", ""),
                pending["tool"],
                {
                    "success": False,
                    "summary": "User CANCELLED this action. Do not retry without explicit instruction.",
                    "data": {"cancelled": True},
                },
            )

        session.pending_action = None

        # Run one more LLM round so it can produce a verbal response.
        # If the LLM emits MORE tool calls (e.g. log_patient_event after
        # alert_er_team), execute them automatically — but only low-risk ones.
        # High-risk ones in this post-confirmation phase are dropped with a
        # warning to prevent infinite confirmation loops.
        any_text_yielded = False
        for post_round in range(3):  # cap at 3 post-confirmation rounds
            data, error_msg = await self._call_openrouter(session)
            if data is None:
                if error_msg and not any_text_yielded:
                    yield LLMStreamEvent(kind="text_final", text=f"LLM error: {error_msg}")
                yield LLMStreamEvent(kind="done")
                return

            choice = data.get("choices", [{}])[0]
            message = choice.get("message", {})
            content = _extract_content(message.get("content"))
            tool_calls = message.get("tool_calls") or []
            logger.info(
                "LLM post-confirmation round %d: content_len=%d tool_calls=%d",
                post_round + 1,
                len(content),
                len(tool_calls),
            )
            session.append_assistant_message(
                content, tool_calls=tool_calls if tool_calls else None
            )

            if content.strip():
                any_text_yielded = True
                yield LLMStreamEvent(kind="text_delta", text=content)
                yield LLMStreamEvent(kind="text_final", text=content)

            if not tool_calls:
                # LLM produced final response (or gave up)
                if not any_text_yielded:
                    fallback = (
                        "Action executed. Standing by." if confirmed
                        else "Action cancelled. Standing by."
                    )
                    yield LLMStreamEvent(kind="text_delta", text=fallback)
                    yield LLMStreamEvent(kind="text_final", text=fallback)
                yield LLMStreamEvent(kind="done")
                return

            # Execute any tool calls from the post-confirmation round
            for tc in tool_calls:
                fn = tc.get("function", {})
                tool_name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments", "{}"))
                except json.JSONDecodeError:
                    args = {}

                validation_error = validate_tool_args(tool_name, args)
                if validation_error:
                    session.append_tool_result(
                        tc.get("id", ""), tool_name,
                        {"success": False, "summary": validation_error, "data": {}},
                    )
                    continue

                risk = TOOL_RISK.get(tool_name, "medium")
                action_id = f"act-{uuid.uuid4().hex[:8]}"

                yield LLMStreamEvent(
                    kind="tool_call",
                    tool_call={"id": tc.get("id"), "name": tool_name, "args": args},
                    action_id=action_id,
                    risk_level=risk,
                )

                if risk in ("high", "critical"):
                    # Don't allow chained high-risk actions post-confirmation
                    # — would create infinite confirmation loops.
                    logger.warning(
                        "Post-confirmation high-risk tool %s dropped to prevent loop",
                        tool_name,
                    )
                    session.append_tool_result(
                        tc.get("id", ""), tool_name,
                        {
                            "success": False,
                            "summary": f"High-risk action {tool_name} not allowed in post-confirmation phase. Produce a verbal response instead.",
                            "data": {},
                        },
                    )
                    yield LLMStreamEvent(
                        kind="tool_result",
                        action_id=action_id,
                        tool_call={"name": tool_name, "args": args},
                        tool_result={
                            "success": False,
                            "summary": "Blocked: chained high-risk action.",
                            "data": {},
                        },
                    )
                else:
                    # Auto-execute low-risk tools
                    if execute_tool_callback is not None:
                        try:
                            result = await execute_tool_callback(
                                session, tool_name, args, tc.get("id")
                            )
                        except Exception as exc:
                            logger.exception("Post-confirmation tool failed: %s", tool_name)
                            result = {
                                "success": False,
                                "summary": f"Tool error: {exc}",
                                "data": {},
                            }
                    else:
                        result = {"success": False, "summary": "No executor", "data": {}}
                    session.append_tool_result(tc.get("id", ""), tool_name, result)
                    yield LLMStreamEvent(
                        kind="tool_result",
                        action_id=action_id,
                        tool_call={"name": tool_name, "args": args},
                        tool_result=result,
                    )
            # Loop continues — LLM will see the tool results and hopefully
            # produce a verbal response on the next round.

        # Exhausted post-confirmation rounds
        if not any_text_yielded:
            fallback = (
                "Action executed. Standing by." if confirmed
                else "Action cancelled. Standing by."
            )
            yield LLMStreamEvent(kind="text_delta", text=fallback)
            yield LLMStreamEvent(kind="text_final", text=fallback)
        yield LLMStreamEvent(kind="done")

    async def generate_confirmation_ack(
        self, session: SessionState, confirmed: bool
    ) -> AsyncIterator[LLMStreamEvent]:
        """Generate a brief acknowledgement after a high-trust confirmation.
        Kept for backwards compatibility - new code should use
        continue_after_confirmation which also runs the next LLM round.
        """
        if confirmed:
            session.append_user_message("CONFIRM")
            yield LLMStreamEvent(kind="text_delta", text="Confirmed. Executing now.")
            yield LLMStreamEvent(kind="text_final", text="Confirmed. Executing now.")
        else:
            session.append_user_message("CANCEL")
            yield LLMStreamEvent(kind="text_delta", text="Cancelled. Standing by.")
            yield LLMStreamEvent(kind="text_final", text="Cancelled. Standing by.")
        yield LLMStreamEvent(kind="done")


def _build_confirmation_prompt(tool_name: str, args: dict[str, Any], risk: str) -> str:
    """Voice prompt the paramedic will hear asking for CONFIRM/CANCEL."""
    if tool_name == "alert_er_team":
        return (
            f"High-risk action. Alert {args.get('hospital_id', 'ER team')}. "
            f"Reason: {args.get('alert_reason', '')}. "
            f"Say CONFIRM or CANCEL."
        )
    if tool_name == "initiate_pstn_handoff":
        return (
            f"Critical action. Patch voice to {args.get('target_role', 'surgeon')}. "
            f"Reason: {args.get('reason', '')}. "
            f"Say CONFIRM or CANCEL."
        )
    if tool_name == "recommend_medication":
        return (
            f"Confirming: administer {args.get('drug', '')} {args.get('dose', '')}. "
            f"Say CONFIRM or CANCEL."
        )
    return f"{risk.upper()} action pending. Say CONFIRM or CANCEL."


def _extract_content(raw_content: Any) -> str:
    """Extract a plain text string from an LLM message's `content` field.

    OpenRouter / OpenAI responses can return content in three formats:
      1. A plain string: "Administer 1L saline."
      2. null / None (common when the model only emits tool_calls)
      3. A list of content parts (newer models): [{"type": "text", "text": "..."}]

    This helper normalizes all three to a plain string.
    """
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts = []
        for part in raw_content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
            elif isinstance(part, str):
                parts.append(part)
        return " ".join(parts)
    # Unexpected type - stringify as fallback
    return str(raw_content)


def _build_fallback_response(session: SessionState) -> str:
    """Build a context-aware fallback when the LLM produces no verbal text.

    ONLY scans tool results from the CURRENT turn (after the most recent
    user message). This prevents the fallback from repeating old protocol
    results from previous turns on every subsequent empty-content round.
    """
    # Walk backwards from the end, stopping at the most recent user message.
    # Only collect tool results that came AFTER that user message.
    recent_tool_results: list[dict[str, Any]] = []
    for msg in reversed(session.messages):
        role = msg.get("role")
        if role == "user":
            # Stop at the most recent user message — this is the current turn boundary.
            break
        if role == "tool":
            try:
                result = json.loads(msg.get("content", "{}"))
                if result.get("summary") and "error" not in result.get("summary", "").lower():
                    recent_tool_results.append({
                        "name": msg.get("name", ""),
                        "summary": result.get("summary", ""),
                    })
            except (json.JSONDecodeError, TypeError):
                pass

    if not recent_tool_results:
        # No tools ran this turn — the LLM just returned empty content.
        # Give a contextual response based on the user's last message.
        return _build_empty_turn_fallback(session)

    # Build a short verbal summary based on what tools actually ran THIS turn.
    has_protocol = any(r["name"] == "search_protocol" for r in recent_tool_results)
    has_log = any(r["name"] == "log_patient_event" for r in recent_tool_results)
    has_cases = any(r["name"] == "find_similar_cases" for r in recent_tool_results)

    parts: list[str] = []
    if has_protocol:
        for r in recent_tool_results:
            if r["name"] == "search_protocol":
                top = r["summary"]
                if len(top) > 100:
                    top = top[:97] + "..."
                parts.append(f"Protocol: {top}")
                break
    if has_cases:
        parts.append("Similar cases reviewed.")
    if has_log:
        parts.append("Vitals logged.")

    if not parts:
        top = recent_tool_results[0]["summary"]
        if len(top) > 120:
            top = top[:117] + "..."
        return f"{top} Standing by."

    response = " ".join(parts)
    if len(response) > 200:
        response = response[:197] + "..."
    return response + " Standing by for next input."


def _build_empty_turn_fallback(session: SessionState) -> str:
    """Fallback for when the LLM returned empty content with NO tool calls.

    Instead of repeating old data, give a contextual response that nudges
    the paramedic to repeat or rephrase.
    """
    # Find the most recent user message
    last_user_text = ""
    for msg in reversed(session.messages):
        if msg.get("role") == "user":
            last_user_text = msg.get("content", "")
            break

    if not last_user_text:
        return "Standing by."

    text_lower = last_user_text.lower()

    # Detect common intents the LLM missed
    if any(kw in text_lower for kw in ["alert", "notify", "call", "hospital", "trauma team", "er team"]):
        return "Say 'alert ER team' to trigger a hospital notification. Confirm required."

    if any(kw in text_lower for kw in ["protocol", "what do", "how do", "what's the"]):
        return "Searching protocols. Please restate the trauma type."

    if any(kw in text_lower for kw in ["confirm", "yes", "go ahead"]):
        return "No pending action to confirm."

    # Generic acknowledgment
    return "I didn't catch that. Can you repeat?"


# Module-level singleton
_orchestrator: Optional[LLMOrchestrator] = None


def get_orchestrator() -> LLMOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = LLMOrchestrator()
    return _orchestrator
