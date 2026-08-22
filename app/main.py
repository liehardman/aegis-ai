"""FastAPI orchestration core - HTTP REST + WebSocket handlers.

Endpoints:
  GET  /                 - static client UI
  GET  /api/health       - liveness probe
  GET  /api/capabilities - report which integrations are configured
  GET  /api/sessions     - list active sessions
  POST /api/sessions     - create a new session
  GET  /api/audit        - Weya dispatch audit log
  GET  /api/latency      - latency stats from Qdrant eval collection

WebSocket:
  /ws/voice?session_id=...  - bidirectional voice + control channel
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from app.core.audio_tracker import (
    DEFAULT_CHARS_PER_SECOND,
    resolve_barge_in,
    session_turns,
)
from app.core.config import get_settings
from app.models.schemas import (
    WSBargeIn,
    WSCancel,
    WSCloseSession,
    WSConfirm,
    WSError,
    WSReady,
    WSStartSession,
    WSTextInput,
    WSTranscript,
)
from app.services.llm_orchestrator import get_orchestrator
from app.services.qdrant_service import get_qdrant, reset_qdrant_for_tests
from app.services.rime_service import get_rime
from app.services.weya_service import get_weya


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# =============================================================================
# App lifecycle
# =============================================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize services on startup."""
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    logger.info("Aegis starting up. Qdrant mode=%s", settings.qdrant_mode)
    # Initialize Qdrant (in-memory mode is instant; docker/cloud needs net)
    try:
        await get_qdrant()
        logger.info("Qdrant ready.")
    except Exception as exc:
        logger.error("Qdrant init failed: %s", exc)
    # Report integration status
    logger.info(
        "Integration status: openrouter=%s rime=%s weya_simulated=%s",
        settings.openrouter_available,
        settings.rime_available,
        settings.weya_simulated,
    )
    yield
    logger.info("Aegis shutting down.")


app = FastAPI(title="Aegis Voice", version="0.1.0", lifespan=lifespan)


# Static files (client UI)
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# =============================================================================
# REST endpoints
# =============================================================================


@app.get("/")
async def index() -> HTMLResponse:
    """Serve the client UI."""
    index_path = STATIC_DIR / "index.html"
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "service": "aegis-voice", "version": "0.1.0"}


@app.get("/api/capabilities")
async def capabilities() -> dict[str, Any]:
    s = get_settings()
    return {
        "openrouter_available": s.openrouter_available,
        "openrouter_model": s.openrouter_model,
        "rime_available": s.rime_available,
        "rime_model": s.rime_model,
        "rime_voice": s.rime_voice,
        "qdrant_mode": s.qdrant_mode,
        "weya_simulated": s.weya_simulated,
        "twilio_configured": s.twilio_configured,
        "whatsapp_configured": s.whatsapp_configured,
    }


@app.get("/api/audit")
async def audit(incident_id: Optional[str] = None) -> dict[str, Any]:
    weya = get_weya()
    return {"dispatches": weya.get_audit_log(incident_id=incident_id)}


@app.get("/api/latency")
async def latency(incident_id: Optional[str] = None) -> dict[str, Any]:
    try:
        qdrant = await get_qdrant()
        stats = await qdrant.get_latency_stats(incident_id=incident_id)
        return {"stats": stats}
    except Exception as exc:
        return {"error": str(exc)}


@app.post("/api/sessions")
async def create_session(
    paramedic_id: str,
    incident_id: str,
    patient_age: Optional[int] = None,
    patient_sex: Optional[str] = None,
) -> dict[str, Any]:
    session_id = f"sess-{uuid.uuid4().hex[:12]}"
    orch = get_orchestrator()
    orch.get_session(
        session_id=session_id,
        paramedic_id=paramedic_id,
        incident_id=incident_id,
        patient_age=patient_age,
        patient_sex=patient_sex,
    )
    return {
        "session_id": session_id,
        "paramedic_id": paramedic_id,
        "incident_id": incident_id,
    }


@app.delete("/api/sessions/{session_id}")
async def close_session(session_id: str) -> dict[str, Any]:
    orch = get_orchestrator()
    orch.drop_session(session_id)
    session_turns.finalize_turn(session_id)
    return {"closed": session_id}


@app.post("/api/admin/reset-qdrant")
async def admin_reset_qdrant() -> dict[str, Any]:
    """Test/admin endpoint: wipe and re-seed Qdrant."""
    await reset_qdrant_for_tests()
    return {"status": "reset"}


# =============================================================================
# WebSocket handler - the main voice channel
# =============================================================================


@app.websocket("/ws/voice")
async def ws_voice(websocket: WebSocket):
    """Bidirectional voice + control channel.

    Client -> Server messages (see app/models/schemas.py for schemas):
      - start_session
      - transcript        (paramedic speech, transcribed by browser Web Speech)
      - text_input        (keyboard fallback)
      - barge_in          (mid-sentence interruption)
      - confirm           (verbal CONFIRM for a high-risk action)
      - cancel            (verbal CANCEL)
      - close_session

    Server -> Client messages:
      - ready             (initial capabilities + session_id echo)
      - assistant_text    (LLM text delta + final)
      - audio_chunk       (base64 PCM from Rime OR empty for browser synth)
      - tool_call         (LLM wants to invoke a tool)
      - tool_result       (server executed a tool)
      - confirmation_request (high-risk action pending CONFIRM/CANCEL)
      - barge_in_ack      (server truncated state, reporting what was preserved)
      - weya_dispatch     (multi-channel Weya AI action fired)
      - state             (periodic session snapshot)
      - error
    """
    await websocket.accept()
    settings = get_settings()
    session_id: Optional[str] = None

    try:
        # Wait for start_session
        first = await websocket.receive_json()
        if first.get("type") != "start_session":
            await _send_error(websocket, "Expected start_session first.", session_id)
            await websocket.close()
            return
        start = WSStartSession(**first)
        session_id = f"sess-{uuid.uuid4().hex[:12]}"
        orch = get_orchestrator()
        session = orch.get_session(
            session_id=session_id,
            paramedic_id=start.paramedic_id,
            incident_id=start.incident_id,
            patient_age=start.patient_age,
            patient_sex=start.patient_sex,
        )

        await websocket.send_text(
            WSReady(
                session_id=session_id,
                rime_available=settings.rime_available,
                openrouter_available=settings.openrouter_available,
            ).model_dump_json()
        )
        await _send_state(websocket, session)

        # Main loop
        while True:
            msg = await websocket.receive_json()
            mtype = msg.get("type")
            if mtype == "transcript" or mtype == "text_input":
                if mtype == "transcript":
                    parsed = WSTranscript(**msg)
                else:
                    parsed = WSTextInput(**msg)
                # If there's an in-flight turn, treat this as a barge-in too
                in_flight = session_turns.get_turn(session_id)
                if in_flight and not in_flight.finalized:
                    await _handle_barge_in(
                        websocket,
                        session_id,
                        played_audio_ms=in_flight.started_at_ms,
                        heard_text_index=in_flight.heard_text_index,
                    )
                await _handle_user_input(websocket, session, parsed.text)
            elif mtype == "barge_in":
                bi = WSBargeIn(**msg)
                await _handle_barge_in(
                    websocket,
                    session_id,
                    played_audio_ms=bi.played_audio_ms,
                    heard_text_index=bi.heard_text_index,
                )
            elif mtype == "confirm":
                confirm = WSConfirm(**msg)
                await _handle_confirm(websocket, session, confirm.pending_action_id, confirmed=True)
            elif mtype == "cancel":
                cancel = WSCancel(**msg)
                await _handle_confirm(websocket, session, cancel.pending_action_id, confirmed=False)
            elif mtype == "close_session":
                close = WSCloseSession(**msg)
                logger.info("Closing session %s", close.session_id)
                break
            else:
                await _send_error(websocket, f"Unknown message type: {mtype}", session_id)

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected for session %s", session_id)
    except Exception as exc:
        logger.exception("WebSocket handler error")
        await _send_error(websocket, str(exc), session_id)
    finally:
        if session_id:
            session_turns.finalize_turn(session_id)
            # Keep the LLM session around for potential reconnect / debugging
            # but you could call orch.drop_session(session_id) here.


# =============================================================================
# Handler helpers
# =============================================================================


async def _send_error(ws: WebSocket, message: str, session_id: Optional[str]) -> None:
    err = WSError(message=message, session_id=session_id)
    await ws.send_text(err.model_dump_json())


async def _send_state(ws: WebSocket, session: Any) -> None:
    from app.models.schemas import WSState

    state = WSState(
        session_id=session.session_id,
        incident_id=session.incident_id,
        paramedic_id=session.paramedic_id,
        urgency_tier=session.urgency_tier,
        pending_action=session.pending_action,
    )
    await ws.send_text(state.model_dump_json())


async def _handle_user_input(ws: WebSocket, session: Any, text: str) -> None:
    """Process a paramedic utterance end-to-end.

    1. Stream LLM response via OpenRouter (with multi-round tool loop).
    2. Low-risk tools auto-execute via _execute_tool callback.
    3. High-risk tools yield a confirmation_request; loop pauses.
    4. When LLM produces final text, stream Rime TTS.
    5. Track playback head state for barge-in recovery.
    6. Log turn latency to Qdrant eval collection.
    """
    orch = get_orchestrator()
    rime = get_rime()
    qdrant = None
    try:
        qdrant = await get_qdrant()
    except Exception as exc:
        logger.warning("Qdrant unavailable during turn: %s", exc)

    turn_id = f"turn-{uuid.uuid4().hex[:8]}"
    t_start = time.time()
    full_response_text = ""

    async for event in orch.generate_response(
        session, text, execute_tool_callback=_execute_tool
    ):
        if event.kind == "urgency_change":
            # Push the updated urgency tier to the client immediately
            await _send_state(ws, session)
        elif event.kind == "text_delta":
            full_response_text += event.text or ""
            await ws.send_text(
                json.dumps(
                    {
                        "type": "assistant_text",
                        "text": event.text,
                        "is_partial": True,
                        "session_id": session.session_id,
                        "turn_id": turn_id,
                    }
                )
            )
        elif event.kind == "text_final":
            await ws.send_text(
                json.dumps(
                    {
                        "type": "assistant_text",
                        "text": event.text,
                        "is_partial": False,
                        "session_id": session.session_id,
                        "turn_id": turn_id,
                    }
                )
            )
        elif event.kind == "tool_call":
            tool_name = event.tool_call["name"]
            tool_args = event.tool_call["args"]
            risk = event.risk_level or "medium"
            await ws.send_text(
                json.dumps(
                    {
                        "type": "tool_call",
                        "action_id": event.action_id,
                        "tool": tool_name,
                        "args": tool_args,
                        "risk_level": risk,
                        "summary": _summarize_tool_call(tool_name, tool_args),
                        "session_id": session.session_id,
                    }
                )
            )
        elif event.kind == "tool_result":
            # Result of a low-risk auto-executed tool (or a validation failure)
            result = event.tool_result or {}
            tool_name = event.tool_call["name"] if event.tool_call else ""
            await ws.send_text(
                json.dumps(
                    {
                        "type": "tool_result",
                        "action_id": event.action_id,
                        "tool": tool_name,
                        "success": result.get("success", True),
                        "summary": result.get("summary", ""),
                        "data": result.get("data", {}),
                        "session_id": session.session_id,
                    }
                )
            )
            # If the tool result includes a Weya dispatch payload, fire a
            # weya_dispatch event so the UI renders it in the multi-channel panel.
            if isinstance(result.get("data"), dict) and result["data"].get("_weya_dispatch"):
                wd = result["data"]["_weya_dispatch"]
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "weya_dispatch",
                            "channels": wd["channels"],
                            "payload_summary": wd["payload_summary"],
                            "full_payload": wd["full_payload"],
                            "session_id": session.session_id,
                        }
                    )
                )
        elif event.kind == "confirmation_request":
            # Only set pending_action from the event if it includes tool_call
            # data. The orchestrator may have already set it internally.
            if event.tool_call:
                session.pending_action = {
                    "action_id": event.action_id,
                    "tool": event.tool_call.get("name", ""),
                    "args": event.tool_call.get("args", {}),
                    "risk_level": event.risk_level or "high",
                    "tool_call_id": event.tool_call.get("id"),
                }
            await ws.send_text(
                json.dumps(
                    {
                        "type": "confirmation_request",
                        "action_id": event.action_id,
                        "prompt_text": event.confirmation_prompt,
                        "session_id": session.session_id,
                    }
                )
            )
        elif event.kind == "done":
            break

    # Stream Rime TTS for the final text (if any)
    t_llm_done = time.time()
    if full_response_text.strip():
        await _stream_tts(ws, session, turn_id, full_response_text)

    t_tts_done = time.time()

    # Log latency to Qdrant
    if qdrant is not None:
        try:
            await qdrant.log_turn_latency(
                incident_id=session.incident_id,
                turn_id=turn_id,
                stt_ms=int(0),
                llm_ms=int((t_llm_done - t_start) * 1000),
                tts_ms=int((t_tts_done - t_llm_done) * 1000),
                network_ms=0,
                total_ms=int((t_tts_done - t_start) * 1000),
                barge_in=False,
                text_summary=full_response_text[:200],
            )
        except Exception as exc:
            logger.warning("Failed to log turn latency: %s", exc)

    await _send_state(ws, session)


async def _stream_tts(ws: WebSocket, session: Any, turn_id: str, text: str) -> None:
    """Stream audio chunks for `text` via Rime (or browser fallback)."""
    rime = get_rime()
    t_first_byte = None
    # Start an in-flight turn for barge-in tracking
    session_turns.start_turn(
        session_id=session.session_id,
        full_text=text,
        started_at_ms=int(time.time() * 1000),
        chars_per_second=DEFAULT_CHARS_PER_SECOND,
    )

    async for chunk in rime.stream_speech(text):
        if t_first_byte is None and chunk.is_first:
            t_first_byte = time.time()
        await ws.send_text(
            json.dumps(
                {
                    "type": "audio_chunk",
                    "audio_b64": chunk.audio_b64,
                    "sample_rate": chunk.sample_rate,
                    "is_first": chunk.is_first,
                    "is_final": chunk.is_final,
                    "session_id": session.session_id,
                    "turn_id": turn_id,
                    "text_offset_start": chunk.text_offset_start,
                    "text_offset_end": chunk.text_offset_end,
                    "browser_fallback": chunk.browser_fallback,
                    "fallback_text": chunk.fallback_text,
                    "audio_format": chunk.audio_format,
                }
            )
        )
    # Finalize the in-flight turn (no truncation unless barge_in happens)
    turn_state = session_turns.get_turn(session.session_id)
    if turn_state:
        turn_state.heard_text_index = len(text)
        turn_state.finalized = True


async def _handle_barge_in(
    ws: WebSocket,
    session_id: str,
    played_audio_ms: int,
    heard_text_index: Optional[int],
) -> None:
    """Truncate the in-flight assistant turn to what the user actually heard."""
    turn_state = session_turns.get_turn(session_id)
    if not turn_state:
        await ws.send_text(
            json.dumps(
                {
                    "type": "barge_in_ack",
                    "session_id": session_id,
                    "heard_text": "",
                    "discarded_text": "",
                    "heard_chars": 0,
                    "total_chars": 0,
                    "truncation_method": "no_active_turn",
                }
            )
        )
        return

    result = resolve_barge_in(
        full_text=turn_state.full_text,
        played_audio_ms=played_audio_ms,
        heard_text_index=heard_text_index,
        chars_per_second=turn_state.chars_per_second,
    )

    # Update the LLM session: replace last assistant message with heard_text only
    orch = get_orchestrator()
    session = orch._sessions.get(session_id)  # noqa: SLF001 - internal access
    if session:
        session.truncate_last_assistant_to(result.heard_text)

    # Log barge-in to latency collection
    try:
        qdrant = await get_qdrant()
        await qdrant.log_turn_latency(
            incident_id=session.incident_id if session else "unknown",
            turn_id="barge_in",
            stt_ms=0,
            llm_ms=0,
            tts_ms=0,
            network_ms=0,
            total_ms=0,
            barge_in=True,
            barge_in_played_audio_ms=played_audio_ms,
            text_summary=f"HEARD: {result.heard_text} | DISCARDED: {result.discarded_text}",
        )
    except Exception as exc:
        logger.warning("Failed to log barge-in: %s", exc)

    # Finalize the turn
    session_turns.finalize_turn(session_id)

    await ws.send_text(
        json.dumps(
            {
                "type": "barge_in_ack",
                "session_id": session_id,
                "heard_text": result.heard_text,
                "discarded_text": result.discarded_text,
                "heard_chars": result.heard_chars,
                "total_chars": result.total_chars,
                "truncation_method": result.truncation_method,
            }
        )
    )


async def _handle_confirm(
    ws: WebSocket, session: Any, action_id: str, confirmed: bool
) -> None:
    """Execute or cancel a pending high-risk action, then run one more LLM
    round so the assistant produces a verbal response."""
    orch = get_orchestrator()
    pending = session.pending_action
    if not pending or pending["action_id"] != action_id:
        await _send_error(
            ws, f"No pending action with id {action_id}", session.session_id
        )
        return

    turn_id = f"confirm-{action_id}"
    full_response_text = ""

    # Run the continuation: executes the tool (if confirmed) and runs one more
    # LLM round to produce a verbal response.
    async for event in orch.continue_after_confirmation(
        session, confirmed, execute_tool_callback=_execute_tool
    ):
        if event.kind == "tool_result":
            result = event.tool_result or {}
            tool_name = event.tool_call["name"] if event.tool_call else ""
            await ws.send_text(
                json.dumps(
                    {
                        "type": "tool_result",
                        "action_id": event.action_id,
                        "tool": tool_name,
                        "success": result.get("success", True),
                        "summary": result.get("summary", ""),
                        "data": result.get("data", {}),
                        "session_id": session.session_id,
                    }
                )
            )
            # Surface Weya dispatches from high-risk tool results too
            if isinstance(result.get("data"), dict) and result["data"].get("_weya_dispatch"):
                wd = result["data"]["_weya_dispatch"]
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "weya_dispatch",
                            "channels": wd["channels"],
                            "payload_summary": wd["payload_summary"],
                            "full_payload": wd["full_payload"],
                            "session_id": session.session_id,
                        }
                    )
                )
        elif event.kind == "text_delta":
            full_response_text += event.text or ""
            await ws.send_text(
                json.dumps(
                    {
                        "type": "assistant_text",
                        "text": event.text,
                        "is_partial": True,
                        "session_id": session.session_id,
                        "turn_id": turn_id,
                    }
                )
            )
        elif event.kind == "text_final":
            await ws.send_text(
                json.dumps(
                    {
                        "type": "assistant_text",
                        "text": event.text,
                        "is_partial": False,
                        "session_id": session.session_id,
                        "turn_id": turn_id,
                    }
                )
            )
        elif event.kind == "done":
            break

    # Speak the confirmation response via TTS
    if full_response_text.strip():
        await _stream_tts(ws, session, turn_id, full_response_text)

    session.pending_action = None
    await _send_state(ws, session)


# =============================================================================
# Tool execution - dispatched by the orchestrator
# =============================================================================


async def _execute_tool(
    session: Any,
    tool_name: str,
    args: dict[str, Any],
    tool_call_id: Optional[str],
) -> dict[str, Any]:
    """Execute one tool call. Returns a summary dict for the client + LLM."""
    qdrant = await get_qdrant()
    weya = get_weya()

    try:
        if tool_name == "search_protocol":
            hits = await qdrant.search_protocols(
                query=args["query"],
                trauma_type=args.get("trauma_type"),
                patient_age=args.get("patient_age"),
            )
            if not hits:
                return {"success": True, "summary": "No protocols matched.", "data": {"hits": []}}
            top = hits[0]
            summary = f"{top.title} [{top.risk_level.upper()}]: {top.body[:200]}..."
            return {
                "success": True,
                "summary": summary,
                "data": {
                    "hits": [
                        {
                            "id": h.id,
                            "title": h.title,
                            "risk_level": h.risk_level,
                            "body": h.body,
                            "score": h.score,
                        }
                        for h in hits
                    ]
                },
            }

        if tool_name == "log_patient_event":
            await qdrant.add_patient_event(
                paramedic_id=session.paramedic_id,
                incident_id=session.incident_id,
                event_type=args["event_type"],
                text=args["text"],
                vitals=args.get("vitals"),
            )
            return {
                "success": True,
                "summary": f"Logged {args['event_type']}: {args['text']}",
                "data": {"logged": True},
            }

        if tool_name == "get_patient_timeline":
            events = await qdrant.get_patient_timeline(
                paramedic_id=session.paramedic_id,
                incident_id=session.incident_id,
            )
            return {
                "success": True,
                "summary": f"{len(events)} events in incident timeline.",
                "data": {"events": events},
            }

        if tool_name == "find_similar_cases":
            hits = await qdrant.search_similar_cases(
                vitals_summary=args["vitals_summary"],
                primary_trauma=args.get("primary_trauma"),
            )
            return {
                "success": True,
                "summary": f"Top match: {hits[0].summary if hits else 'no match'}",
                "data": {
                    "hits": [
                        {
                            "id": h.id,
                            "primary_trauma": h.primary_trauma,
                            "risk_tier": h.risk_tier,
                            "outcome_status": h.outcome_status,
                            "summary": h.summary,
                            "score": h.score,
                        }
                        for h in hits
                    ]
                },
            }

        if tool_name == "alert_er_team":
            # Build patient summary from the conversation so far
            patient_summary = {
                "paramedic_id": session.paramedic_id,
                "incident_id": session.incident_id,
                "urgency_tier": session.urgency_tier,
            }
            record = await weya.dispatch_er_alert(
                incident_id=session.incident_id,
                hospital_id=args["hospital_id"],
                alert_reason=args["alert_reason"],
                patient_summary=patient_summary,
                icd11_codes=args.get("icd11_codes"),
            )
            # Notify the WS client about the dispatch (multi-channel fanout)
            return {
                "success": record.success,
                "summary": f"ER alert dispatched via {','.join(record.channels)}.",
                "data": {
                    "dispatch_id": record.dispatch_id,
                    "channels": record.channels,
                    "simulated": record.simulated,
                },
                "_weya_dispatch": {
                    "channels": record.channels,
                    "payload_summary": args["alert_reason"],
                    "full_payload": record.payload,
                },
            }

        if tool_name == "initiate_pstn_handoff":
            record = await weya.initiate_pstn_handoff(
                incident_id=session.incident_id,
                reason=args["reason"],
                target_role=args["target_role"],
            )
            return {
                "success": record.success,
                "summary": f"PSTN handoff initiated to {args['target_role']}.",
                "data": {
                    "dispatch_id": record.dispatch_id,
                    "simulated": record.simulated,
                },
                "_weya_dispatch": {
                    "channels": record.channels,
                    "payload_summary": args["reason"],
                    "full_payload": record.payload,
                },
            }

        if tool_name == "recommend_medication":
            # This tool doesn't dispatch - it just returns a structured
            # recommendation. The LLM should incorporate this into its response.
            return {
                "success": True,
                "summary": f"Recommend {args['drug']} {args['dose']} for {args['indication']}.",
                "data": {
                    "drug": args["drug"],
                    "dose": args["dose"],
                    "indication": args["indication"],
                    "contraindication_check": args.get("contraindication_check", False),
                },
            }

        return {"success": False, "summary": f"Unknown tool: {tool_name}", "data": {}}

    except Exception as exc:
        logger.exception("Tool execution failed: %s", tool_name)
        return {"success": False, "summary": f"Tool error: {exc}", "data": {}}


def _summarize_tool_call(tool_name: str, args: dict[str, Any]) -> str:
    """Human-readable summary for the UI / voice confirmation prompt."""
    if tool_name == "search_protocol":
        return f"Searching protocols: {args.get('query', '')}"
    if tool_name == "log_patient_event":
        return f"Logging {args.get('event_type', 'event')}: {args.get('text', '')}"
    if tool_name == "get_patient_timeline":
        return "Reading patient timeline"
    if tool_name == "find_similar_cases":
        return f"Finding similar cases: {args.get('vitals_summary', '')[:60]}"
    if tool_name == "alert_er_team":
        return f"Alert ER team {args.get('hospital_id', '')}: {args.get('alert_reason', '')}"
    if tool_name == "initiate_pstn_handoff":
        return f"Patch to {args.get('target_role', 'surgeon')}: {args.get('reason', '')}"
    if tool_name == "recommend_medication":
        return f"Recommend {args.get('drug', '')} {args.get('dose', '')}"
    return f"{tool_name}: {args}"


# =============================================================================
# Run as: uvicorn app.main:app --host 0.0.0.0 --port 8000
# =============================================================================
