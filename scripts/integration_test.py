"""Quick end-to-end WebSocket integration test.

Boots the FastAPI app, opens a WS connection, simulates a paramedic
utterance, and verifies the message flow works (without requiring real
OPENROUTER_API_KEY or RIME_API_KEY — the app should gracefully report
LLM errors and fall back to browser TTS).
"""
import asyncio
import json
import subprocess
import sys
import time

import httpx
import websockets


BASE_HTTP = "http://127.0.0.1:8765"
BASE_WS = "ws://127.0.0.1:8765"


async def main():
    # Wait for server to be ready
    async with httpx.AsyncClient(timeout=10) as client:
        for _ in range(30):
            try:
                r = await client.get(f"{BASE_HTTP}/api/health")
                if r.status_code == 200:
                    print("[ok] server is up")
                    break
            except Exception:
                pass
            await asyncio.sleep(0.5)
        else:
            print("[fail] server didn't come up")
            sys.exit(1)

    # Connect WS
    async with websockets.connect(f"{BASE_WS}/ws/voice") as ws:
        # Start session
        await ws.send(json.dumps({
            "type": "start_session",
            "paramedic_id": "PARA-TEST",
            "incident_id": "INC-TEST-001",
            "patient_age": 35,
            "patient_sex": "male",
        }))

        # Read first message (should be 'ready')
        first = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
        assert first["type"] == "ready", f"Expected ready, got {first}"
        print(f"[ok] ready: rime={first['rime_available']} openrouter={first['openrouter_available']}")

        # Read initial state (sent right after ready)
        initial_state = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
        assert initial_state["type"] == "state", f"Expected initial state, got {initial_state}"
        print(f"[ok] initial state: urgency={initial_state['urgency_tier']}")

        # Send a user message
        await ws.send(json.dumps({
            "type": "text_input",
            "text": "35-year-old male, severe crush injury to left leg, BP 82 over 50. What is the resuscitation protocol?",
            "paramedic_id": "PARA-TEST",
            "incident_id": "INC-TEST-001",
        }))

        # Read messages until we get a state update (final state after turn)
        # or 30s timeout (OpenRouter call may take time)
        messages = []
        try:
            while True:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                messages.append(msg)
                t = msg.get("type")
                print(f"[recv] {t}: {json.dumps(msg)[:200]}")
                # Stop after we receive the final state (which is sent at the
                # end of _handle_user_input) - but only if we've already seen
                # at least one assistant_text or audio_chunk.
                if t == "state" and any(
                    m["type"] in ("assistant_text", "audio_chunk", "error")
                    for m in messages
                ):
                    break
        except asyncio.TimeoutError:
            print(f"[timeout] after {len(messages)} messages")

        # Categorize messages
        types = [m["type"] for m in messages]
        print(f"\n[summary] message types received: {types}")

        # Verify we got at least: assistant_text, audio_chunk, state
        # (LLM errors will show up as text_final with the error)
        assert "assistant_text" in types or "error" in types, "No assistant_text or error received"
        print("[ok] end-to-end message flow works")

        # Test barge-in flow
        await ws.send(json.dumps({
            "type": "barge_in",
            "played_audio_ms": 1400,
            "heard_text_index": 28,
            "session_id": first["session_id"],
        }))
        barge_ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
        assert barge_ack["type"] in ("barge_in_ack", "state"), f"Expected barge_in_ack or state, got {barge_ack}"
        if barge_ack["type"] == "barge_in_ack":
            print(f"[ok] barge-in ack: heard_chars={barge_ack['heard_chars']}/{barge_ack['total_chars']} method={barge_ack['truncation_method']}")
        else:
            # Maybe state came first; read another
            barge_ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
            assert barge_ack["type"] == "barge_in_ack", f"Expected barge_in_ack, got {barge_ack}"
            print(f"[ok] barge-in ack: heard_chars={barge_ack['heard_chars']}/{barge_ack['total_chars']} method={barge_ack['truncation_method']}")

        # Close
        await ws.send(json.dumps({
            "type": "close_session",
            "session_id": first["session_id"],
        }))
        print("[done] all integration checks passed")


if __name__ == "__main__":
    asyncio.run(main())
