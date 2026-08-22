# Aegis: Autonomous First-Responder Medical Triage & Critical Care Handoff Agent

> Fault-tolerant, low-latency voice orchestration for eyes-busy, hands-busy
> field operations — starting with ambulance paramedics and disaster
> response teams treating high-acuity trauma patients in real time.

Aegis converts speech into an instant clinical co-pilot that:

- Retrieves medical protocols via **hybrid (dense + BM25 sparse) search** over a Qdrant vector DB.
- Logs patient telemetry **hands-free** with strict incident isolation.
- Pre-notifies receiving hospitals via **Weya AI multi-channel dispatch** (webhook + WhatsApp + Twilio PSTN).
- Enforces a **high-trust verbal confirmation protocol** before any high-risk action.
- Survives mid-sentence interruptions via the **audio-heard delta tracker** — the agent's memory only reflects what the paramedic actually heard.
- Streams low-latency TTS via **Rime Coda / Mist v3** WebSocket API.

The orchestration core is domain-agnostic — the interruption handling, hybrid
retrieval, and risk-tiered dispatch layers generalize to any voice interface
operating under sub-second latency and safety-critical constraints.

---

## 1. Quickstart (5 minutes)

### Prerequisites

- Python 3.11+ (Python 3.12 also works)
- A modern browser (**Chrome or Edge required** for the Web Speech API — Firefox/Safari don't support `SpeechRecognition`)
- API keys: `OPENROUTER_API_KEY` ([get one](https://openrouter.ai/keys)), `RIME_API_KEY` ([get one](https://rime.ai/))

### Install & run — macOS / Linux

```bash
git clone <your-repo-url> aegis-voice
cd aegis-voice

# 1. Copy env template and add your API keys
cp .env.example .env
# Edit .env: set OPENROUTER_API_KEY and RIME_API_KEY

# 2. Boot (creates venv, installs deps, starts uvicorn with auto-reload)
./scripts/run_dev.sh
```

### Install & run — Windows (PowerShell)

```powershell
git clone <your-repo-url> aegis-voice
cd aegis-voice

# 1. Copy env template and add your API keys
Copy-Item .env.example .env
# Edit .env: set OPENROUTER_API_KEY and RIME_API_KEY

# 2. Boot (creates venv, installs deps, starts uvicorn with auto-reload)
.\scripts\run_dev.ps1
```

If PowerShell blocks the script due to execution policy, either:

```powershell
# Option A: allow this one script
powershell -ExecutionPolicy Bypass -File .\scripts\run_dev.ps1

# Option B: use the batch file instead (no execution policy issues)
.\scripts\run_dev.bat
```

### Open the UI

Open <http://localhost:8000> in **Chrome or Edge**. Click **Connect Voice Channel**, then either:
- Click the 🎙 mic button to start listening (Chrome will ask for microphone permission), then speak naturally, or
- Type into the text input at the bottom of the voice card and press Enter, or
- Click any of the 5 **Demo Moments** buttons at the bottom for the canned showcase scripts.

### Run tests

```bash
# macOS / Linux
./scripts/run_dev.sh tests
# or directly:
.venv/bin/pytest -v

# Windows (PowerShell)
.\scripts\run_dev.ps1 tests
# or directly:
.\.venv\Scripts\python.exe -m pytest -v
```

![alt text](docs/images/1.png)

---

## 2. Architecture

```
                       [ Field Paramedic Voice Input ]
                                      │
                                      ▼
             ┌─────────────────────────────────────────────────┐
             │   Client Gateway (Browser Web Speech API)      │
             │   - STT (SpeechRecognition, continuous)         │
             │   - Audio playback head tracker (ms precision)  │
             │   - Barge-in dispatch on user speech            │
             └──────────────────────┬──────────────────────────┘
                                    │ WebSocket JSON
                                    ▼
             ┌─────────────────────────────────────────────────┐
             │       FastAPI Orchestration Core                │
             │   - Interruption Delta State Truncator          │
             │   - High-Trust Tool Execution Engine            │
             │   - OpenRouter LLM w/ function calling          │
             └──────┬───────────────────┬───────────────────┬──┘
                    │                   │                   │
                    ▼                   ▼                   ▼
     ┌──────────────────────┐ ┌──────────────────┐ ┌──────────────────┐
     │  Qdrant Vector DB    │ │  OpenRouter LLM  │ │ Rime Speech API  │
     │  - Med Protocols     │ │  (Claude/Mistral)│ │ (Coda / Mist v3) │
     │  - Patient Memory    │ └──────────────────┘ └──────────────────┘
     │  - Case Search       │                               │
     │  - Latency / Eval    │                               │ Audio Stream
     └──────────────────────┘                               ▼
                    │                     [ High-Fidelity Audio Output ]
                    │
                    ▼
     ┌─────────────────────────────────────────────────┐
     │    Weya AI Multi-Channel Ops Gateway            │
     │    - Emergency Trauma WhatsApp Dispatch          │
     │    - Live Twilio PSTN Transfer to ER Surgeon    │
     │    - Hospital ER Dashboard Webhook              │
     └─────────────────────────────────────────────────┘
```

### Repository layout

```
aegis-voice/
├── app/
│   ├── main.py                       FastAPI server + WebSocket handlers
│   ├── core/
│   │   ├── config.py                 Environment credentials (pydantic-settings)
│   │   └── audio_tracker.py          Playback ms calculator + state truncator
│   ├── services/
│   │   ├── rime_service.py           Rime Coda/Mist v3 streaming WSS client
│   │   ├── qdrant_service.py         4 collections, hybrid search, payload filters
│   │   ├── weya_service.py           Webhook dispatch, WhatsApp sync, Twilio
│   │   ├── llm_orchestrator.py       OpenRouter function calling, context management
│   │   └── protocol_data.py          Built-in ATLS-aligned protocols + sample cases
│   ├── models/
│   │   └── schemas.py                Pydantic models for WebSocket messages
│   └── static/
│       ├── index.html                WebRTC client UI
│       ├── app.js                    Audio capture, playback head tracker, WS
│       └── style.css                 Dark clinical theme
├── tests/
│   ├── test_barge_in.py              Audio truncation math tests
│   ├── test_qdrant_isolation.py      Payload isolation between incidents
│   └── test_protocols.py             Protocol dataset + BM25 sanity
├── scripts/
│   ├── run_dev.sh                  Launch dev server / tests / seeding (macOS/Linux)
│   ├── run_dev.ps1                 Same, Windows PowerShell
│   ├── run_dev.bat                 Same, Windows batch (fallback if PS restricted)
│   └── integration_test.py         End-to-end WebSocket smoke test
├── docker-compose.yml                Qdrant + FastAPI container setup
├── Dockerfile                        FastAPI container
├── requirements.txt
├── .env.example
└── README.md
```

---

## 3. The 4 Qdrant Collections

| # | Collection | Search Type | Purpose |
|---|---|---|---|
| 1 | `medical_protocols_hybrid` | Dense (cosine) + Sparse (BM25) hybrid with reciprocal rank fusion | ATLS-aligned protocol lookup. Filters by `trauma_types`, `min_age`, `max_age`, `risk_level`. |
| 2 | `patient_episodic_memory` | Dense with strict payload filter | Per-incident event log (vitals, meds, allergies). Filter requires BOTH `paramedic_id` AND `incident_id` to match. |
| 3 | `similar_triage_cases` | Dense semantic similarity | Historical case lookup for risk tiering + counter-intervention suggestions. |
| 4 | `voice_latency_eval` | Dense for failure-pattern clustering | Per-turn latency breakdown (STT + LLM + TTS + Network) + barge-in cutoff points. |

### Qdrant deployment modes

| `QDRANT_MODE` | When to use | Setup |
|---|---|---|
| `memory` (default) | Local development, single-process testing | Zero infra. Just `./scripts/run_dev.sh`. |
| `docker` | Local multi-container dev | `docker compose up -d` then `./scripts/run_dev.sh`. |
| `cloud` | Production / multi-instance | Set `QDRANT_URL` + `QDRANT_API_KEY` in `.env`. |

---

## 4. The Audio-Heard Delta Tracker

The hardest production problem in voice agents is carrying context forward that the user never actually heard because they interrupted mid-sentence. Aegis solves this in 5 steps:

![alt text](docs/images/3.png)

```
1. LLM generates full text response:
   "Administer 100mg Fentanyl IV slowly over two minutes. Monitor oxygen
    saturation every 30 seconds."

2. Rime streams audio chunks to client.

3. Client tracks playback position with millisecond precision:
   User interrupts at 1.4 seconds → heard ~"Administer 100mg Fentanyl IV"

4. Client sends WebSocket payload:
   { "event": "BARGE_IN", "played_audio_ms": 1400, "heard_text_index": 28 }

5. Orchestrator prunes assistant state buffer:
   Saved:    "Administer 100mg Fentanyl IV"
   Discarded: "slowly over two minutes. Monitor oxygen saturation every 30 seconds."
```

The truncator (`app/core/audio_tracker.py`) snaps cut points to word boundaries so we never store partial words like "Fent" from "Fentanyl". The server replies with a `barge_in_ack` message that the UI uses to render the heard/discarded split visually.

---

## 4b. Multi-Round Tool-Result Loop

Aegis runs a **multi-round loop** per user turn so the LLM can chain tool calls and produce a verbal response after consuming tool results:

```
Round 1: user_text -> LLM -> [text?] + [tool_calls?]
         if tool_calls: execute low-risk ones, stash high-risk for confirm
         append tool results to session.messages
Round 2: session (now contains tool results) -> LLM -> [text?] + [tool_calls?]
         repeat until LLM produces text with no tool_calls, OR
         MAX_TOOL_ROUNDS (5) reached, OR a high-risk confirmation is pending
```

This prevents the "one tool call then silence" failure mode where the LLM emits a `log_patient_event` tool call, the server executes it, but the LLM never gets called again to produce a verbal response. The loop is capped at 5 rounds to prevent runaway tool chains.

**Argument validation**: Before executing any tool, the orchestrator validates required args via `TOOL_REQUIRED_ARGS`. If the LLM drops a required field (common with free models), the tool returns a clear error message that's fed back to the LLM as the `tool_result` so it can self-correct on the next round.

**Urgency tier elevation**: Before each LLM call, the orchestrator scans the user's transcript for acuity signals (SBP, HR, GCS, SpO2, keywords like "gunshot wound", "cardiac arrest") and bumps `session.urgency_tier` accordingly. Tiers never downgrade — once a session is "critical", it stays critical. The new tier is pushed to the client immediately via a `state` message so the UI's urgency pill updates in real time.

| Signal | Tier |
|---|---|
| SBP < 70, GCS ≤ 8, SpO2 < 85, "cardiac arrest", "unresponsive" | critical |
| SBP < 90, HR > 120, GCS ≤ 12, SpO2 < 90, "gunshot wound", "severe bleeding", "shock" | urgent |
| SBP < 100, HR > 100, GCS ≤ 14, SpO2 < 94 | elevated |
| (none of the above) | calm |


![alt text](docs/images/2.png)

---

## 5. Weya AI Multi-Channel Workflow

Each tool call has a risk tier:

| Risk | Example tools | Behavior |
|---|---|---|
| `low` | `search_protocol`, `log_patient_event`, `find_similar_cases` | Auto-execute, return result. |
| `high` | `alert_er_team`, `recommend_medication` | Server sends `confirmation_request`. Paramedic says "CONFIRM" or "CANCEL". |
| `critical` | `initiate_pstn_handoff` | Same as high-risk, but UI renders with red urgency styling. |

![alt text](docs/images/4.png)

When the user confirms a high-risk action, Weya AI dispatches in parallel:

1. **Hospital ER webhook** — structured JSON with patient vitals, alert reason, ICD-11 codes.
2. **WhatsApp Business API** — telemetry summary to the receiving hospital's emergency channel (simulated by default).
3. **Twilio PSTN voice bridge** — patches the paramedic's voice directly to the on-call trauma surgeon (simulated by default).

Set `WEYA_SIMULATED=false` in `.env` and provide the corresponding Twilio / WhatsApp credentials to dispatch real messages.

---

## 6. Demo Scenarios

The client UI has a row of 5 demo buttons that inject canned showcase scripts:

1. **Goal Statement** — *"35-year-old male, severe crush injury to left leg, BP 82 over 50, pulse 134. What is the resuscitation protocol?"*
2. **Qdrant Payload Retrieval** — triggers `search_protocol` with `trauma_type=crush` + `patient_age=35` filter.
3. **Rime Low-Latency Synthesis** — short clinical answer streamed back as 24kHz PCM.
4. **High-Trust Weya Action** — *"Alert ER Trauma Team Alpha."* → confirmation prompt → CONFIRM → multi-channel dispatch.
5. **Mid-Sentence Barge-In** — *Press the BARGE-IN button while Aegis is speaking.* Server truncates memory, sends `barge_in_ack`, then the new utterance is processed against the corrected state.

---

## 7. Environment Variables

See `.env.example` for the full reference. The required ones:

| Variable | Required | Notes |
|---|---|---|
| `OPENROUTER_API_KEY` | ✅ | LLM gateway. Get one at https://openrouter.ai/keys |
| `RIME_API_KEY` | ✅ | TTS. Get one at https://rime.ai/ |
| `OPENROUTER_MODEL` | Optional | Default `anthropic/claude-3.5-sonnet`. Try `mistralai/mistral-large` or `openai/gpt-4o`. |
| `RIME_MODEL` | Optional | `mistv3` (sub-200ms first byte) or `coda` (more natural). |
| `QDRANT_MODE` | Optional | `memory` / `docker` / `cloud`. Default `memory`. |
| `WEYA_SIMULATED` | Optional | `true` (default) for local development and demos. Set `false` for real Twilio/WhatsApp. |

If `RIME_API_KEY` is missing or the WSS connection fails, the server falls back to instructing the client to use the browser's Web Speech Synthesis API (`RIME_ALLOW_BROWSER_FALLBACK=true` by default). This keeps the demo flow intact without Rime.

---

## 8. API Reference

### REST

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Client UI |
| `GET` | `/api/health` | Liveness probe |
| `GET` | `/api/capabilities` | Report which integrations are configured |
| `POST` | `/api/sessions?paramedic_id=...&incident_id=...` | Create a new session |
| `DELETE` | `/api/sessions/{session_id}` | Close a session |
| `GET` | `/api/audit?incident_id=...` | Weya dispatch audit log |
| `GET` | `/api/latency?incident_id=...` | Latency stats from Qdrant eval collection |
| `POST` | `/api/admin/reset-qdrant` | Wipe + re-seed Qdrant (admin/testing) |

### WebSocket

`GET ws://<host>/ws/voice`

Client → Server message types (see `app/models/schemas.py`):
`start_session`, `transcript`, `text_input`, `barge_in`, `confirm`, `cancel`, `close_session`

Server → Client message types:
`ready`, `assistant_text`, `audio_chunk`, `tool_call`, `tool_result`, `confirmation_request`, `barge_in_ack`, `weya_dispatch`, `state`, `error`

---

## 9. Testing

```bash
.venv/bin/pytest -v
```

Tests cover:
- **`test_barge_in.py`** — char-index truncation, ms-based estimation fallback, word-boundary snapping, monotonic playback head, edge cases.
- **`test_qdrant_isolation.py`** — strict incident isolation, paramedic isolation, age/trauma_type filters, hybrid search on colloquial queries.
- **`test_protocols.py`** — dataset schema sanity, BM25 tokenizer, hash stability, IDF index.

---

## 10. Disclaimer

The bundled medical protocols dataset is **synthetic educational content** modeled on ATLS principles. It is NOT a substitute for clinical guidelines and must not be used for actual patient care. Aegis is under active development; clinical deployment requires regulatory review and integration with certified protocol sources.

---

## 11. License

MIT — see `LICENSE`.

---

## 12. Team

- **Shrey Sati** — Systems architecture and implementation.
- **Tanishq Anand** — Product design and documentation.