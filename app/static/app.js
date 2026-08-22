/* ============================================================================
 * Aegis Voice - Client Application
 *
 * Responsibilities:
 *   1. WebSocket connection to /ws/voice
 *   2. Browser Web Speech API for STT (SpeechRecognition)
 *   3. Audio playback of PCM chunks from Rime (or browser SpeechSynthesis fallback)
 *   4. Millisecond-precise audio playback head tracking (for barge-in recovery)
 *   5. Barge-in signal dispatch (auto on user speech + manual BARGE-IN button)
 *   6. UI rendering: transcript, tool calls, weya dispatches, state, urgency
 *
 * The audio playback head tracker is the core spec requirement. We track:
 *   - played_audio_ms: how many ms of audio have actually been heard
 *   - heard_text_index: estimated char offset into the assistant's text
 * When the user interrupts, we send both to the server which truncates its
 * assistant memory to only what was actually heard.
 * ========================================================================== */

(() => {
  "use strict";

  // ----------------------- DOM -----------------------
  const $ = (id) => document.getElementById(id);
  const els = {
    setupForm: $("setup-form"),
    setupPanel: $("setup-panel"),
    workspace: $("workspace"),
    demoPanel: $("demo-panel"),
    paramedicId: $("paramedic-id"),
    incidentId: $("incident-id"),
    patientAge: $("patient-age"),
    patientSex: $("patient-sex"),
    capabilities: $("capabilities-list"),
    statusPill: $("status-pill"),
    statusText: $("status-text"),
    urgencyPill: $("urgency-pill"),
    micToggle: $("mic-toggle"),
    bargeBtn: $("barge-btn"),
    hangupBtn: $("hangup-btn"),
    waveform: $("waveform"),
    headMs: $("head-ms"),
    headChars: $("head-chars"),
    headTotal: $("head-total"),
    headProgress: $("head-progress"),
    textInput: $("text-input"),
    textSend: $("text-send"),
    transcript: $("transcript"),
    pendingAction: $("pending-action"),
    pendingControls: $("pending-controls"),
    confirmBtn: $("confirm-btn"),
    cancelBtn: $("cancel-btn"),
    toolLog: $("tool-log"),
    weyaLog: $("weya-log"),
    sessionState: $("session-state"),
  };

  // ----------------------- State -----------------------
  const state = {
    ws: null,
    sessionId: null,
    paramedicId: null,
    incidentId: null,
    rimeAvailable: false,
    openrouterAvailable: false,
    micActive: false,
    recognition: null,
    audioCtx: null,
    audioStartTime: 0,           // performance.now() when current turn's audio started
    currentTurnId: null,
    currentTurnText: "",         // full text of the current assistant turn
    playbackHeadMs: 0,
    playbackHeadChars: 0,
    playbackRafId: null,
    charsPerSecond: 16,
    pendingActionId: null,
    pendingActions: new Map(),   // action_id -> { tool, args, risk_level, summary }
    toolCallResults: new Map(),  // action_id -> { success, summary }
    transcriptEntries: [],      // {role, text, turn_id, interrupted?, heard_text?, discarded_text?}
    waveformBuffer: new Array(128).fill(0),
    currentAudioBuffer: null,
    nextAudioStartTime: 0,
  };

  // ----------------------- Constants -----------------------
  const RIME_SAMPLE_RATE = 24000;
  const PLAYBACK_HEAD_TICK_MS = 50;

  // ----------------------- Utilities -----------------------
  function log(...args) {
    // eslint-disable-next-line no-console
    console.log("[Aegis]", ...args);
  }

  function setStatus(text, kind) {
    els.statusText.textContent = text;
    els.statusPill.className = `status-pill status-${kind || "disconnected"}`;
  }

  function setUrgency(tier) {
    els.urgencyPill.className = `urgency-pill urgency-${tier}`;
    els.urgencyPill.textContent = `URGENCY: ${tier.toUpperCase()}`;
  }

  function fmtTime(ms) {
    return ms < 1000 ? `${Math.round(ms)}ms` : `${(ms / 1000).toFixed(2)}s`;
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])
    );
  }

  function nowMs() {
    return performance.now();
  }

  // ----------------------- Capabilities -----------------------
  async function loadCapabilities() {
    try {
      const resp = await fetch("/api/capabilities");
      const caps = await resp.json();
      state.rimeAvailable = caps.rime_available;
      state.openrouterAvailable = caps.openrouter_available;
      const items = [
        ["OpenRouter LLM", caps.openrouter_available, caps.openrouter_model],
        ["Rime TTS", caps.rime_available, `${caps.rime_model} / ${caps.rime_voice}`],
        ["Qdrant", true, caps.qdrant_mode],
        ["Weya AI", true, caps.weya_simulated ? "simulated" : "real"],
        ["Twilio PSTN", caps.twilio_configured, ""],
        ["WhatsApp", caps.whatsapp_configured, ""],
      ];
      els.capabilities.innerHTML = items
        .map(
          ([name, on, detail]) =>
            `<li><span>${name}${
              detail ? ` <code>${escapeHtml(detail)}</code>` : ""
            }</span><span class="${on ? "cap-on" : "cap-off"}">${
              on ? "READY" : "OFF"
            }</span></li>`
        )
        .join("");
    } catch (exc) {
      els.capabilities.innerHTML = `<li><span>Failed to load</span><span class="cap-off">ERROR</span></li>`;
      log("loadCapabilities failed:", exc);
    }
  }

  // ----------------------- WebSocket -----------------------
  function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${location.host}/ws/voice`;
    log("Connecting to", url);
    state.ws = new WebSocket(url);

    state.ws.onopen = () => {
      setStatus("Connected", "connected");
      // Send start_session
      state.ws.send(
        JSON.stringify({
          type: "start_session",
          paramedic_id: state.paramedicId,
          incident_id: state.incidentId,
          patient_age: state.patientAge ? parseInt(state.patientAge, 10) : null,
          patient_sex: state.patientSex || null,
        })
      );
    };

    state.ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      handleServerMessage(msg).catch((err) => log("handler error", err));
    };

    state.ws.onclose = () => {
      setStatus("Disconnected", "disconnected");
      log("WebSocket closed");
    };

    state.ws.onerror = (err) => {
      log("WebSocket error", err);
      setStatus("Error", "disconnected");
    };
  }

  function send(msg) {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify(msg));
    }
  }

  // ----------------------- Server message handlers -----------------------
  async function handleServerMessage(msg) {
    switch (msg.type) {
      case "ready":
        state.sessionId = msg.session_id;
        log("Session ready:", state.sessionId);
        break;

      case "assistant_text":
        handleAssistantText(msg);
        break;

      case "audio_chunk":
        await handleAudioChunk(msg);
        break;

      case "tool_call":
        handleToolCall(msg);
        break;

      case "tool_result":
        handleToolResult(msg);
        break;

      case "confirmation_request":
        handleConfirmationRequest(msg);
        break;

      case "barge_in_ack":
        handleBargeInAck(msg);
        break;

      case "weya_dispatch":
        handleWeyaDispatch(msg);
        break;

      case "state":
        handleStateUpdate(msg);
        break;

      case "error":
        log("Server error:", msg.message);
        addTranscriptEntry("system", `⚠ ${msg.message}`);
        break;

      default:
        log("Unknown message type:", msg.type, msg);
    }
  }

  function handleAssistantText(msg) {
    if (msg.is_partial) {
      // Update or create the partial assistant entry
      let entry = state.transcriptEntries.find(
        (e) => e.turn_id === msg.turn_id && e.role === "assistant" && e.partial
      );
      if (!entry) {
        entry = {
          role: "assistant",
          text: "",
          turn_id: msg.turn_id,
          partial: true,
          el: null,
        };
        state.transcriptEntries.push(entry);
      }
      entry.text += msg.text;
      renderTranscriptEntry(entry);
    } else {
      // Finalize: find the partial and replace, or create new
      let entry = state.transcriptEntries.find(
        (e) => e.turn_id === msg.turn_id && e.role === "assistant" && e.partial
      );
      if (entry) {
        entry.partial = false;
        entry.text = msg.text;
      } else {
        entry = {
          role: "assistant",
          text: msg.text,
          turn_id: msg.turn_id,
          partial: false,
          el: null,
        };
        state.transcriptEntries.push(entry);
      }
      // Track current turn for barge-in
      state.currentTurnId = msg.turn_id;
      state.currentTurnText = msg.text;
      state.playbackHeadChars = 0;
      els.headTotal.textContent = msg.text.length;
      renderTranscriptEntry(entry);
    }
  }

  async function handleAudioChunk(msg) {
    // Rime PCM chunks are base64-encoded raw 24kHz 16-bit mono PCM.
    // We decode and schedule them on the Web Audio API with precise
    // start timestamps so we can compute played_audio_ms at any moment.
    if (msg.is_first) {
      // New turn audio starts
      state.currentTurnId = msg.turn_id;
      state.audioStartTime = nowMs();
      state.playbackHeadMs = 0;
      state.nextAudioStartTime = 0;
      // Stop any prior SpeechSynthesis (browser fallback mode)
      if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    }

    if (msg.audio_b64 && msg.audio_b64.length > 0) {
      // Real Rime audio — choose decoder by format
      const fmt = msg.audio_format || "mp3";
      try {
        if (fmt === "pcm") {
          await playPcmChunk(msg.audio_b64, msg.sample_rate || RIME_SAMPLE_RATE);
        } else {
          // mp3, wav, ogg — use the generic decoder
          await playAudioChunk(msg.audio_b64, fmt);
        }
      } catch (err) {
        log("Audio playback failed (format=" + fmt + "):", err);
        // If decode fails, try browser synth as last resort
        const textToSpeak = msg.fallback_text || state.currentTurnText;
        if (textToSpeak) speakViaBrowser(textToSpeak);
      }
    } else if (msg.browser_fallback || (msg.is_first && state.currentTurnText)) {
      // Browser fallback signal from server (Rime WSS + REST both failed)
      const textToSpeak = msg.fallback_text || state.currentTurnText;
      if (textToSpeak) {
        log("Using browser speech synthesis for:", textToSpeak.substring(0, 60));
        speakViaBrowser(textToSpeak);
      } else {
        log("Browser fallback triggered but no text to speak");
      }
    }

    if (msg.is_final) {
      // Audio for this turn is complete - finalize playback head
      stopPlaybackHeadTracking();
      state.playbackHeadMs = nowMs() - state.audioStartTime;
      state.playbackHeadChars = state.currentTurnText.length;
      updatePlaybackHeadUI();
    } else {
      startPlaybackHeadTracking();
    }
  }

  async function playPcmChunk(audioB64, sampleRate) {
    // Legacy PCM decoder — kept for backwards compatibility but no longer
    // used since Rime now serves mp3 (see playAudioChunk).
    if (!state.audioCtx) {
      state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (state.audioCtx.state === "suspended") {
      await state.audioCtx.resume();
    }

    const raw = atob(audioB64);
    const samples = new Int16Array(raw.length / 2);
    for (let i = 0; i < raw.length; i += 2) {
      const lo = raw.charCodeAt(i);
      const hi = raw.charCodeAt(i + 1);
      samples[i / 2] = (hi << 8) | lo;
    }
    const float32 = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) {
      float32[i] = samples[i] / 32768.0;
    }

    const buffer = state.audioCtx.createBuffer(1, float32.length, sampleRate);
    buffer.copyToChannel(float32, 0);
    const src = state.audioCtx.createBufferSource();
    src.buffer = buffer;
    src.connect(state.audioCtx.destination);
    const when = Math.max(state.audioCtx.currentTime, state.nextAudioStartTime);
    src.start(when);
    state.nextAudioStartTime = when + buffer.duration;

    let peak = 0;
    for (let i = 0; i < float32.length; i += 64) {
      const v = Math.abs(float32[i]);
      if (v > peak) peak = v;
    }
    pushWaveformSample(peak);
  }

  async function playAudioChunk(audioB64, format) {
    // Decode any audio format (mp3, wav, ogg, pcm) the browser supports
    // via AudioContext.decodeAudioData. Used for Rime's mp3 chunks.
    if (!state.audioCtx) {
      state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (state.audioCtx.state === "suspended") {
      await state.audioCtx.resume();
    }

    // base64 -> ArrayBuffer
    const raw = atob(audioB64);
    const buf = new ArrayBuffer(raw.length);
    const view = new Uint8Array(buf);
    for (let i = 0; i < raw.length; i++) {
      view[i] = raw.charCodeAt(i);
    }

    // Decode mp3/wav/ogg to AudioBuffer
    let audioBuffer;
    try {
      audioBuffer = await state.audioCtx.decodeAudioData(buf);
    } catch (err) {
      log("decodeAudioData failed (format=" + format + "):", err);
      throw err;
    }

    const src = state.audioCtx.createBufferSource();
    src.buffer = audioBuffer;
    src.connect(state.audioCtx.destination);

    const when = Math.max(state.audioCtx.currentTime, state.nextAudioStartTime);
    src.start(when);
    state.nextAudioStartTime = when + audioBuffer.duration;

    // Update waveform with peak from decoded samples
    const channel0 = audioBuffer.getChannelData(0);
    let peak = 0;
    for (let i = 0; i < channel0.length; i += 128) {
      const v = Math.abs(channel0[i]);
      if (v > peak) peak = v;
    }
    pushWaveformSample(peak);
  }

  function speakViaBrowser(text) {
    if (!("speechSynthesis" in window)) {
      log("No SpeechSynthesis available - text will not be spoken.");
      addTranscriptEntry("system", "(TTS unavailable - no SpeechSynthesis in this browser)");
      return;
    }
    // Cancel any ongoing speech first
    window.speechSynthesis.cancel();

    const utter = new SpeechSynthesisUtterance(text);
    utter.rate = 1.0;
    utter.pitch = 1.0;
    utter.volume = 1.0;
    utter.lang = "en-US";

    // Try to pick a clear English voice. Voices may not be loaded yet on
    // first call — handle that with onvoiceschanged.
    const pickVoice = () => {
      const voices = window.speechSynthesis.getVoices();
      if (voices.length === 0) return null;
      const preferred =
        voices.find((v) => v.name.includes("Google") && v.lang.startsWith("en")) ||
        voices.find((v) => v.lang.startsWith("en-US")) ||
        voices.find((v) => v.lang.startsWith("en"));
      return preferred;
    };

    const voice = pickVoice();
    if (voice) {
      utter.voice = voice;
    } else {
      // Voices not loaded yet — wait for them
      window.speechSynthesis.onvoiceschanged = () => {
        const v = pickVoice();
        if (v) utter.voice = v;
      };
    }

    utter.onstart = () => {
      log("Browser speech synthesis started");
      state.audioStartTime = nowMs();
      startPlaybackHeadTracking();
    };
    utter.onend = () => {
      log("Browser speech synthesis ended");
      state.playbackHeadMs = nowMs() - state.audioStartTime;
      state.playbackHeadChars = state.currentTurnText.length;
      updatePlaybackHeadUI();
      stopPlaybackHeadTracking();
    };
    utter.onerror = (e) => {
      // "interrupted" fires when speech is cancelled by barge-in or a new
      // turn starting — this is NORMAL behavior, not an error. Suppress it.
      if (e.error === "interrupted" || e.error === "canceled") {
        log("Browser speech cancelled (normal barge-in behavior)");
        return;
      }
      log("Browser speech synthesis error:", e.error);
      addTranscriptEntry("system", `(TTS error: ${e.error || "unknown"})`);
    };

    log("Speaking via browser:", text.substring(0, 80));
    window.speechSynthesis.speak(utter);
  }

  // ----------------------- Playback head tracker -----------------------
  function startPlaybackHeadTracking() {
    if (state.playbackRafId) return;
    const tick = () => {
      state.playbackHeadMs = nowMs() - state.audioStartTime;
      // Estimate heard chars from ms (will be overridden by server if it knows)
      state.playbackHeadChars = Math.min(
        state.currentTurnText.length,
        Math.floor((state.playbackHeadMs / 1000) * state.charsPerSecond)
      );
      updatePlaybackHeadUI();
      state.playbackRafId = requestAnimationFrame(tick);
    };
    state.playbackRafId = requestAnimationFrame(tick);
  }

  function stopPlaybackHeadTracking() {
    if (state.playbackRafId) {
      cancelAnimationFrame(state.playbackRafId);
      state.playbackRafId = null;
    }
  }

  function updatePlaybackHeadUI() {
    els.headMs.textContent = Math.round(state.playbackHeadMs);
    els.headChars.textContent = state.playbackHeadChars;
    const total = state.currentTurnText.length || 1;
    const pct = Math.min(100, (state.playbackHeadChars / total) * 100);
    els.headProgress.style.width = `${pct}%`;
  }

  // ----------------------- Waveform -----------------------
  function pushWaveformSample(peak) {
    state.waveformBuffer.push(peak);
    if (state.waveformBuffer.length > 128) state.waveformBuffer.shift();
    drawWaveform();
  }

  function drawWaveform() {
    const canvas = els.waveform;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    // Background grid
    ctx.strokeStyle = "#1a2030";
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 40) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    // Waveform bars
    const barWidth = w / state.waveformBuffer.length;
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, "#5fb8ff");
    grad.addColorStop(1, "#2d6e9c");
    ctx.fillStyle = grad;
    for (let i = 0; i < state.waveformBuffer.length; i++) {
      const amp = state.waveformBuffer[i] * (h * 0.45);
      const x = i * barWidth;
      ctx.fillRect(x, h / 2 - amp, barWidth - 1, amp * 2);
    }
  }

  // ----------------------- Barge-in -----------------------
  function triggerBargeIn() {
    if (!state.currentTurnId) return;
    log("Barge-in at", state.playbackHeadMs, "ms; chars heard:", state.playbackHeadChars);
    // Stop audio playback immediately
    if (state.audioCtx) {
      // Suspend + recreate to silence currently-scheduled buffers
      state.audioCtx.suspend().then(() => {
        state.audioCtx = null;
      });
    }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    stopPlaybackHeadTracking();
    send({
      type: "barge_in",
      played_audio_ms: Math.round(state.playbackHeadMs),
      heard_text_index: state.playbackHeadChars,
      session_id: state.sessionId,
    });
    // Mark the current transcript entry as interrupted
    const entry = state.transcriptEntries.find(
      (e) => e.turn_id === state.currentTurnId && e.role === "assistant"
    );
    if (entry) {
      entry.interrupted = true;
      renderTranscriptEntry(entry);
    }
  }

  function handleBargeInAck(msg) {
    log("Barge-in acknowledged:", msg);
    // Update the transcript entry with heard/discarded split
    const entry = state.transcriptEntries.find(
      (e) => e.turn_id === state.currentTurnId && e.role === "assistant"
    );
    if (entry) {
      entry.heard_text = msg.heard_text;
      entry.discarded_text = msg.discarded_text;
      renderTranscriptEntry(entry);
    }
    addTranscriptEntry(
      "system",
      `Barge-in: heard ${msg.heard_chars}/${msg.total_chars} chars (${msg.truncation_method}).`
    );
    state.currentTurnId = null;
    state.currentTurnText = "";
    state.playbackHeadMs = 0;
    state.playbackHeadChars = 0;
    updatePlaybackHeadUI();
  }

  // ----------------------- Tool calls + results -----------------------
  function handleToolCall(msg) {
    const entry = {
      action_id: msg.action_id,
      tool: msg.tool,
      args: msg.args,
      risk_level: msg.risk_level,
      summary: msg.summary,
      result: null,
    };
    state.pendingActions.set(msg.action_id, entry);
    renderToolLog();
  }

  function handleToolResult(msg) {
    const entry = state.pendingActions.get(msg.action_id);
    if (entry) {
      entry.result = {
        success: msg.success,
        summary: msg.summary,
      };
    }
    state.toolCallResults.set(msg.action_id, msg);
    renderToolLog();

    // If the result includes a _weya_dispatch payload, render that
    if (msg.data && msg.data._weya_dispatch) {
      // Not currently sent by server in data; we render weya from the WS event
    }
  }

  function handleWeyaDispatch(msg) {
    const entry = {
      channels: msg.channels,
      payload_summary: msg.payload_summary,
      full_payload: msg.full_payload,
      simulated: msg.full_payload && msg.full_payload.simulated !== false,
    };
    renderWeyaEntry(entry);
  }

  function handleConfirmationRequest(msg) {
    state.pendingActionId = msg.action_id;
    const entry = state.pendingActions.get(msg.action_id);
    els.pendingAction.innerHTML = `
      <div class="pending-action-detail">
        <strong>⚠ HIGH-RISK ACTION PENDING</strong>
        ${entry ? escapeHtml(entry.summary) : escapeHtml(msg.prompt_text)}
      </div>
      <div style="margin-top:8px; font-size:12px; color: var(--text-1);">
        ${escapeHtml(msg.prompt_text)}
      </div>
    `;
    els.pendingControls.classList.remove("hidden");
    addTranscriptEntry("system", `Confirmation requested: ${msg.prompt_text}`);
  }

  function handleStateUpdate(msg) {
    setUrgency(msg.urgency_tier || "calm");
    els.sessionState.textContent = JSON.stringify(
      {
        session_id: msg.session_id,
        incident_id: msg.incident_id,
        paramedic_id: msg.paramedic_id,
        urgency_tier: msg.urgency_tier,
        patient_summary: msg.patient_summary,
        pending_action: msg.pending_action,
      },
      null,
      2
    );
  }

  // ----------------------- UI rendering -----------------------
  function addTranscriptEntry(role, text) {
    const entry = { role, text, el: null };
    state.transcriptEntries.push(entry);
    renderTranscriptEntry(entry);
    return entry;
  }

  function renderTranscriptEntry(entry) {
    if (!entry.el) {
      entry.el = document.createElement("div");
      entry.el.className = `transcript-entry ${entry.role}`;
      els.transcript.appendChild(entry.el);
    }
    let html = `<span class="role">${entry.role.toUpperCase()}</span>`;
    if (entry.role === "assistant" && entry.interrupted) {
      const heard = escapeHtml(entry.heard_text || "");
      const discarded = escapeHtml(entry.discarded_text || "");
      html += `<span class="heard-tag">HEARD</span> `;
      html += `<span>${heard}</span>`;
      if (discarded) {
        html += ` <span class="discarded">${discarded}</span>`;
      }
    } else {
      html += `<span>${escapeHtml(entry.text)}</span>`;
    }
    if (entry.partial) {
      entry.el.classList.add("partial");
    } else {
      entry.el.classList.remove("partial");
    }
    if (entry.interrupted) {
      entry.el.classList.add("interrupted");
    }
    entry.el.innerHTML = html;
    els.transcript.scrollTop = els.transcript.scrollHeight;
  }

  function renderToolLog() {
    if (state.pendingActions.size === 0) {
      els.toolLog.innerHTML = `<div class="tool-empty">No tool calls yet.</div>`;
      return;
    }
    const html = Array.from(state.pendingActions.values())
      .map((e) => {
        const resultHtml = e.result
          ? `<div class="tool-result ${e.result.success ? "" : "failed"}">${
              e.result.success ? "✓" : "✗"
            } ${escapeHtml(e.result.summary)}</div>`
          : "";
        return `
          <div class="tool-entry ${e.risk_level}">
            <div>
              <span class="tool-name">${escapeHtml(e.tool)}</span>
              <span class="tool-risk">${e.risk_level.toUpperCase()}</span>
            </div>
            <div class="tool-summary">${escapeHtml(e.summary)}</div>
            ${resultHtml}
          </div>`;
      })
      .join("");
    els.toolLog.innerHTML = html;
    els.toolLog.scrollTop = els.toolLog.scrollHeight;
  }

  function renderWeyaEntry(entry) {
    const wasEmpty = els.weyaLog.querySelector(".weya-empty");
    if (wasEmpty) els.weyaLog.innerHTML = "";
    const channelsHtml = entry.channels
      .map((c) => `<span class="weya-channel">${escapeHtml(c)}</span>`)
      .join("");
    const div = document.createElement("div");
    div.className = `weya-entry ${entry.simulated ? "simulated" : ""}`;
    div.innerHTML = `
      <div class="weya-channels">${channelsHtml}</div>
      <div class="weya-summary">${escapeHtml(entry.payload_summary)}</div>
      <pre>${escapeHtml(JSON.stringify(entry.full_payload, null, 2))}</pre>
    `;
    els.weyaLog.appendChild(div);
    els.weyaLog.scrollTop = els.weyaLog.scrollHeight;
  }

  // ----------------------- Speech Recognition (STT) -----------------------
  function initSpeechRecognition() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      log("SpeechRecognition not supported in this browser. Use text input.");
      els.micToggle.disabled = true;
      els.micToggle.title = "SpeechRecognition not supported. Use text input.";
      return;
    }
    state.recognition = new SR();
    state.recognition.continuous = true;
    state.recognition.interimResults = true;
    state.recognition.lang = "en-US";

    state.recognition.onresult = (event) => {
      let finalTranscript = "";
      let interimTranscript = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const result = event.results[i];
        if (result.isFinal) {
          finalTranscript += result[0].transcript;
        } else {
          interimTranscript += result[0].transcript;
        }
      }
      // Barge-in: if there's an in-flight assistant turn + any speech, interrupt
      if (state.currentTurnId && (finalTranscript || interimTranscript.trim().length > 3)) {
        triggerBargeIn();
      }
      if (finalTranscript.trim()) {
        addTranscriptEntry("user", finalTranscript.trim());
        send({
          type: "transcript",
          text: finalTranscript.trim(),
          is_final: true,
          paramedic_id: state.paramedicId,
          incident_id: state.incidentId,
        });
      }
    };

    state.recognition.onerror = (e) => {
      log("SpeechRecognition error:", e.error);
      if (e.error === "not-allowed") {
        setStatus("Mic blocked", "disconnected");
      }
    };

    state.recognition.onend = () => {
      // Auto-restart if mic is still supposed to be on
      if (state.micActive) {
        try {
          state.recognition.start();
        } catch (err) {
          log("SpeechRecognition restart failed:", err);
        }
      }
    };
  }

  function toggleMic() {
    if (!state.recognition) {
      initSpeechRecognition();
      if (!state.recognition) return;
    }
    if (state.micActive) {
      state.micActive = false;
      state.recognition.stop();
      els.micToggle.innerHTML = `<span class="icon-mic-on">🎙</span>`;
      els.micToggle.title = "Microphone off";
    } else {
      state.micActive = true;
      try {
        state.recognition.start();
      } catch (err) {
        log("SpeechRecognition start failed:", err);
      }
      els.micToggle.innerHTML = `<span class="icon-mic-on" style="color:var(--danger)">🔴</span>`;
      els.micToggle.title = "Microphone on";
    }
  }

  // ----------------------- Demo moments -----------------------
  const DEMO_SCRIPTS = {
    1: "35-year-old male, severe crush injury to left leg, BP 82 over 50, pulse 134. What is the resuscitation protocol?",
    2: "Search protocols for crush injury in an adult.",
    3: "Give me the fluid resuscitation dose in 11 words.",
    4: "Alert ER Trauma Team Alpha for incoming crush injury.",
    5: "STOP! BP dropped to 65! Switching to push-dose pressors!",
  };

  function runDemo(num) {
    const text = DEMO_SCRIPTS[num];
    if (!text) return;
    if (num === 5) {
      // Barge-in demo - trigger barge then send the new utterance
      triggerBargeIn();
      setTimeout(() => sendUserText(text), 200);
    } else {
      sendUserText(text);
    }
  }

  function sendUserText(text) {
    addTranscriptEntry("user", text);
    send({
      type: "text_input",
      text,
      paramedic_id: state.paramedicId,
      incident_id: state.incidentId,
    });
  }

  // ----------------------- Event wiring -----------------------
  els.setupForm.addEventListener("submit", (e) => {
    e.preventDefault();
    state.paramedicId = els.paramedicId.value.trim();
    state.incidentId = els.incidentId.value.trim();
    state.patientAge = els.patientAge.value;
    state.patientSex = els.patientSex.value;
    if (!state.paramedicId || !state.incidentId) return;
    // Clear UI state from any previous session
    clearUIState();
    els.setupPanel.classList.add("hidden");
    els.workspace.classList.remove("hidden");
    els.demoPanel.classList.remove("hidden");
    setStatus("Connecting...", "disconnected");
    connectWebSocket();
    // Pre-init speech recognition so user can hit mic button instantly
    initSpeechRecognition();
  });

  function clearUIState() {
    // Clear transcript
    state.transcriptEntries = [];
    els.transcript.innerHTML = "";
    // Clear tool calls
    state.pendingActions = new Map();
    state.toolCallResults = new Map();
    els.toolLog.innerHTML = `<div class="tool-empty">No tool calls yet.</div>`;
    // Clear Weya log
    els.weyaLog.innerHTML = `<div class="weya-empty">No dispatches yet.</div>`;
    // Clear pending action panel
    state.pendingActionId = null;
    els.pendingAction.innerHTML = `<div class="pending-empty">No pending high-risk actions.</div>`;
    els.pendingControls.classList.add("hidden");
    // Reset playback head
    state.currentTurnId = null;
    state.currentTurnText = "";
    state.playbackHeadMs = 0;
    state.playbackHeadChars = 0;
    updatePlaybackHeadUI();
    // Reset waveform
    state.waveformBuffer = new Array(128).fill(0);
    drawWaveform();
    // Cancel any ongoing speech
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    log("UI state cleared for new session");
  }

  els.micToggle.addEventListener("click", toggleMic);
  els.bargeBtn.addEventListener("click", triggerBargeIn);

  els.hangupBtn.addEventListener("click", () => {
    if (state.ws) {
      send({ type: "close_session", session_id: state.sessionId });
      state.ws.close();
    }
    els.workspace.classList.add("hidden");
    els.demoPanel.classList.add("hidden");
    els.setupPanel.classList.remove("hidden");
    setStatus("Disconnected", "disconnected");
  });

  els.textSend.addEventListener("click", () => {
    const text = els.textInput.value.trim();
    if (text) {
      sendUserText(text);
      els.textInput.value = "";
    }
  });
  els.textInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      els.textSend.click();
    }
  });

  els.confirmBtn.addEventListener("click", () => {
    if (state.pendingActionId) {
      send({
        type: "confirm",
        session_id: state.sessionId,
        pending_action_id: state.pendingActionId,
      });
      state.pendingActionId = null;
      els.pendingAction.innerHTML = `<div class="pending-empty">No pending high-risk actions.</div>`;
      els.pendingControls.classList.add("hidden");
    }
  });
  els.cancelBtn.addEventListener("click", () => {
    if (state.pendingActionId) {
      send({
        type: "cancel",
        session_id: state.sessionId,
        pending_action_id: state.pendingActionId,
      });
      state.pendingActionId = null;
      els.pendingAction.innerHTML = `<div class="pending-empty">No pending high-risk actions.</div>`;
      els.pendingControls.classList.add("hidden");
    }
  });

  document.querySelectorAll(".demo-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const num = parseInt(btn.dataset.demo, 10);
      runDemo(num);
    });
  });

  // ----------------------- Init -----------------------
  loadCapabilities();
  drawWaveform();
  log("Aegis client initialized.");
})();
