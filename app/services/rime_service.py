"""Rime Coda / Mist v3 streaming TTS service.

Uses Rime's official API endpoints (https://docs.rime.ai/docs/api-cheat-sheet):

  REST:  POST https://users.rime.ai/v1/rime-tts
  WSS:   wss://users-ws.rime.ai/ws3?speaker=...&modelId=...&audioFormat=...

Auth: Authorization: Bearer <RIME_API_KEY>

WSS protocol (per Rime docs):
  - Synthesis args go in the query string (speaker, modelId, audioFormat)
  - Auth goes in the connection header
  - Send {"text": "..."} messages (buffered by sentence by default)
  - Send {"operation": "eos"} to flush + close
  - Receive JSON events: chunk (base64 audio), timestamps, done, error

REST protocol:
  - POST /v1/rime-tts with JSON body {text, speaker, modelId}
  - Accept header determines audio format (audio/mpeg, audio/wav, audio/L16, etc.)
  - Returns audio bytes directly in response body

Falls back to browser Web Speech Synthesis when Rime is unavailable.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
from dataclasses import dataclass
from typing import AsyncIterator, Optional
from urllib.parse import quote

import httpx
import websockets

from app.core.config import get_settings


logger = logging.getLogger(__name__)


# Official Rime endpoints (https://docs.rime.ai/docs/api-cheat-sheet)
RIME_REST_URL = "https://users.rime.ai/v1/rime-tts"
RIME_WSS_HOST = "wss://users-ws.rime.ai/ws3"


@dataclass
class RimeChunk:
    """One streaming chunk from Rime."""

    audio_b64: str
    sample_rate: int
    is_first: bool
    is_final: bool
    text_offset_start: int = 0
    text_offset_end: int = 0
    # When browser_fallback=True, the client should use Web Speech Synthesis
    # to speak the text rather than decoding audio_b64.
    browser_fallback: bool = False
    fallback_text: str = ""
    # Audio format hint for the client ("mp3", "pcm", "wav")
    audio_format: str = "mp3"


class RimeService:
    """Rime Coda / Mist v3 streaming TTS client with multi-tier fallback."""

    def __init__(self, settings=None) -> None:
        self.settings = settings or get_settings()

    @property
    def available(self) -> bool:
        return self.settings.rime_available

    @property
    def allow_browser_fallback(self) -> bool:
        return self.settings.rime_allow_browser_fallback

    async def stream_speech(
        self,
        text: str,
        model: Optional[str] = None,
        voice: Optional[str] = None,
        speed_alpha: float = 1.0,
    ) -> AsyncIterator[RimeChunk]:
        """Stream audio for `text`. Yields RimeChunk objects.

        Fallback chain: WSS streaming → REST → browser synth.
        """
        if not self.available:
            yield self._browser_fallback_chunk(text)
            return

        # Normalize model ID. Rime expects "mistv3" not "mist v3".
        chosen_model = (model or self.settings.rime_model).lower().replace(" ", "")
        chosen_voice = voice or self.settings.rime_voice

        # Try 1: WebSocket streaming (lowest latency)
        try:
            async for chunk in self._stream_via_ws(
                text, chosen_model, chosen_voice, speed_alpha
            ):
                yield chunk
            return
        except Exception as exc:
            logger.warning("Rime WSS failed (%s); trying REST fallback", exc)

        # Try 2: REST API (single-shot)
        try:
            async for chunk in self._stream_via_rest(
                text, chosen_model, chosen_voice, speed_alpha
            ):
                yield chunk
            return
        except Exception as exc:
            logger.warning("Rime REST failed (%s); falling back to browser synth", exc)

        # Try 3: browser synth
        if not self.allow_browser_fallback:
            raise RuntimeError("All TTS methods failed and browser fallback is disabled")
        yield self._browser_fallback_chunk(text)

    def _browser_fallback_chunk(self, text: str) -> RimeChunk:
        return RimeChunk(
            audio_b64="",
            sample_rate=self.settings.rime_sample_rate,
            is_first=True,
            is_final=True,
            text_offset_start=0,
            text_offset_end=len(text),
            browser_fallback=True,
            fallback_text=text,
        )

    async def _stream_via_ws(
        self,
        text: str,
        model: str,
        voice: str,
        speed_alpha: float,
    ) -> AsyncIterator[RimeChunk]:
        """Stream via Rime's /ws3 WebSocket endpoint.

        Protocol (per https://docs.rime.ai/docs/api-cheat-sheet):
          - Synthesis args in query string: speaker, modelId, audioFormat
          - Auth in connection header
          - Send {"text": "..."} then {"operation": "eos"}
          - Receive JSON events: chunk (base64 audio), timestamps, done, error
        """
        # Build WSS URL with query params
        params = {
            "speaker": voice,
            "modelId": model,
            "audioFormat": "mp3",  # client decodes mp3 natively
        }
        query_string = "&".join(f"{k}={quote(str(v))}" for k, v in params.items())
        url = f"{RIME_WSS_HOST}?{query_string}"

        headers = {"Authorization": f"Bearer {self.settings.rime_api_key}"}

        logger.info("Rime WSS connecting: %s (model=%s speaker=%s)", url, model, voice)

        async with websockets.connect(
            url,
            additional_headers=headers,
            open_timeout=10,
            close_timeout=5,
        ) as ws:
            # Send text, then end-of-stream signal
            await ws.send(json.dumps({"text": text}))
            await ws.send(json.dumps({"operation": "eos"}))

            first_byte_sent = False
            async for raw in ws:
                if isinstance(raw, bytes):
                    # Shouldn't happen per Rime docs (all events are JSON), but handle it
                    logger.warning("Rime WSS received unexpected binary frame: %d bytes", len(raw))
                    continue

                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    logger.warning("Rime WSS received non-JSON frame: %s", raw[:200])
                    continue

                etype = event.get("type")
                if etype == "chunk":
                    audio_b64 = event.get("data", "")
                    if not audio_b64:
                        continue
                    yield RimeChunk(
                        audio_b64=audio_b64,
                        sample_rate=self.settings.rime_sample_rate,
                        is_first=not first_byte_sent,
                        is_final=False,
                        audio_format="mp3",
                    )
                    first_byte_sent = True
                elif etype == "done":
                    yield RimeChunk(
                        audio_b64="",
                        sample_rate=self.settings.rime_sample_rate,
                        is_first=not first_byte_sent,
                        is_final=True,
                        audio_format="mp3",
                    )
                    return
                elif etype == "error":
                    raise RuntimeError(f"Rime WSS error event: {event}")
                elif etype == "timestamps":
                    # Word-level timing data — useful for future barge-in precision
                    logger.debug("Rime WSS timestamps: %s", event.get("word_timestamps", {}))
                else:
                    logger.debug("Rime WSS event type=%s: %s", etype, event)

            # Stream ended without explicit done event
            yield RimeChunk(
                audio_b64="",
                sample_rate=self.settings.rime_sample_rate,
                is_first=not first_byte_sent,
                is_final=True,
                audio_format="mp3",
            )

    async def _stream_via_rest(
        self,
        text: str,
        model: str,
        voice: str,
        speed_alpha: float,
    ) -> AsyncIterator[RimeChunk]:
        """POST to Rime's REST API. Single-shot, returns full audio as one chunk."""
        headers = {
            "Authorization": f"Bearer {self.settings.rime_api_key}",
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        }
        payload = {
            "text": text,
            "speaker": voice,
            "modelId": model,
        }
        # Rime REST supports optional speedAlpha
        if speed_alpha != 1.0:
            payload["speedAlpha"] = speed_alpha

        logger.info(
            "Rime REST POST %s (model=%s speaker=%s text_len=%d)",
            RIME_REST_URL,
            model,
            voice,
            len(text),
        )

        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(RIME_REST_URL, headers=headers, json=payload)
            resp.raise_for_status()

            audio_bytes = resp.content
            if not audio_bytes:
                raise RuntimeError("Rime REST returned empty audio")

            audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
            logger.info(
                "Rime REST success: %d bytes mp3 audio for %d chars text",
                len(audio_bytes),
                len(text),
            )
            yield RimeChunk(
                audio_b64=audio_b64,
                sample_rate=self.settings.rime_sample_rate,
                is_first=True,
                is_final=True,
                text_offset_start=0,
                text_offset_end=len(text),
                audio_format="mp3",
            )


# Module-level singleton
_rime_service: Optional[RimeService] = None


def get_rime() -> RimeService:
    global _rime_service
    if _rime_service is None:
        _rime_service = RimeService()
    return _rime_service
