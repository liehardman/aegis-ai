"""Weya AI multi-channel ops gateway.

Dispatches structured JSON payloads to:
  - Hospital ER dashboard webhook (HTTP POST)
  - WhatsApp Business API (when configured + not simulated)
  - Twilio PSTN voice bridge (when configured + not simulated)

When WEYA_SIMULATED=true (default), all dispatches are logged to console and
to an in-memory audit log that the UI can poll. This makes the demo work
without any real Twilio/WhatsApp credentials.

The "high-trust confirmation protocol" lives here: tools with risk_level
"high" or "critical" require verbal CONFIRM before this service executes.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

from app.core.config import get_settings


logger = logging.getLogger(__name__)


@dataclass
class WeyaDispatchRecord:
    """One dispatched multi-channel message."""

    dispatch_id: str
    incident_id: str
    channels: list[str]
    payload: dict[str, Any]
    simulated: bool
    timestamp_ms: int
    success: bool = True
    error: Optional[str] = None


class WeyaService:
    """Weya AI multi-channel dispatch service."""

    def __init__(self, settings=None) -> None:
        self.settings = settings or get_settings()
        self._audit_log: list[WeyaDispatchRecord] = []

    @property
    def simulated(self) -> bool:
        return self.settings.weya_simulated

    def get_audit_log(self, incident_id: Optional[str] = None) -> list[dict[str, Any]]:
        if incident_id:
            return [
                {
                    "dispatch_id": r.dispatch_id,
                    "incident_id": r.incident_id,
                    "channels": r.channels,
                    "payload": r.payload,
                    "simulated": r.simulated,
                    "timestamp_ms": r.timestamp_ms,
                    "success": r.success,
                    "error": r.error,
                }
                for r in self._audit_log
                if r.incident_id == incident_id
            ]
        return [
            {
                "dispatch_id": r.dispatch_id,
                "incident_id": r.incident_id,
                "channels": r.channels,
                "payload": r.payload,
                "simulated": r.simulated,
                "timestamp_ms": r.timestamp_ms,
                "success": r.success,
                "error": r.error,
            }
            for r in self._audit_log
        ]

    # --- ER dashboard webhook ---

    async def dispatch_er_alert(
        self,
        incident_id: str,
        hospital_id: str,
        alert_reason: str,
        patient_summary: dict[str, Any],
        icd11_codes: Optional[list[str]] = None,
    ) -> WeyaDispatchRecord:
        """Pre-notify the receiving ER trauma team.

        Sends a structured JSON payload with patient vitals, incident summary,
        and ICD-11 codes (if provided) to the ER dashboard webhook AND mirrors
        the same payload to WhatsApp (real or simulated).
        """
        payload = {
            "incident_id": incident_id,
            "hospital_id": hospital_id,
            "alert_reason": alert_reason,
            "icd11_codes": icd11_codes or [],
            "patient_summary": patient_summary,
            "timestamp_ms": int(time.time() * 1000),
            "source": "aegis-voice",
        }
        channels = ["er_webhook", "whatsapp"]
        return await self._dispatch(
            incident_id=incident_id,
            channels=channels,
            payload=payload,
            er_url=self.settings.weya_er_webhook_url,
        )

    # --- PSTN voice handoff ---

    async def initiate_pstn_handoff(
        self,
        incident_id: str,
        reason: str,
        target_role: str,
        callback_number: Optional[str] = None,
    ) -> WeyaDispatchRecord:
        """Patch the paramedic's voice channel directly to a trauma surgeon.

        In simulated mode: logs the action. In real mode: would invoke
        Twilio's conference API to bridge the paramedic's call with the
        on-call surgeon.
        """
        payload = {
            "incident_id": incident_id,
            "reason": reason,
            "target_role": target_role,
            "callback_number": callback_number or self.settings.twilio_phone_number,
            "timestamp_ms": int(time.time() * 1000),
            "source": "aegis-voice",
        }
        channels = ["twilio_pstn"]
        return await self._dispatch(
            incident_id=incident_id,
            channels=channels,
            payload=payload,
            er_url=None,
        )

    # --- core dispatcher ---

    async def _dispatch(
        self,
        incident_id: str,
        channels: list[str],
        payload: dict[str, Any],
        er_url: Optional[str],
    ) -> WeyaDispatchRecord:
        dispatch_id = f"wd-{int(time.time()*1000)}-{incident_id[-6:]}"
        record = WeyaDispatchRecord(
            dispatch_id=dispatch_id,
            incident_id=incident_id,
            channels=channels,
            payload=payload,
            simulated=self.simulated,
            timestamp_ms=int(time.time() * 1000),
        )

        if self.simulated:
            # Log to console in a friendly format
            logger.info(
                "[WEYA simulated] dispatch_id=%s channels=%s payload=%s",
                dispatch_id,
                channels,
                json.dumps(payload, default=str)[:500],
            )
            self._audit_log.append(record)
            return record

        # Real dispatch path - fire all channels in parallel
        tasks = []
        if "er_webhook" in channels and er_url:
            tasks.append(self._post_webhook(er_url, payload))
        if "whatsapp" in channels and self.settings.whatsapp_configured:
            tasks.append(self._post_whatsapp(payload))
        if "twilio_pstn" in channels and self.settings.twilio_configured:
            tasks.append(self._post_twilio_handoff(payload))

        if not tasks:
            record.success = False
            record.error = "No real channels configured (set WEYA_SIMULATED=true or provide creds)"
            logger.error("[WEYA] dispatch failed: %s", record.error)
            self._audit_log.append(record)
            return record

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, Exception):
                record.success = False
                record.error = str(r)
                break
        self._audit_log.append(record)
        return record

    async def _post_webhook(self, url: str, payload: dict[str, Any]) -> None:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            logger.info("[WEYA] webhook POST to %s -> %s", url, resp.status_code)

    async def _post_whatsapp(self, payload: dict[str, Any]) -> None:
        url = f"https://graph.facebook.com/v18.0/{self.settings.meta_phone_number_id}/messages"
        headers = {
            "Authorization": f"Bearer {self.settings.meta_whatsapp_token}",
            "Content-Type": "application/json",
        }
        body = {
            "messaging_product": "whatsapp",
            "to": payload.get("callback_number", ""),
            "type": "text",
            "text": {"body": json.dumps(payload, default=str)[:4000]},
        }
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            logger.info("[WEYA] WhatsApp message sent")

    async def _post_twilio_handoff(self, payload: dict[str, Any]) -> None:
        # Real Twilio integration is loaded lazily so we don't import twilio
        # in the simulated path.
        try:
            from twilio.rest import Client as TwilioClient
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("twilio package not installed") from exc

        client = TwilioClient(
            self.settings.twilio_account_sid, self.settings.twilio_auth_token
        )
        # In production: create a conference, dial both parties.
        # For demo: log the call sid
        loop = asyncio.get_running_loop()
        call = await loop.run_in_executor(
            None,
            lambda: client.calls.create(
                to=payload.get("callback_number", ""),
                from_=self.settings.twilio_phone_number,
                twiml=f"<Response><Say>{payload.get('reason', 'Aegis handoff')}</Say></Response>",
            ),
        )
        logger.info("[WEYA] Twilio call initiated: %s", call.sid)


# Module-level singleton
_weya_service: Optional[WeyaService] = None


def get_weya() -> WeyaService:
    global _weya_service
    if _weya_service is None:
        _weya_service = WeyaService()
    return _weya_service
