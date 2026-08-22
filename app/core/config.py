"""Application configuration loaded from environment variables.

All secrets live in .env (never committed). See .env.example for full reference.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Aegis runtime settings.

    All fields are populated from environment variables / .env file.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LLM (OpenRouter) ---
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_model: str = Field(
        default="anthropic/claude-3.5-sonnet", alias="OPENROUTER_MODEL"
    )
    openrouter_site: str = Field(default="aegis-voice", alias="OPENROUTER_SITE")
    openrouter_app_name: str = Field(default="Aegis", alias="OPENROUTER_APP_NAME")

    # --- Rime TTS ---
    rime_api_key: str = Field(default="", alias="RIME_API_KEY")
    rime_model: str = Field(default="mistv3", alias="RIME_MODEL")
    rime_voice: str = Field(default="lily", alias="RIME_VOICE")
    rime_sample_rate: int = Field(default=24000, alias="RIME_SAMPLE_RATE")
    rime_allow_browser_fallback: bool = Field(
        default=True, alias="RIME_ALLOW_BROWSER_FALLBACK"
    )

    # --- Qdrant ---
    qdrant_mode: Literal["memory", "docker", "cloud"] = Field(
        default="memory", alias="QDRANT_MODE"
    )
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_api_key: str = Field(default="", alias="QDRANT_API_KEY")

    # --- Weya ---
    weya_simulated: bool = Field(default=True, alias="WEYA_SIMULATED")
    weya_er_webhook_url: str = Field(
        default="https://example.com/er-dashboard/incoming",
        alias="WEYA_ER_WEBHOOK_URL",
    )
    meta_whatsapp_token: str = Field(default="", alias="META_WHATSAPP_TOKEN")
    meta_phone_number_id: str = Field(default="", alias="META_PHONE_NUMBER_ID")
    twilio_account_sid: str = Field(default="", alias="TWILIO_ACCOUNT_SID")
    twilio_auth_token: str = Field(default="", alias="TWILIO_AUTH_TOKEN")
    twilio_phone_number: str = Field(default="", alias="TWILIO_PHONE_NUMBER")

    # --- Server ---
    aegis_host: str = Field(default="0.0.0.0", alias="AEGIS_HOST")
    aegis_port: int = Field(default=8000, alias="AEGIS_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # --- Defaults ---
    default_paramedic_id: str = Field(default="PARA-9021", alias="DEFAULT_PARAMEDIC_ID")
    default_hospital_id: str = Field(
        default="HOSP-ER-ALPHA", alias="DEFAULT_HOSPITAL_ID"
    )

    # --- Computed capability flags ---
    @computed_field  # type: ignore[misc]
    @property
    def rime_available(self) -> bool:
        """True if Rime API key is configured and we should attempt real Rime calls."""
        return bool(self.rime_api_key and self.rime_api_key.strip())

    @computed_field  # type: ignore[misc]
    @property
    def openrouter_available(self) -> bool:
        return bool(self.openrouter_api_key and self.openrouter_api_key.strip())

    @computed_field  # type: ignore[misc]
    @property
    def twilio_configured(self) -> bool:
        return bool(
            self.twilio_account_sid
            and self.twilio_auth_token
            and self.twilio_phone_number
        )

    @computed_field  # type: ignore[misc]
    @property
    def whatsapp_configured(self) -> bool:
        return bool(self.meta_whatsapp_token and self.meta_phone_number_id)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings accessor.

    Use this everywhere instead of constructing `Settings()` directly so that
    we only parse env vars once per process lifetime and tests can override
    via `get_settings.cache_clear()`.
    """
    return Settings()
