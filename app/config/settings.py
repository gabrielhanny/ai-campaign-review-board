"""Application configuration, loaded from environment variables / .env.

Secrets are stored as SecretStr and must never be logged or printed in
plain text. Call `.get_secret_value()` only at the point of use (e.g. when
constructing an LLM client) — never for logging or debugging output.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: Optional[SecretStr] = None
    google_api_key: Optional[SecretStr] = None
    anthropic_api_key: Optional[SecretStr] = None
    n8n_webhook_url: Optional[str] = None
    # Recipient for the Phase 6 "Send Approved Review" email. Read here (not
    # collected in the UI) and carried in the outbound payload, so the n8n
    # workflow itself stays environment-agnostic — see
    # app/integrations/n8n.py and README "Phase 6".
    review_delivery_email: Optional[str] = None
    app_env: str = "development"

    # Cost-conscious development defaults — override via env vars (e.g.
    # OPENAI_MODEL=gpt-4o) without touching code. See app/config/providers.py
    # for how these are turned into AG2 llm_config entries, and README.md
    # "Chosen Models" for why each default was picked.
    openai_model: str = "gpt-5-mini"
    gemini_model: str = "gemini-3.6-flash"
    anthropic_model: str = "claude-haiku-4-5"

    @property
    def has_openai_key(self) -> bool:
        return self.openai_api_key is not None

    @property
    def has_google_key(self) -> bool:
        return self.google_api_key is not None

    @property
    def has_anthropic_key(self) -> bool:
        return self.anthropic_api_key is not None

    @property
    def has_n8n_webhook(self) -> bool:
        return bool(self.n8n_webhook_url)


@lru_cache
def get_settings() -> Settings:
    """Return a process-wide cached Settings instance."""
    return Settings()
