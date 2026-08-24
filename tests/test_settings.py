"""Unit tests for Settings/get_settings.

No network calls. `_env_file=None` is used throughout so tests never read a
real .env file, and secret values used here are dummy test strings only.
"""
from __future__ import annotations

import pytest

from app.config.settings import Settings, get_settings

ENV_VARS = ["OPENAI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "N8N_WEBHOOK_URL", "APP_ENV"]


@pytest.fixture(autouse=True)
def clear_settings_cache_and_env(monkeypatch):
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_default_app_env():
    settings = Settings(_env_file=None)
    assert settings.app_env == "development"


def test_missing_keys_report_as_not_configured():
    settings = Settings(_env_file=None)
    assert settings.has_openai_key is False
    assert settings.has_google_key is False
    assert settings.has_anthropic_key is False
    assert settings.has_n8n_webhook is False


def test_keys_loaded_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("N8N_WEBHOOK_URL", "https://example.com/webhook")

    settings = Settings(_env_file=None)

    assert settings.has_openai_key is True
    assert settings.has_google_key is True
    assert settings.has_anthropic_key is True
    assert settings.has_n8n_webhook is True
    assert settings.openai_api_key.get_secret_value() == "sk-test-openai"


def test_secret_values_are_not_exposed_in_repr_or_str(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value")
    settings = Settings(_env_file=None)
    assert "sk-super-secret-value" not in repr(settings)
    assert "sk-super-secret-value" not in str(settings)


def test_get_settings_is_cached(monkeypatch):
    monkeypatch.setenv("APP_ENV", "testing")
    first = get_settings()
    second = get_settings()
    assert first is second
    assert first.app_env == "testing"
