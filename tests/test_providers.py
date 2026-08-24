"""Unit tests for app.config.providers.build_llm_config.

Pure config-construction logic — no network calls, no AG2/provider client
instantiation (that only happens when the dict is handed to an agent).
"""
from __future__ import annotations

import pytest

from app.config.providers import DEFAULT_TEMPERATURE, Provider, build_llm_config
from app.config.settings import Settings


def make_settings(**overrides) -> Settings:
    data = dict(
        openai_api_key="sk-test-openai",
        google_api_key="test-google-key",
        anthropic_api_key="test-anthropic-key",
    )
    data.update(overrides)
    return Settings(_env_file=None, **data)


class TestBuildLlmConfigOpenAI:
    def test_config_shape(self):
        settings = make_settings()
        config = build_llm_config(Provider.OPENAI, settings)
        entry = config["config_list"][0]
        assert entry["model"] == settings.openai_model
        assert entry["api_key"] == "sk-test-openai"
        assert "api_type" not in entry  # unset => AG2 defaults to native OpenAI client

    def test_missing_key_raises(self):
        settings = make_settings(openai_api_key=None)
        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            build_llm_config(Provider.OPENAI, settings)

    def test_gpt5_family_omits_temperature(self):
        """gpt-5-mini (the default) rejects an explicit temperature — confirmed
        via manual smoke test against the real OpenAI API."""
        settings = make_settings(openai_model="gpt-5-mini")
        config = build_llm_config(Provider.OPENAI, settings)
        assert "temperature" not in config

    def test_other_gpt5_family_models_also_omit_temperature(self):
        settings = make_settings(openai_model="gpt-5-nano")
        config = build_llm_config(Provider.OPENAI, settings)
        assert "temperature" not in config

    def test_pre_gpt5_models_still_get_temperature(self):
        settings = make_settings(openai_model="gpt-4o-mini")
        config = build_llm_config(Provider.OPENAI, settings)
        assert config["temperature"] == DEFAULT_TEMPERATURE


class TestBuildLlmConfigGemini:
    def test_config_shape(self):
        settings = make_settings()
        config = build_llm_config(Provider.GOOGLE_GEMINI, settings)
        entry = config["config_list"][0]
        assert entry["api_type"] == "google"
        assert entry["model"] == settings.gemini_model
        assert entry["api_key"] == "test-google-key"
        assert config["temperature"] == DEFAULT_TEMPERATURE

    def test_missing_key_raises(self):
        settings = make_settings(google_api_key=None)
        with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
            build_llm_config(Provider.GOOGLE_GEMINI, settings)


class TestBuildLlmConfigAnthropic:
    def test_config_shape(self):
        settings = make_settings()
        config = build_llm_config(Provider.ANTHROPIC, settings)
        entry = config["config_list"][0]
        assert entry["api_type"] == "anthropic"
        assert entry["model"] == settings.anthropic_model
        assert entry["api_key"] == "test-anthropic-key"
        assert config["temperature"] == DEFAULT_TEMPERATURE

    def test_missing_key_raises(self):
        settings = make_settings(anthropic_api_key=None)
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            build_llm_config(Provider.ANTHROPIC, settings)
