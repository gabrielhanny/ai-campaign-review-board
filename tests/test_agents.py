"""Unit tests for app.agents.factory (agent construction).

Constructing an AG2 ConversableAgent only builds local client objects — it
never makes a network call, so these tests use real (fake-keyed) Settings
and real agent construction rather than mocks. No API credits are spent.
"""
from __future__ import annotations

import autogen
import pytest

from app.agents.factory import build_agent, build_all_agents
from app.agents.roles import (
    ALL_ROLES,
    BRAND_COPY_SPECIALIST,
    CREATIVE_DIRECTOR,
    MARKETING_STRATEGIST,
)
from app.config.providers import DEFAULT_TEMPERATURE
from app.config.settings import Settings


def make_settings(**overrides) -> Settings:
    data = dict(
        openai_api_key="sk-test-openai",
        google_api_key="test-google-key",
        anthropic_api_key="test-anthropic-key",
    )
    data.update(overrides)
    return Settings(_env_file=None, **data)


class TestBuildAgent:
    def test_returns_conversable_agent_with_role_identity(self):
        settings = make_settings()
        agent = build_agent(MARKETING_STRATEGIST, settings)
        assert isinstance(agent, autogen.ConversableAgent)
        assert agent.name == "marketing_strategist"
        assert agent.system_message == MARKETING_STRATEGIST.system_message
        assert agent.human_input_mode == "NEVER"

    def test_brand_copy_specialist_uses_openai_model(self):
        settings = make_settings()
        agent = build_agent(BRAND_COPY_SPECIALIST, settings)
        entry = agent.llm_config.config_list[0]
        assert entry.model == settings.openai_model
        assert entry.api_type == "openai"

    def test_brand_copy_specialist_omits_temperature_for_gpt5_default(self):
        """The default openai_model (gpt-5-mini) rejects an explicit
        temperature — confirmed via manual smoke test against the real API.
        This must not affect the Gemini/Anthropic agents (see below)."""
        settings = make_settings()
        agent = build_agent(BRAND_COPY_SPECIALIST, settings)
        entry = agent.llm_config.config_list[0]
        assert entry.temperature is None

    def test_marketing_strategist_uses_gemini_model(self):
        settings = make_settings()
        agent = build_agent(MARKETING_STRATEGIST, settings)
        entry = agent.llm_config.config_list[0]
        assert entry.model == settings.gemini_model
        assert entry.api_type == "google"
        assert entry.temperature == DEFAULT_TEMPERATURE

    def test_creative_director_uses_anthropic_model(self):
        settings = make_settings()
        agent = build_agent(CREATIVE_DIRECTOR, settings)
        entry = agent.llm_config.config_list[0]
        assert entry.model == settings.anthropic_model
        assert entry.api_type == "anthropic"
        assert entry.temperature == DEFAULT_TEMPERATURE

    def test_missing_key_raises_before_agent_is_built(self):
        settings = make_settings(anthropic_api_key=None)
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            build_agent(CREATIVE_DIRECTOR, settings)


class TestBuildAllAgents:
    def test_builds_one_agent_per_role(self):
        settings = make_settings()
        agents = build_all_agents(settings)
        assert set(agents.keys()) == {spec.role.value for spec in ALL_ROLES}
        for spec in ALL_ROLES:
            assert agents[spec.role.value].name == spec.role.value
