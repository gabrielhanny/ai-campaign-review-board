"""Provider/model configuration for the review board's LLM-backed agents.

Deliberately separate from agent role definitions (system prompts, persona
behavior — see app/agents/roles.py): this module only answers "which
provider, which model, which credentials, which generation parameters".
Keeping the two apart means a model swap never touches prompt text and vice
versa, and a provider-specific quirk (like the one below) never leaks into
the agents that don't have it.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict

from app.config.settings import Settings

# AG2's OpenAIWrapper (autogen/oai/client.py in ag2==0.14.0) dispatches each
# config_list entry on its "api_type" field: unset/"openai" uses the native
# OpenAI client, "google" routes to GeminiClient, "anthropic" routes to
# AnthropicClient. These strings are that dispatch key, not display labels.
DEFAULT_TEMPERATURE = 0.4

# OpenAI's gpt-5 family only supports its default sampling temperature and
# rejects an explicit `temperature` value — confirmed via manual smoke test:
# gpt-5-mini returns a real API error for temperature=0.4. Matched by prefix
# so any gpt-5-family model swapped in via OPENAI_MODEL is covered, not just
# the exact default. This is an OpenAI-specific quirk; Gemini and Anthropic
# configs are unaffected.
_OPENAI_FIXED_TEMPERATURE_PREFIXES = ("gpt-5",)


def _openai_model_supports_custom_temperature(model: str) -> bool:
    return not model.startswith(_OPENAI_FIXED_TEMPERATURE_PREFIXES)


class Provider(str, Enum):
    OPENAI = "openai"
    GOOGLE_GEMINI = "google-gemini"
    ANTHROPIC = "anthropic"


def build_llm_config(provider: Provider, settings: Settings) -> Dict[str, Any]:
    """Build an AG2 llm_config dict for the given provider.

    Raises ValueError if the required API key is not configured — this is
    treated as a config error, not something to work around silently.
    """
    if provider is Provider.OPENAI:
        if settings.openai_api_key is None:
            raise ValueError("OPENAI_API_KEY is not set")
        config_list = [
            {
                "model": settings.openai_model,
                "api_key": settings.openai_api_key.get_secret_value(),
            }
        ]
        config: Dict[str, Any] = {"config_list": config_list}
        if _openai_model_supports_custom_temperature(settings.openai_model):
            config["temperature"] = DEFAULT_TEMPERATURE
        return config

    elif provider is Provider.GOOGLE_GEMINI:
        if settings.google_api_key is None:
            raise ValueError("GOOGLE_API_KEY is not set")
        config_list = [
            {
                "api_type": "google",
                "model": settings.gemini_model,
                "api_key": settings.google_api_key.get_secret_value(),
            }
        ]
        return {"config_list": config_list, "temperature": DEFAULT_TEMPERATURE}

    elif provider is Provider.ANTHROPIC:
        if settings.anthropic_api_key is None:
            raise ValueError("ANTHROPIC_API_KEY is not set")
        config_list = [
            {
                "api_type": "anthropic",
                "model": settings.anthropic_model,
                "api_key": settings.anthropic_api_key.get_secret_value(),
            }
        ]
        return {"config_list": config_list, "temperature": DEFAULT_TEMPERATURE}

    else:  # pragma: no cover - Provider is a closed enum
        raise ValueError(f"Unknown provider: {provider}")
