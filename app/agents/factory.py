"""Constructs AG2 ConversableAgent instances for the review board.

Each agent pairs a role spec (app.agents.roles) with provider credentials
(app.config.providers). No AutoGen GroupChat/GroupChatManager here yet —
that's Phase 3 (app/workflows).

human_input_mode="NEVER" on every agent: these agents only talk to each
other inside a (future) GroupChat. The human approve/revise step happens
outside that loop, in the UI (Phase 5) — not via AutoGen's interactive
input() prompts.
"""
from __future__ import annotations

from typing import Dict, Optional

import autogen

from app.agents.roles import ALL_ROLES, AgentRoleSpec
from app.config.providers import build_llm_config
from app.config.settings import Settings, get_settings


def build_agent(
    role_spec: AgentRoleSpec, settings: Optional[Settings] = None
) -> autogen.ConversableAgent:
    """Construct a single provider-backed ConversableAgent for one role."""
    settings = settings or get_settings()
    llm_config = build_llm_config(role_spec.provider, settings)
    return autogen.ConversableAgent(
        name=role_spec.role.value,
        system_message=role_spec.system_message,
        llm_config=llm_config,
        human_input_mode="NEVER",
    )


def build_all_agents(
    settings: Optional[Settings] = None,
) -> Dict[str, autogen.ConversableAgent]:
    """Construct all three review-board agents, keyed by role value."""
    settings = settings or get_settings()
    return {spec.role.value: build_agent(spec, settings) for spec in ALL_ROLES}
