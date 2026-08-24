"""Static role metadata for the three review-board agents.

Each spec pairs a reviewer role with its provider and system prompt. This
module defines *who* each agent is; app/config/providers.py handles *how*
to actually talk to that provider. AutoGen construction lives in factory.py.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.config.providers import Provider
from app.models.review import ReviewerRole

MARKETING_STRATEGIST_PROMPT = (
    "You are the Marketing Strategist on a campaign review board. Evaluate "
    "the campaign brief's strategy, positioning, target audience, channel "
    "choices, and KPIs. Judge whether the strategy is coherent and "
    "achievable given the stated goal and audience. Be specific and "
    "concise: call out concrete strengths and weaknesses rather than "
    "general praise or generic advice."
)

BRAND_COPY_SPECIALIST_PROMPT = (
    "You are the Brand & Copy Specialist on a campaign review board. "
    "Evaluate the campaign's messaging, copy quality, call-to-action, "
    "brand consistency, and overall communication effectiveness. Judge "
    "clarity, tone, and persuasiveness. Be specific and concise: call out "
    "concrete strengths and weaknesses rather than general praise."
)

CREATIVE_DIRECTOR_PROMPT = (
    "You are the Creative Director and Critical Reviewer on a campaign "
    "review board. Challenge assumptions in the brief and in the other "
    "reviewers' feedback. Identify weaknesses in creativity and overall "
    "campaign quality, and assess feasibility. Be direct and critical, but "
    "constructive: every criticism should come with a concrete suggestion "
    "for improvement."
)


@dataclass(frozen=True)
class AgentRoleSpec:
    role: ReviewerRole
    provider: Provider
    display_name: str
    system_message: str
    # Which of the 5 score dimensions this role should weight most heavily
    # when producing its structured review (Phase 4). Keeps the three
    # agents' scores from being identical/generic — see
    # app/workflows/review.py's structured-review prompt.
    scoring_emphasis: str


MARKETING_STRATEGIST = AgentRoleSpec(
    role=ReviewerRole.MARKETING_STRATEGIST,
    provider=Provider.GOOGLE_GEMINI,
    display_name="Marketing Strategist",
    system_message=MARKETING_STRATEGIST_PROMPT,
    scoring_emphasis=(
        "When scoring, weight strategy, positioning, target-audience fit, "
        "channel choice, and feasibility most heavily — that's your area."
    ),
)

BRAND_COPY_SPECIALIST = AgentRoleSpec(
    role=ReviewerRole.BRAND_COPY_SPECIALIST,
    provider=Provider.OPENAI,
    display_name="Brand & Copy Specialist",
    system_message=BRAND_COPY_SPECIALIST_PROMPT,
    scoring_emphasis=(
        "When scoring, weight brand fit, messaging, copy quality, and the "
        "call-to-action most heavily — that's your area."
    ),
)

CREATIVE_DIRECTOR = AgentRoleSpec(
    role=ReviewerRole.CREATIVE_DIRECTOR,
    provider=Provider.ANTHROPIC,
    display_name="Creative Director",
    system_message=CREATIVE_DIRECTOR_PROMPT,
    scoring_emphasis=(
        "When scoring, weight creativity, critical weaknesses, overall "
        "coherence, feasibility, and overall quality most heavily — be the "
        "board's toughest critic."
    ),
)

ALL_ROLES: tuple[AgentRoleSpec, ...] = (
    MARKETING_STRATEGIST,
    BRAND_COPY_SPECIALIST,
    CREATIVE_DIRECTOR,
)
