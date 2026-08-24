"""Structured scoring, deterministic decision, and the one-revision cycle
on top of the Phase 3 GroupChat discussion (Phase 4).

Pipeline:

    GroupChat conversation (app.workflows.board — unchanged from Phase 3)
            |
    structured reviews (one direct LLM call per agent, parsed + validated)
            |
    pure Python aggregation (app.models.review.aggregate_review_scores)
            |
    decision policy (app.models.review.decide_final_decision — no LLM)
            |
    optional single revision cycle (this module)

The LLM never decides approved/needs_revision — only the deterministic
Python policy in app.models.review does. This module's job is getting
trustworthy structured data (AgentReview) out of an LLM reply and handing
it to that policy; it does not weaken the schema to make parsing easier.
"""
from __future__ import annotations

import json
import re
from typing import List, Optional

from pydantic import ValidationError

from app.agents.factory import build_agent
from app.agents.roles import ALL_ROLES, AgentRoleSpec
from app.config.settings import Settings, get_settings
from app.models.campaign import CampaignBrief
from app.models.review import (
    SCORE_DIMENSIONS,
    AgentReview,
    CampaignReviewResult,
    FinalDecision,
    ReviewScore,
    aggregate_review_scores,
    build_revision_instructions,
    decide_final_decision,
)
from app.workflows.board import DEFAULT_MAX_ROUND, run_review_board

# At most one revision cycle, ever — run_campaign_review does not loop
# again even if the revised campaign still needs work.
MAX_REVISION_COUNT = 1

_JSON_OBJECT_PATTERN = re.compile(r"\{.*\}", re.DOTALL)


class StructuredReviewError(Exception):
    """Raised when an agent's structured review reply can't be parsed or
    validated into an AgentReview.

    A controlled workflow error: callers see an explicit failure, never a
    silently invented score. Nothing in this module retries automatically
    on this error — see README "Phase 4" for why that's a deliberate
    choice, not an oversight.
    """


def _build_structured_review_prompt(
    brief: CampaignBrief, role_spec: AgentRoleSpec, discussion_summary: Optional[str]
) -> str:
    """Build a role-specific structured-scoring request.

    Reuses the role's own scoring_emphasis (app.agents.roles) so the three
    agents are not asked for identical generic reviews — each is told which
    dimensions to weight most heavily before being asked to score all five.
    """
    lines = [
        f"You are the {role_spec.display_name} on the campaign review board.",
        role_spec.scoring_emphasis,
        "",
        "Campaign brief:",
        f"Product: {brief.product_name}",
        f"Description: {brief.product_description}",
        f"Target audience: {brief.target_audience}",
        f"Campaign goal: {brief.campaign_goal}",
        f"Tone: {brief.tone}",
        f"Channels: {', '.join(brief.channels)}",
    ]
    if brief.budget_context:
        lines.append(f"Budget context: {brief.budget_context}")
    if brief.constraints:
        lines.append(f"Constraints: {brief.constraints}")
    if discussion_summary:
        lines += ["", "Board discussion recap:", discussion_summary]

    lines += [
        "",
        "Score this campaign on an integer 1-10 scale for each dimension "
        "below. Weight your own area of expertise most heavily, but score "
        "all five honestly. Respond with ONLY a single JSON object — no "
        "prose, no markdown code fences — with exactly these keys:",
        '{"strategy": <1-10>, "brand_fit": <1-10>, "copy_quality": <1-10>, '
        '"creativity": <1-10>, "feasibility": <1-10>, '
        '"summary": "<one or two sentence overall assessment>", '
        '"strengths": ["<short strength>", "..."], '
        '"concerns": ["<short concern>", "..."]}',
    ]
    return "\n".join(lines)


def parse_structured_review(raw_text: str, role_spec: AgentRoleSpec) -> AgentReview:
    """Parse and validate one agent's structured JSON review reply.

    Raises StructuredReviewError on anything malformed: empty reply,
    invalid JSON, a JSON value that isn't an object, missing required keys,
    or scores that fail ReviewScore's 1-10 bounds. Never invents a missing
    score to paper over a bad reply.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise StructuredReviewError(f"{role_spec.display_name} returned an empty reply")

    match = _JSON_OBJECT_PATTERN.search(raw_text)
    candidate = match.group(0) if match else raw_text

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise StructuredReviewError(
            f"{role_spec.display_name}'s reply was not valid JSON: {exc}"
        ) from exc

    if not isinstance(parsed, dict):
        raise StructuredReviewError(
            f"{role_spec.display_name}'s reply parsed to a JSON "
            f"{type(parsed).__name__}, not an object"
        )

    missing = [key for key in (*SCORE_DIMENSIONS, "summary") if key not in parsed]
    if missing:
        raise StructuredReviewError(
            f"{role_spec.display_name}'s reply is missing required keys: {', '.join(missing)}"
        )

    try:
        scores = ReviewScore(**{dim: parsed[dim] for dim in SCORE_DIMENSIONS})
        return AgentReview(
            role=role_spec.role,
            provider=role_spec.provider.value,
            scores=scores,
            summary=str(parsed["summary"]),
            strengths=[str(item) for item in parsed.get("strengths", [])],
            concerns=[str(item) for item in parsed.get("concerns", [])],
        )
    except ValidationError as exc:
        raise StructuredReviewError(
            f"{role_spec.display_name}'s review failed schema validation: {exc}"
        ) from exc


def collect_structured_reviews(
    brief: CampaignBrief,
    discussion_summary: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> List[AgentReview]:
    """Ask each of the three agents, individually, for a structured review.

    One direct LLM call per agent (via generate_reply, not routed through
    GroupChat) — three calls total, zero retries. Raises
    StructuredReviewError immediately if any reply fails to parse/validate.
    """
    settings = settings or get_settings()
    reviews: List[AgentReview] = []
    for role_spec in ALL_ROLES:
        agent = build_agent(role_spec, settings)
        prompt = _build_structured_review_prompt(brief, role_spec, discussion_summary)
        reply = agent.generate_reply(messages=[{"role": "user", "content": prompt}])
        reply_text = reply if isinstance(reply, str) else (reply or {}).get("content", "")
        reviews.append(parse_structured_review(reply_text, role_spec))
    return reviews


def _apply_revision_context(brief: CampaignBrief, revision_instructions: Optional[str]) -> CampaignBrief:
    """Fold the board's revision instructions into the brief for the one
    allowed revision cycle.

    Reuses CampaignBrief's existing `constraints` field rather than adding
    a new one to the schema.
    """
    if not revision_instructions:
        return brief
    revision_note = f"Board-requested revision:\n{revision_instructions}"
    merged_constraints = (
        f"{brief.constraints}\n\n{revision_note}" if brief.constraints else revision_note
    )
    return brief.model_copy(update={"constraints": merged_constraints})


def _run_single_review_cycle(
    campaign_brief: CampaignBrief,
    max_round: int,
    settings: Settings,
    revision_count: int,
) -> CampaignReviewResult:
    """One GroupChat discussion + structured scoring + deterministic
    decision pass. No revision handling here — that's run_campaign_review's
    job, one layer up.
    """
    board_result = run_review_board(campaign_brief, max_round=max_round, settings=settings)
    agent_reviews = collect_structured_reviews(campaign_brief, board_result.final_text, settings)

    aggregate = aggregate_review_scores(agent_reviews)
    decision = decide_final_decision(aggregate)
    revision_instructions = (
        build_revision_instructions(agent_reviews, aggregate)
        if decision == FinalDecision.NEEDS_REVISION
        else None
    )

    return CampaignReviewResult(
        agent_reviews=agent_reviews,
        aggregate_scores=aggregate,
        overall_score=aggregate.overall,
        final_decision=decision,
        final_recommendation=board_result.final_text,
        revision_instructions=revision_instructions,
        revision_count=revision_count,
    )


def run_campaign_review(
    campaign_brief: CampaignBrief,
    max_round: int = DEFAULT_MAX_ROUND,
    settings: Optional[Settings] = None,
) -> CampaignReviewResult:
    """Run one full campaign review: discussion, structured scoring,
    deterministic decision, and — if and only if needed — exactly one
    controlled revision cycle.

    revision_count is 0 for the initial review and 1 after one revision
    cycle; it never exceeds 1. If the revised campaign still comes back
    NEEDS_REVISION, that result is still returned as-is — this function
    does not loop a third time.
    """
    settings = settings or get_settings()

    result = _run_single_review_cycle(campaign_brief, max_round, settings, revision_count=0)

    if result.final_decision == FinalDecision.NEEDS_REVISION:
        revised_brief = _apply_revision_context(campaign_brief, result.revision_instructions)
        result = _run_single_review_cycle(
            revised_brief, max_round, settings, revision_count=MAX_REVISION_COUNT
        )

    return result
