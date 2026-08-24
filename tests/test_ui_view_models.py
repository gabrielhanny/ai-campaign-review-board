"""Unit tests for app.ui.view_models — pure Markdown formatting.

No Gradio, no LLM calls. Assertions check for key substrings rather than
exact output, to avoid being brittle against formatting tweaks.
"""
from __future__ import annotations

import re

from app.agents.roles import ALL_ROLES
from app.models.campaign import CampaignBrief
from app.models.review import (
    AgentReview,
    CampaignReviewResult,
    FinalDecision,
    ReviewScore,
    aggregate_review_scores,
    build_revision_instructions,
)
from app.ui.state import (
    approve,
    mark_revision_requested,
    mark_send_failed,
    mark_send_success,
    new_session_state,
    with_review_result,
)
from app.ui.view_models import (
    MAX_PRIORITY_FIXES,
    MAX_VISIBLE_CONCERNS,
    MAX_VISIBLE_STRENGTHS,
    render_board_status,
    render_hil_panel,
    render_result_panel,
    render_send_panel,
)


def make_brief() -> CampaignBrief:
    return CampaignBrief(
        product_name="Acme Running Shoes",
        product_description="Lightweight trail running shoes.",
        target_audience="Amateur trail runners",
        campaign_goal="Drive sign-ups",
        tone="energetic",
        channels=["instagram"],
    )


def make_reviews(**score_overrides):
    scores = dict(strategy=9, brand_fit=9, copy_quality=9, creativity=9, feasibility=9)
    scores.update(score_overrides)
    return [
        AgentReview(
            role=spec.role,
            provider=spec.provider.value,
            scores=ReviewScore(**scores),
            summary=f"{spec.display_name} says it's solid.",
            strengths=["Clear positioning"],
            concerns=["Budget is tight"],
        )
        for spec in ALL_ROLES
    ]


def make_result(decision=FinalDecision.APPROVED, revision_count=0, revision_instructions=None, **score_overrides):
    reviews = make_reviews(**score_overrides)
    aggregate = aggregate_review_scores(reviews)
    return CampaignReviewResult(
        agent_reviews=reviews,
        aggregate_scores=aggregate,
        overall_score=aggregate.overall,
        final_decision=decision,
        final_recommendation="Ship it with minor tweaks.",
        revision_instructions=revision_instructions,
        revision_count=revision_count,
    )


def make_varied_reviews(**score_overrides):
    """Each agent gets distinct strengths/concerns (2 each, 6 total unique
    per list) — unlike make_reviews(), where all three agents share the
    same single strength/concern text. Needed to exercise the "cap at N,
    dedup across agents" rendering logic."""
    scores = dict(strategy=9, brand_fit=9, copy_quality=9, creativity=9, feasibility=9)
    scores.update(score_overrides)
    strength_pairs = [
        ["Strong channel fit", "Clear KPI framing"],
        ["Punchy CTA", "Consistent brand voice"],
        ["Distinct creative hook", "Realistic production scope"],
    ]
    concern_pairs = [
        ["Audience definition is vague", "No fallback channel"],
        ["Tone drifts mid-copy", "CTA buried in paragraph three"],
        ["Creative feels generic", "Feasibility unclear for the timeline"],
    ]
    return [
        AgentReview(
            role=spec.role,
            provider=spec.provider.value,
            scores=ReviewScore(**scores),
            summary=f"{spec.display_name} full assessment.",
            strengths=strength_pairs[i],
            concerns=concern_pairs[i],
        )
        for i, spec in enumerate(ALL_ROLES)
    ]


def make_varied_result(decision=FinalDecision.APPROVED, revision_count=0, **score_overrides):
    reviews = make_varied_reviews(**score_overrides)
    aggregate = aggregate_review_scores(reviews)
    revision_instructions = (
        build_revision_instructions(reviews, aggregate)
        if decision == FinalDecision.NEEDS_REVISION
        else None
    )
    return CampaignReviewResult(
        agent_reviews=reviews,
        aggregate_scores=aggregate,
        overall_score=aggregate.overall,
        final_decision=decision,
        final_recommendation="Ship it with minor tweaks.",
        revision_instructions=revision_instructions,
        revision_count=revision_count,
    )


class TestRenderBoardStatus:
    def test_before_review_shows_all_agents_awaiting(self):
        md = render_board_status(new_session_state())
        for spec in ALL_ROLES:
            assert spec.display_name in md
        assert "awaiting review" in md

    def test_after_review_shows_scores(self):
        state = with_review_result(new_session_state(), make_brief(), make_result())
        md = render_board_status(state)
        assert "avg score" in md
        for spec in ALL_ROLES:
            assert spec.display_name in md


class TestRenderResultPanel:
    def test_no_result_shows_placeholder(self):
        md = render_result_panel(new_session_state())
        assert "No review yet" in md

    def test_approved_shows_approved_badge_only(self):
        state = with_review_result(new_session_state(), make_brief(), make_result(decision=FinalDecision.APPROVED))
        md = render_result_panel(state)
        assert "APPROVED" in md
        assert "NEEDS REVISION" not in md

    def test_needs_revision_shows_badge_and_instructions(self):
        state = with_review_result(
            new_session_state(),
            make_brief(),
            make_result(decision=FinalDecision.NEEDS_REVISION, revision_instructions="Fix the CTA."),
        )
        md = render_result_panel(state)
        assert "NEEDS REVISION" in md
        assert "Fix the CTA." in md

    def test_includes_dimension_scores(self):
        state = with_review_result(new_session_state(), make_brief(), make_result())
        md = render_result_panel(state)
        assert "Dimension Scores" in md
        assert "Strategy" in md

    def test_includes_individual_reviews_with_strengths_and_concerns(self):
        state = with_review_result(new_session_state(), make_brief(), make_result())
        md = render_result_panel(state)
        assert "Agent Reviews" in md
        assert "Clear positioning" in md
        assert "Budget is tight" in md

    def test_includes_final_recommendation(self):
        state = with_review_result(new_session_state(), make_brief(), make_result())
        md = render_result_panel(state)
        assert "Ship it with minor tweaks." in md

    def test_includes_revision_count(self):
        state = with_review_result(new_session_state(), make_brief(), make_result(revision_count=1))
        md = render_result_panel(state)
        assert "1 / 1" in md

    def test_never_leaks_anything_secret_shaped(self):
        # The domain models don't carry API keys at all, but this pins the
        # contract explicitly rather than relying on that being true forever.
        state = with_review_result(new_session_state(), make_brief(), make_result())
        md = render_result_panel(state)
        assert "api_key" not in md.lower()
        assert "sk-" not in md


def _section(md: str, heading: str) -> str:
    """Slice out one '### heading' ... section from render_result_panel's
    output, up to the next '---' divider — so bullet-count assertions look
    only at the relevant section, not the whole page."""
    start = md.index(heading)
    end = md.find("\n---\n", start)
    return md[start:] if end == -1 else md[start:end]


class TestKeyFindingsConciseness:
    """Section 2/3 of the UI polish spec: top strengths/concerns are capped
    at MAX_VISIBLE_* even when far more are available across agents, and
    the full lists remain on the domain model untouched."""

    def test_caps_visible_strengths_and_concerns(self):
        result = make_varied_result()
        state = with_review_result(new_session_state(), make_brief(), result)
        md = render_result_panel(state)
        findings = _section(md, "### Key Findings")

        assert findings.count("\n- ") <= MAX_VISIBLE_STRENGTHS + MAX_VISIBLE_CONCERNS
        strengths_block = findings.split("**Main Concerns**")[0]
        assert strengths_block.count("\n- ") <= MAX_VISIBLE_STRENGTHS

    def test_full_strengths_and_concerns_remain_on_the_result_object(self):
        result = make_varied_result()
        # 2 strengths/concerns per agent x 3 agents = 6 each, unaffected by
        # what the view model chooses to render by default.
        for review in result.agent_reviews:
            assert len(review.strengths) == 2
            assert len(review.concerns) == 2


class TestAgentAccordions:
    """Section 3: each agent's full review is available, but folded behind
    a collapsible <details> block rather than always expanded."""

    def test_each_agent_gets_a_details_block_with_role_and_provider(self):
        result = make_varied_result()
        state = with_review_result(new_session_state(), make_brief(), result)
        md = render_result_panel(state)
        agent_section = _section(md, "### Agent Reviews")

        assert agent_section.count("<details>") == len(ALL_ROLES)
        for spec in ALL_ROLES:
            assert spec.display_name in agent_section
        assert "Gemini" in agent_section
        assert "OpenAI" in agent_section
        assert "Claude" in agent_section

    def test_accordion_body_shows_summary_scores_and_full_strengths_concerns(self):
        result = make_varied_result()
        state = with_review_result(new_session_state(), make_brief(), result)
        md = render_result_panel(state)
        agent_section = _section(md, "### Agent Reviews")

        # Every agent's short summary and per-dimension score line are
        # shown inside its own accordion...
        for review in result.agent_reviews:
            assert review.summary in agent_section
        assert "avg" in agent_section.lower()

        # ...and — unlike the capped board-level "Key Findings" — the
        # accordion is the detailed view, so it shows this agent's
        # COMPLETE strengths/concerns lists, nothing trimmed.
        for review in result.agent_reviews:
            for strength in review.strengths:
                assert strength in agent_section
            for concern in review.concerns:
                assert concern in agent_section


class TestRevisionConciseness:
    """Section 4: the default revision view is a short, structured priority
    list — not the full prose — with the complete text still reachable."""

    def test_priority_fixes_capped_and_derived_from_weak_dimensions(self):
        result = make_varied_result(
            decision=FinalDecision.NEEDS_REVISION, creativity=5, feasibility=6
        )
        state = with_review_result(new_session_state(), make_brief(), result)
        md = render_result_panel(state)
        recommendation = _section(md, "### Recommendation")

        assert "Priority fixes" in recommendation
        numbered_items = re.findall(r"\n\d+\. ", recommendation)
        assert 1 <= len(numbered_items) <= MAX_PRIORITY_FIXES
        assert "Creativity" in recommendation

    def test_full_revision_instructions_stay_available_in_a_details_block(self):
        result = make_varied_result(
            decision=FinalDecision.NEEDS_REVISION, creativity=5, feasibility=6
        )
        state = with_review_result(new_session_state(), make_brief(), result)
        md = render_result_panel(state)

        assert result.revision_instructions is not None
        assert "View Full Revision Guidance" in md
        # The complete, unshortened instructions text the domain model
        # produced is still present verbatim somewhere in the output.
        assert result.revision_instructions in md


class TestRecommendationConciseness:
    """Section 5: no re-rendering of the original CampaignBrief inside the
    Recommendation section, and long recommendations are shortened with the
    full text still reachable."""

    def test_does_not_repeat_the_campaign_brief_fields(self):
        brief = make_brief()
        state = with_review_result(new_session_state(), brief, make_result())
        md = render_result_panel(state)

        assert brief.product_name not in md
        assert brief.target_audience not in md
        assert brief.campaign_goal not in md

    def test_long_recommendation_is_shortened_with_full_text_behind_details(self):
        long_text = " ".join(f"Sentence number {i} of the board discussion." for i in range(1, 12))
        result = make_result()
        result = result.model_copy(update={"final_recommendation": long_text})
        state = with_review_result(new_session_state(), make_brief(), result)
        md = render_result_panel(state)
        recommendation = _section(md, "### Recommendation")

        assert "Sentence number 1" in recommendation
        assert "Sentence number 11" not in recommendation.split("<details>")[0]
        assert "View Full Recommendation" in recommendation
        assert long_text in recommendation

    def test_short_recommendation_has_no_redundant_details_block(self):
        state = with_review_result(new_session_state(), make_brief(), make_result())
        md = render_result_panel(state)
        recommendation = _section(md, "### Recommendation")
        assert "View Full Recommendation" not in recommendation


class TestRenderHilPanel:
    def test_no_result_is_empty(self):
        assert render_hil_panel(new_session_state()) == ""

    def test_pending_with_revision_available_mentions_both_actions(self):
        state = with_review_result(
            new_session_state(), make_brief(), make_result(decision=FinalDecision.NEEDS_REVISION)
        )
        md = render_hil_panel(state)
        assert "Approve" in md
        assert "Request Revision" in md

    def test_approved_shows_confirmation(self):
        state = approve(with_review_result(new_session_state(), make_brief(), make_result()))
        md = render_hil_panel(state)
        assert "approved" in md.lower()

    def test_revision_requested_shows_feedback_and_exhausted_note(self):
        state = with_review_result(
            new_session_state(), make_brief(), make_result(decision=FinalDecision.NEEDS_REVISION)
        )
        state = mark_revision_requested(state, "please clarify audience")
        md = render_hil_panel(state)
        assert "please clarify audience" in md
        assert "used" in md.lower()


class TestRenderSendPanel:
    def test_no_result_is_empty(self):
        assert render_send_panel(new_session_state()) == ""

    def test_not_yet_approved_is_empty(self):
        state = with_review_result(new_session_state(), make_brief(), make_result())
        assert render_send_panel(state) == ""

    def test_approved_and_not_sent_shows_ready(self):
        state = approve(with_review_result(new_session_state(), make_brief(), make_result()))
        md = render_send_panel(state)
        assert "Ready to send" in md

    def test_sent_shows_success(self):
        state = approve(with_review_result(new_session_state(), make_brief(), make_result()))
        state = mark_send_success(state)
        md = render_send_panel(state)
        assert "Sent successfully" in md

    def test_failed_shows_reason(self):
        state = approve(with_review_result(new_session_state(), make_brief(), make_result()))
        state = mark_send_failed(state, "N8N_WEBHOOK_URL is not configured.")
        md = render_send_panel(state)
        assert "Failed to send" in md
        assert "N8N_WEBHOOK_URL is not configured." in md
