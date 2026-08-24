"""Unit tests for app.workflows.review (Phase 4: structured scoring,
deterministic decision, one-revision cycle).

Everything that would make a real LLM call (build_agent/generate_reply,
run_review_board, collect_structured_reviews) is mocked. These tests never
call OpenAI, Gemini, or Anthropic, and consume no API credits.
"""
from __future__ import annotations

from typing import List
from unittest.mock import MagicMock, patch

import pytest

from app.agents.roles import ALL_ROLES, BRAND_COPY_SPECIALIST, CREATIVE_DIRECTOR, MARKETING_STRATEGIST
from app.config.settings import Settings
from app.models.board import BoardConversationResult
from app.models.campaign import CampaignBrief
from app.models.review import AgentReview, FinalDecision, ReviewScore
from app.workflows.review import (
    MAX_REVISION_COUNT,
    StructuredReviewError,
    _apply_revision_context,
    _build_structured_review_prompt,
    collect_structured_reviews,
    parse_structured_review,
    run_campaign_review,
)


def make_settings(**overrides) -> Settings:
    data = dict(
        openai_api_key="sk-test-openai",
        google_api_key="test-google-key",
        anthropic_api_key="test-anthropic-key",
    )
    data.update(overrides)
    return Settings(_env_file=None, **data)


def make_brief(**overrides) -> CampaignBrief:
    data = dict(
        product_name="Acme Running Shoes",
        product_description="Lightweight trail running shoes for daily training.",
        target_audience="Amateur trail runners aged 25-45",
        campaign_goal="Drive pre-launch email sign-ups",
        tone="energetic and motivating",
        channels=["instagram", "email"],
    )
    data.update(overrides)
    return CampaignBrief(**data)


def make_board_result(final_text: str = "FINAL RECOMMENDATION: proceed with minor tweaks") -> BoardConversationResult:
    return BoardConversationResult(
        conversation_history=[],
        participating_agents=[spec.role.value for spec in ALL_ROLES],
        message_count=0,
        final_text=final_text,
        max_round=5,
    )


def make_reviews(**score_overrides) -> List[AgentReview]:
    scores = dict(strategy=9, brand_fit=9, copy_quality=9, creativity=9, feasibility=9)
    scores.update(score_overrides)
    return [
        AgentReview(
            role=spec.role,
            provider=spec.provider.value,
            scores=ReviewScore(**scores),
            summary="Looks solid overall.",
        )
        for spec in ALL_ROLES
    ]


VALID_JSON_REPLY = (
    '{"strategy": 8, "brand_fit": 7, "copy_quality": 9, "creativity": 6, '
    '"feasibility": 8, "summary": "Solid brief with room to sharpen the CTA.", '
    '"strengths": ["Clear audience"], "concerns": ["CTA is generic"]}'
)


class TestParseStructuredReview:
    def test_parses_valid_json_into_agent_review(self):
        review = parse_structured_review(VALID_JSON_REPLY, MARKETING_STRATEGIST)
        assert review.role == MARKETING_STRATEGIST.role
        assert review.provider == MARKETING_STRATEGIST.provider.value
        assert review.scores.strategy == 8
        assert review.scores.creativity == 6
        assert review.summary == "Solid brief with room to sharpen the CTA."
        assert review.strengths == ["Clear audience"]
        assert review.concerns == ["CTA is generic"]

    def test_role_and_provider_come_from_role_spec_not_the_reply(self):
        # The prompt never asks the LLM for role/provider — this locks that in.
        review = parse_structured_review(VALID_JSON_REPLY, CREATIVE_DIRECTOR)
        assert review.role == CREATIVE_DIRECTOR.role
        assert review.provider == CREATIVE_DIRECTOR.provider.value

    def test_extracts_json_from_surrounding_prose_and_fences(self):
        wrapped = f"Sure, here's my review:\n```json\n{VALID_JSON_REPLY}\n```\nLet me know if you need more."
        review = parse_structured_review(wrapped, MARKETING_STRATEGIST)
        assert review.scores.strategy == 8

    def test_missing_strengths_and_concerns_default_to_empty_lists(self):
        minimal = (
            '{"strategy": 7, "brand_fit": 7, "copy_quality": 7, "creativity": 7, '
            '"feasibility": 7, "summary": "Fine."}'
        )
        review = parse_structured_review(minimal, BRAND_COPY_SPECIALIST)
        assert review.strengths == []
        assert review.concerns == []

    def test_empty_reply_raises(self):
        with pytest.raises(StructuredReviewError):
            parse_structured_review("", MARKETING_STRATEGIST)

    def test_whitespace_only_reply_raises(self):
        with pytest.raises(StructuredReviewError):
            parse_structured_review("   \n  ", MARKETING_STRATEGIST)

    def test_invalid_json_raises(self):
        with pytest.raises(StructuredReviewError, match="not valid JSON"):
            parse_structured_review("this is not json at all", MARKETING_STRATEGIST)

    def test_json_array_instead_of_object_raises(self):
        with pytest.raises(StructuredReviewError, match="not an object"):
            parse_structured_review("[1, 2, 3]", MARKETING_STRATEGIST)

    def test_missing_required_key_raises(self):
        missing_feasibility = (
            '{"strategy": 8, "brand_fit": 7, "copy_quality": 9, "creativity": 6, '
            '"summary": "Missing a dimension."}'
        )
        with pytest.raises(StructuredReviewError, match="feasibility"):
            parse_structured_review(missing_feasibility, MARKETING_STRATEGIST)

    def test_out_of_range_score_raises(self):
        out_of_range = (
            '{"strategy": 11, "brand_fit": 7, "copy_quality": 9, "creativity": 6, '
            '"feasibility": 8, "summary": "Score too high."}'
        )
        with pytest.raises(StructuredReviewError, match="schema validation"):
            parse_structured_review(out_of_range, MARKETING_STRATEGIST)

    def test_never_invents_a_missing_score(self):
        # A validation failure must not silently produce a "default" review.
        missing_feasibility = (
            '{"strategy": 8, "brand_fit": 7, "copy_quality": 9, "creativity": 6, '
            '"summary": "Missing a dimension."}'
        )
        try:
            parse_structured_review(missing_feasibility, MARKETING_STRATEGIST)
            assert False, "expected StructuredReviewError"
        except StructuredReviewError:
            pass  # no AgentReview was constructed — nothing to inspect


class TestBuildStructuredReviewPrompt:
    def test_includes_scoring_emphasis(self):
        prompt = _build_structured_review_prompt(make_brief(), MARKETING_STRATEGIST, None)
        assert MARKETING_STRATEGIST.scoring_emphasis in prompt

    def test_includes_brief_fields(self):
        brief = make_brief()
        prompt = _build_structured_review_prompt(brief, BRAND_COPY_SPECIALIST, None)
        assert brief.product_name in prompt
        assert brief.target_audience in prompt

    def test_includes_discussion_summary_when_present(self):
        prompt = _build_structured_review_prompt(make_brief(), CREATIVE_DIRECTOR, "Board leaned positive.")
        assert "Board leaned positive." in prompt

    def test_omits_discussion_summary_when_absent(self):
        prompt = _build_structured_review_prompt(make_brief(), CREATIVE_DIRECTOR, None)
        assert "Board discussion recap" not in prompt

    def test_the_three_roles_get_distinct_prompts(self):
        brief = make_brief()
        prompts = {
            spec.role.value: _build_structured_review_prompt(brief, spec, None) for spec in ALL_ROLES
        }
        assert len(set(prompts.values())) == 3


class TestCollectStructuredReviews:
    def test_queries_each_agent_once_in_role_order(self):
        fake_agent = MagicMock()
        fake_agent.generate_reply.return_value = VALID_JSON_REPLY

        with patch("app.workflows.review.build_agent", return_value=fake_agent) as mock_build:
            reviews = collect_structured_reviews(make_brief(), settings=make_settings())

        assert [r.role for r in reviews] == [spec.role for spec in ALL_ROLES]
        assert mock_build.call_count == 3
        assert fake_agent.generate_reply.call_count == 3

    def test_dict_reply_shape_is_handled(self):
        fake_agent = MagicMock()
        fake_agent.generate_reply.return_value = {"content": VALID_JSON_REPLY, "role": "assistant"}

        with patch("app.workflows.review.build_agent", return_value=fake_agent):
            reviews = collect_structured_reviews(make_brief(), settings=make_settings())

        assert len(reviews) == 3

    def test_malformed_reply_stops_immediately_without_retry(self):
        fake_agent = MagicMock()
        fake_agent.generate_reply.return_value = "not json"

        with patch("app.workflows.review.build_agent", return_value=fake_agent):
            with pytest.raises(StructuredReviewError):
                collect_structured_reviews(make_brief(), settings=make_settings())

        # One malformed reply from the first agent — no retry attempt.
        assert fake_agent.generate_reply.call_count == 1


class TestApplyRevisionContext:
    def test_appends_revision_note_to_existing_constraints(self):
        brief = make_brief(constraints="Keep it under $5k")
        revised = _apply_revision_context(brief, "Fix the CTA.")
        assert "Keep it under $5k" in revised.constraints
        assert "Board-requested revision" in revised.constraints
        assert "Fix the CTA." in revised.constraints

    def test_sets_constraints_when_none_previously(self):
        brief = make_brief()
        revised = _apply_revision_context(brief, "Fix the CTA.")
        assert "Fix the CTA." in revised.constraints

    def test_no_revision_instructions_returns_the_same_brief(self):
        brief = make_brief()
        assert _apply_revision_context(brief, None) is brief


class TestRunCampaignReview:
    def test_approved_on_first_cycle_skips_revision(self):
        settings = make_settings()
        with patch(
            "app.workflows.review.run_review_board", return_value=make_board_result()
        ) as mock_board, patch(
            "app.workflows.review.collect_structured_reviews", return_value=make_reviews()
        ) as mock_reviews:
            result = run_campaign_review(make_brief(), settings=settings)

        assert result.final_decision == FinalDecision.APPROVED
        assert result.revision_count == 0
        assert result.revision_instructions is None
        mock_board.assert_called_once()
        mock_reviews.assert_called_once()

    def test_needs_revision_triggers_exactly_one_more_cycle(self):
        settings = make_settings()
        weak_reviews = make_reviews(strategy=5)
        approved_reviews = make_reviews()

        with patch(
            "app.workflows.review.run_review_board", return_value=make_board_result()
        ) as mock_board, patch(
            "app.workflows.review.collect_structured_reviews",
            side_effect=[weak_reviews, approved_reviews],
        ) as mock_reviews:
            result = run_campaign_review(make_brief(), settings=settings)

        assert result.final_decision == FinalDecision.APPROVED
        assert result.revision_count == MAX_REVISION_COUNT
        assert mock_board.call_count == 2
        assert mock_reviews.call_count == 2

        second_cycle_brief = mock_board.call_args_list[1].args[0]
        assert "Board-requested revision" in (second_cycle_brief.constraints or "")

    def test_never_exceeds_one_revision_even_if_still_needs_revision(self):
        settings = make_settings()
        weak_reviews = make_reviews(strategy=5)

        with patch(
            "app.workflows.review.run_review_board", return_value=make_board_result()
        ) as mock_board, patch(
            "app.workflows.review.collect_structured_reviews", return_value=weak_reviews
        ) as mock_reviews:
            result = run_campaign_review(make_brief(), settings=settings)

        assert result.final_decision == FinalDecision.NEEDS_REVISION
        assert result.revision_count == MAX_REVISION_COUNT
        assert mock_board.call_count == 2  # not 3 — never loops past one revision
        assert mock_reviews.call_count == 2

    def test_final_recommendation_comes_from_board_discussion(self):
        settings = make_settings()
        board_result = make_board_result(final_text="FINAL RECOMMENDATION: ship it as-is")
        with patch("app.workflows.review.run_review_board", return_value=board_result), patch(
            "app.workflows.review.collect_structured_reviews", return_value=make_reviews()
        ):
            result = run_campaign_review(make_brief(), settings=settings)

        assert result.final_recommendation == "FINAL RECOMMENDATION: ship it as-is"

    def test_result_holds_individual_and_aggregate_scores(self):
        settings = make_settings()
        with patch("app.workflows.review.run_review_board", return_value=make_board_result()), patch(
            "app.workflows.review.collect_structured_reviews", return_value=make_reviews()
        ):
            result = run_campaign_review(make_brief(), settings=settings)

        assert len(result.agent_reviews) == 3
        assert result.aggregate_scores is not None
        assert result.overall_score == result.aggregate_scores.overall

    def test_structured_review_error_propagates_uncaught(self):
        # A malformed structured review is a controlled workflow error, not
        # something run_campaign_review silently papers over.
        settings = make_settings()
        with patch("app.workflows.review.run_review_board", return_value=make_board_result()), patch(
            "app.workflows.review.collect_structured_reviews",
            side_effect=StructuredReviewError("bad reply"),
        ):
            with pytest.raises(StructuredReviewError):
                run_campaign_review(make_brief(), settings=settings)
