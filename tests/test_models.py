"""Unit tests for CampaignBrief / review schemas and pure aggregation logic.

No network calls, no LLM providers — these only exercise pydantic
validation and the aggregate_review_scores() business logic.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.models.campaign import CampaignBrief
from app.models.review import (
    APPROVAL_MIN_DIMENSION_SCORE,
    APPROVAL_OVERALL_SCORE_THRESHOLD,
    AgentReview,
    AggregateScores,
    CampaignReviewResult,
    FinalDecision,
    ReviewerRole,
    ReviewScore,
    aggregate_review_scores,
    build_revision_instructions,
    decide_final_decision,
)


def make_aggregate(**overrides) -> AggregateScores:
    data = dict(strategy=8.0, brand_fit=8.0, copy_quality=8.0, creativity=8.0, feasibility=8.0)
    data.update(overrides)
    return AggregateScores(**data)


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


def make_score(**overrides) -> ReviewScore:
    data = dict(strategy=7, brand_fit=8, copy_quality=6, creativity=9, feasibility=7)
    data.update(overrides)
    return ReviewScore(**data)


class TestCampaignBrief:
    def test_valid_brief(self):
        brief = make_brief()
        assert brief.product_name == "Acme Running Shoes"
        assert brief.budget_context is None
        assert brief.constraints is None

    def test_missing_required_field_raises(self):
        with pytest.raises(ValidationError):
            CampaignBrief(
                product_description="desc",
                target_audience="aud",
                campaign_goal="goal",
                tone="tone",
                channels=["email"],
            )

    def test_empty_channels_rejected(self):
        with pytest.raises(ValidationError):
            make_brief(channels=[])

    def test_unknown_field_rejected(self):
        with pytest.raises(ValidationError):
            make_brief(unexpected_field="nope")


class TestReviewScore:
    def test_valid_score(self):
        score = make_score()
        assert score.strategy == 7
        assert score.average == pytest.approx(7.4)

    @pytest.mark.parametrize(
        "field", ["strategy", "brand_fit", "copy_quality", "creativity", "feasibility"]
    )
    def test_score_above_upper_bound_rejected(self, field):
        with pytest.raises(ValidationError):
            make_score(**{field: 11})

    @pytest.mark.parametrize(
        "field", ["strategy", "brand_fit", "copy_quality", "creativity", "feasibility"]
    )
    def test_score_below_lower_bound_rejected(self, field):
        with pytest.raises(ValidationError):
            make_score(**{field: 0})


class TestAgentReview:
    def test_valid_agent_review(self):
        review = AgentReview(
            role=ReviewerRole.MARKETING_STRATEGIST,
            provider="google-gemini",
            scores=make_score(),
            summary="Solid positioning but audience targeting is too broad.",
            strengths=["Clear KPI"],
            concerns=["Audience too broad"],
        )
        assert review.role == ReviewerRole.MARKETING_STRATEGIST
        assert review.strengths == ["Clear KPI"]

    def test_invalid_provider_rejected(self):
        with pytest.raises(ValidationError):
            AgentReview(
                role=ReviewerRole.MARKETING_STRATEGIST,
                provider="chatgpt",  # not one of the three known providers
                scores=make_score(),
                summary="x",
            )


class TestAggregateReviewScores:
    def test_aggregate_averages_each_dimension(self):
        reviews = [
            AgentReview(
                role=ReviewerRole.MARKETING_STRATEGIST,
                provider="google-gemini",
                scores=make_score(strategy=8, brand_fit=6, copy_quality=6, creativity=8, feasibility=6),
                summary="a",
            ),
            AgentReview(
                role=ReviewerRole.BRAND_COPY_SPECIALIST,
                provider="openai",
                scores=make_score(strategy=6, brand_fit=8, copy_quality=8, creativity=6, feasibility=8),
                summary="b",
            ),
        ]
        aggregate = aggregate_review_scores(reviews)
        assert isinstance(aggregate, AggregateScores)
        assert aggregate.strategy == 7
        assert aggregate.brand_fit == 7
        assert aggregate.overall == pytest.approx(7.0)

    def test_aggregate_with_no_reviews_raises(self):
        with pytest.raises(ValueError):
            aggregate_review_scores([])


class TestCampaignReviewResult:
    def test_holds_full_review_lifecycle(self):
        review = AgentReview(
            role=ReviewerRole.CREATIVE_DIRECTOR,
            provider="anthropic",
            scores=make_score(),
            summary="Strong creative concept, minor execution risk.",
        )
        result = CampaignReviewResult(
            agent_reviews=[review],
            aggregate_scores=aggregate_review_scores([review]),
            final_decision=FinalDecision.NEEDS_REVISION,
            final_recommendation="Tighten the CTA and clarify the audience segment.",
            revision_instructions="Revise CTA copy and narrow target audience.",
        )
        assert result.final_decision == FinalDecision.NEEDS_REVISION
        assert result.revision_count == 0
        assert len(result.agent_reviews) == 1

    def test_negative_revision_count_rejected(self):
        with pytest.raises(ValidationError):
            CampaignReviewResult(revision_count=-1)

    def test_defaults_are_empty_and_undecided(self):
        result = CampaignReviewResult()
        assert result.agent_reviews == []
        assert result.final_decision is None
        assert result.revision_count == 0


class TestDecideFinalDecision:
    """Deterministic approval policy — no LLM involved. See
    app.models.review.decide_final_decision."""

    def test_thresholds_match_documented_values(self):
        assert APPROVAL_OVERALL_SCORE_THRESHOLD == 8.0
        assert APPROVAL_MIN_DIMENSION_SCORE == 7.0

    def test_approved_when_overall_and_all_dimensions_clear_the_bar(self):
        aggregate = make_aggregate(strategy=8.0, brand_fit=8.0, copy_quality=8.0, creativity=8.0, feasibility=8.0)
        assert decide_final_decision(aggregate) == FinalDecision.APPROVED

    def test_needs_revision_when_overall_below_threshold_even_if_dimensions_fine(self):
        # Every dimension individually clears 7.0, but the mean is 7.0 < 8.0.
        aggregate = make_aggregate(strategy=7.0, brand_fit=7.0, copy_quality=7.0, creativity=7.0, feasibility=7.0)
        assert aggregate.overall < APPROVAL_OVERALL_SCORE_THRESHOLD
        assert decide_final_decision(aggregate) == FinalDecision.NEEDS_REVISION

    def test_single_weak_dimension_vetoes_a_high_overall_score(self):
        # Overall is comfortably >= 8.0, but feasibility alone is below 7.0.
        aggregate = make_aggregate(strategy=9.0, brand_fit=9.0, copy_quality=9.0, creativity=9.0, feasibility=6.9)
        assert aggregate.overall >= APPROVAL_OVERALL_SCORE_THRESHOLD
        assert decide_final_decision(aggregate) == FinalDecision.NEEDS_REVISION

    def test_overall_exactly_at_threshold_with_a_dimension_at_the_floor_is_approved(self):
        # Boundary: overall == 8.0 exactly, with `strategy` sitting exactly
        # at the 7.0 floor. "at or above" both thresholds, so this passes.
        aggregate = make_aggregate(strategy=7.0, brand_fit=7.0, copy_quality=7.0, creativity=10.0, feasibility=9.0)
        assert aggregate.overall == pytest.approx(8.0)
        assert decide_final_decision(aggregate) == FinalDecision.APPROVED

    def test_overall_just_below_threshold_needs_revision(self):
        aggregate = make_aggregate(strategy=8.0, brand_fit=8.0, copy_quality=8.0, creativity=8.0, feasibility=7.95)
        assert aggregate.overall == pytest.approx(7.99)
        assert decide_final_decision(aggregate) == FinalDecision.NEEDS_REVISION

    def test_dimension_exactly_at_minimum_passes(self):
        aggregate = make_aggregate(strategy=7.0, brand_fit=9.0, copy_quality=9.0, creativity=9.0, feasibility=9.0)
        assert decide_final_decision(aggregate) == FinalDecision.APPROVED

    def test_dimension_just_below_minimum_fails(self):
        aggregate = make_aggregate(strategy=6.99, brand_fit=9.0, copy_quality=9.0, creativity=9.0, feasibility=9.0)
        assert decide_final_decision(aggregate) == FinalDecision.NEEDS_REVISION


class TestBuildRevisionInstructions:
    def test_lists_weak_dimensions_below_minimum(self):
        aggregate = make_aggregate(strategy=6.0, brand_fit=9.0, copy_quality=9.0, creativity=9.0, feasibility=9.0)
        review = AgentReview(
            role=ReviewerRole.MARKETING_STRATEGIST,
            provider="google-gemini",
            scores=make_score(strategy=6, brand_fit=9, copy_quality=9, creativity=9, feasibility=9),
            summary="Strategy is unclear.",
        )
        text = build_revision_instructions([review], aggregate)
        assert "strategy" in text
        assert str(APPROVAL_MIN_DIMENSION_SCORE) in text

    def test_includes_overall_score_gap_when_below_threshold(self):
        aggregate = make_aggregate(strategy=7.5, brand_fit=7.5, copy_quality=7.5, creativity=7.5, feasibility=7.5)
        text = build_revision_instructions([], aggregate)
        assert "Overall score" in text
        assert str(APPROVAL_OVERALL_SCORE_THRESHOLD) in text

    def test_includes_reviewer_concerns(self):
        aggregate = make_aggregate(strategy=6.0)
        review = AgentReview(
            role=ReviewerRole.CREATIVE_DIRECTOR,
            provider="anthropic",
            scores=make_score(strategy=6),
            summary="Needs work.",
            concerns=["CTA is weak", "Tone mismatch with audience"],
        )
        text = build_revision_instructions([review], aggregate)
        assert "CTA is weak" in text
        assert "Tone mismatch with audience" in text

    def test_no_weak_dimensions_or_concerns_still_returns_text(self):
        # Shouldn't be called when APPROVED in practice, but must not crash
        # or return an empty string if it is.
        aggregate = make_aggregate()
        text = build_revision_instructions([], aggregate)
        assert isinstance(text, str)
        assert len(text) > 0
