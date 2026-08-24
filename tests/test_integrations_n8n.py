"""Unit tests for app.integrations.n8n — payload contract + HTTP delivery.

All HTTP is mocked via unittest.mock.patch on httpx.post. These tests never
call a real n8n instance, never send a real email, and never call OpenAI,
Gemini, or Anthropic.
"""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import httpx
import pytest

from app.agents.roles import ALL_ROLES
from app.config.settings import Settings
from app.integrations.n8n import (
    APP_NAME,
    DEFAULT_TIMEOUT_SECONDS,
    SCHEMA_VERSION,
    N8nDeliveryError,
    build_delivery_payload,
    send_approved_review,
)
from app.models.campaign import CampaignBrief
from app.models.review import AgentReview, CampaignReviewResult, FinalDecision, ReviewScore, aggregate_review_scores


def make_settings(**overrides) -> Settings:
    data = dict(n8n_webhook_url="https://n8n.example.com/webhook/abc123")
    data.update(overrides)
    return Settings(_env_file=None, **data)


def make_brief(**overrides) -> CampaignBrief:
    data = dict(
        product_name="Acme Running Shoes",
        product_description="Lightweight trail running shoes.",
        target_audience="Amateur trail runners",
        campaign_goal="Drive sign-ups",
        tone="energetic",
        channels=["instagram", "email"],
        budget_context="Small budget",
        constraints="Launch by fall",
    )
    data.update(overrides)
    return CampaignBrief(**data)


def make_result(decision=FinalDecision.APPROVED, revision_count=0, revision_instructions=None):
    reviews = [
        AgentReview(
            role=spec.role,
            provider=spec.provider.value,
            scores=ReviewScore(strategy=9, brand_fit=8, copy_quality=9, creativity=7, feasibility=8),
            summary=f"{spec.display_name}'s take.",
            strengths=["Clear positioning"],
            concerns=["Budget is tight"],
        )
        for spec in ALL_ROLES
    ]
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


FIXED_NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


class TestBuildDeliveryPayload:
    def test_builds_expected_top_level_shape(self):
        payload = build_delivery_payload(
            brief=make_brief(),
            result=make_result(),
            human_decision="approved",
            human_feedback=None,
            recipient_email="reviewer@example.com",
            sent_at=FIXED_NOW,
        )
        assert payload.metadata.app_name == APP_NAME
        assert payload.metadata.schema_version == SCHEMA_VERSION
        assert payload.metadata.sent_at == FIXED_NOW
        assert payload.recipient_email == "reviewer@example.com"
        assert payload.human.human_decision == "approved"

    def test_campaign_section_matches_brief(self):
        brief = make_brief()
        payload = build_delivery_payload(
            brief=brief, result=make_result(), human_decision="approved", sent_at=FIXED_NOW
        )
        assert payload.campaign.product_name == brief.product_name
        assert payload.campaign.product_description == brief.product_description
        assert payload.campaign.target_audience == brief.target_audience
        assert payload.campaign.campaign_goal == brief.campaign_goal
        assert payload.campaign.tone == brief.tone
        assert payload.campaign.channels == brief.channels
        assert payload.campaign.budget_context == brief.budget_context
        assert payload.campaign.constraints == brief.constraints

    def test_review_section_includes_every_agent_review(self):
        result = make_result()
        payload = build_delivery_payload(
            brief=make_brief(), result=result, human_decision="approved", sent_at=FIXED_NOW
        )
        assert len(payload.review.individual_agent_reviews) == 3
        roles = {r.role for r in payload.review.individual_agent_reviews}
        assert roles == {spec.role.value for spec in ALL_ROLES}
        for agent_payload, review in zip(payload.review.individual_agent_reviews, result.agent_reviews):
            assert agent_payload.summary == review.summary
            assert agent_payload.strengths == review.strengths
            assert agent_payload.concerns == review.concerns
            assert agent_payload.scores == review.scores

    def test_review_section_includes_scores_and_decision(self):
        result = make_result()
        payload = build_delivery_payload(
            brief=make_brief(), result=result, human_decision="approved", sent_at=FIXED_NOW
        )
        assert payload.review.aggregate_scores == result.aggregate_scores
        assert payload.review.overall_score == result.overall_score
        assert payload.review.final_decision == "approved"
        assert payload.review.final_recommendation == result.final_recommendation
        assert payload.review.revision_count == result.revision_count

    def test_needs_revision_carries_revision_instructions(self):
        result = make_result(decision=FinalDecision.NEEDS_REVISION, revision_instructions="Fix the CTA.")
        payload = build_delivery_payload(
            brief=make_brief(), result=result, human_decision="approved", sent_at=FIXED_NOW
        )
        assert payload.review.final_decision == "needs_revision"
        assert payload.review.revision_instructions == "Fix the CTA."

    def test_human_feedback_is_carried_through(self):
        payload = build_delivery_payload(
            brief=make_brief(),
            result=make_result(),
            human_decision="approved",
            human_feedback="Looks great, ship it.",
            sent_at=FIXED_NOW,
        )
        assert payload.human.human_feedback == "Looks great, ship it."

    def test_recipient_email_defaults_to_none(self):
        payload = build_delivery_payload(
            brief=make_brief(), result=make_result(), human_decision="approved", sent_at=FIXED_NOW
        )
        assert payload.recipient_email is None

    def test_sent_at_defaults_to_now_when_not_given(self):
        before = datetime.now(timezone.utc)
        payload = build_delivery_payload(
            brief=make_brief(), result=make_result(), human_decision="approved"
        )
        after = datetime.now(timezone.utc)
        assert before <= payload.metadata.sent_at <= after

    def test_is_json_serializable_and_never_contains_api_key_shaped_strings(self):
        payload = build_delivery_payload(
            brief=make_brief(), result=make_result(), human_decision="approved", sent_at=FIXED_NOW
        )
        dumped = payload.model_dump(mode="json")
        serialized = str(dumped).lower()
        assert "api_key" not in serialized
        assert "sk-" not in serialized
        assert "llm_config" not in serialized

    def test_does_not_mutate_the_brief_or_result(self):
        brief = make_brief()
        result = make_result()
        original_brief_dump = brief.model_dump()
        original_result_dump = result.model_dump()
        build_delivery_payload(brief=brief, result=result, human_decision="approved", sent_at=FIXED_NOW)
        assert brief.model_dump() == original_brief_dump
        assert result.model_dump() == original_result_dump


class TestSendApprovedReview:
    def test_missing_webhook_url_raises_without_any_http_call(self):
        payload = build_delivery_payload(
            brief=make_brief(), result=make_result(), human_decision="approved", sent_at=FIXED_NOW
        )
        settings = make_settings(n8n_webhook_url=None)
        with patch("app.integrations.n8n.httpx.post") as mock_post:
            with pytest.raises(N8nDeliveryError):
                send_approved_review(payload, settings=settings)
        mock_post.assert_not_called()

    def test_successful_2xx_response_does_not_raise(self):
        payload = build_delivery_payload(
            brief=make_brief(), result=make_result(), human_decision="approved", sent_at=FIXED_NOW
        )
        settings = make_settings()
        fake_response = MagicMock(status_code=200)
        with patch("app.integrations.n8n.httpx.post", return_value=fake_response) as mock_post:
            send_approved_review(payload, settings=settings)
        mock_post.assert_called_once()

    def test_posts_json_to_the_configured_webhook_url_with_explicit_timeout(self):
        payload = build_delivery_payload(
            brief=make_brief(), result=make_result(), human_decision="approved", sent_at=FIXED_NOW
        )
        settings = make_settings(n8n_webhook_url="https://n8n.example.com/webhook/xyz")
        fake_response = MagicMock(status_code=200)
        with patch("app.integrations.n8n.httpx.post", return_value=fake_response) as mock_post:
            send_approved_review(payload, settings=settings, timeout=3.5)

        args, kwargs = mock_post.call_args
        assert args[0] == "https://n8n.example.com/webhook/xyz"
        assert kwargs["json"] == payload.model_dump(mode="json")
        assert kwargs["timeout"] == 3.5

    def test_default_timeout_is_used_when_not_specified(self):
        payload = build_delivery_payload(
            brief=make_brief(), result=make_result(), human_decision="approved", sent_at=FIXED_NOW
        )
        settings = make_settings()
        fake_response = MagicMock(status_code=200)
        with patch("app.integrations.n8n.httpx.post", return_value=fake_response) as mock_post:
            send_approved_review(payload, settings=settings)
        assert mock_post.call_args.kwargs["timeout"] == DEFAULT_TIMEOUT_SECONDS

    @pytest.mark.parametrize("status_code", [400, 404, 500, 502])
    def test_non_2xx_response_raises_controlled_error(self, status_code):
        payload = build_delivery_payload(
            brief=make_brief(), result=make_result(), human_decision="approved", sent_at=FIXED_NOW
        )
        settings = make_settings()
        fake_response = MagicMock(status_code=status_code)
        with patch("app.integrations.n8n.httpx.post", return_value=fake_response):
            with pytest.raises(N8nDeliveryError):
                send_approved_review(payload, settings=settings)

    def test_timeout_raises_controlled_error(self):
        payload = build_delivery_payload(
            brief=make_brief(), result=make_result(), human_decision="approved", sent_at=FIXED_NOW
        )
        settings = make_settings()
        with patch(
            "app.integrations.n8n.httpx.post", side_effect=httpx.TimeoutException("timed out")
        ):
            with pytest.raises(N8nDeliveryError):
                send_approved_review(payload, settings=settings)

    def test_network_error_raises_controlled_error(self):
        payload = build_delivery_payload(
            brief=make_brief(), result=make_result(), human_decision="approved", sent_at=FIXED_NOW
        )
        settings = make_settings()
        with patch(
            "app.integrations.n8n.httpx.post", side_effect=httpx.ConnectError("refused")
        ):
            with pytest.raises(N8nDeliveryError):
                send_approved_review(payload, settings=settings)

    def test_no_automatic_retry_on_failure(self):
        payload = build_delivery_payload(
            brief=make_brief(), result=make_result(), human_decision="approved", sent_at=FIXED_NOW
        )
        settings = make_settings()
        with patch(
            "app.integrations.n8n.httpx.post", side_effect=httpx.ConnectError("refused")
        ) as mock_post:
            with pytest.raises(N8nDeliveryError):
                send_approved_review(payload, settings=settings)
        mock_post.assert_called_once()

    def test_error_message_never_contains_the_webhook_url(self):
        secret_url = "https://n8n.example.com/webhook/super-secret-id-123"
        payload = build_delivery_payload(
            brief=make_brief(), result=make_result(), human_decision="approved", sent_at=FIXED_NOW
        )
        settings = make_settings(n8n_webhook_url=secret_url)
        fake_response = MagicMock(status_code=500)
        with patch("app.integrations.n8n.httpx.post", return_value=fake_response):
            try:
                send_approved_review(payload, settings=settings)
                pytest.fail("expected N8nDeliveryError")
            except N8nDeliveryError as exc:
                assert secret_url not in str(exc)

    def test_missing_webhook_url_error_message_is_safe(self):
        payload = build_delivery_payload(
            brief=make_brief(), result=make_result(), human_decision="approved", sent_at=FIXED_NOW
        )
        settings = make_settings(n8n_webhook_url=None)
        try:
            send_approved_review(payload, settings=settings)
            pytest.fail("expected N8nDeliveryError")
        except N8nDeliveryError as exc:
            assert "N8N_WEBHOOK_URL" in str(exc)
