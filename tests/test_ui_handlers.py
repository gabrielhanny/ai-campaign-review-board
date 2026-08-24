"""Unit tests for app.ui.handlers — the Gradio-free service layer.

run_campaign_review and send_approved_review are mocked everywhere; these
tests never call OpenAI, Gemini, Anthropic, or n8n.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest
from pydantic import ValidationError

from app.agents.roles import ALL_ROLES
from app.integrations.n8n import N8nDeliveryError
from app.models.review import (
    AgentReview,
    CampaignReviewResult,
    FinalDecision,
    ReviewScore,
    aggregate_review_scores,
)
from app.ui.handlers import (
    FRIENDLY_MISSING_KEY_MESSAGE,
    FRIENDLY_STRUCTURED_REVIEW_MESSAGE,
    FRIENDLY_VALIDATION_MESSAGE,
    apply_human_feedback,
    approve_review,
    build_campaign_brief_from_form,
    friendly_error_message,
    request_revision,
    send_review,
    start_review,
)
from app.ui.state import HumanDecision, SendStatus, approve, new_session_state, with_review_result
from app.workflows.review import StructuredReviewError

VALID_FORM_ARGS = (
    "Acme Running Shoes",
    "Lightweight trail running shoes.",
    "Amateur trail runners",
    "Drive sign-ups",
    "energetic",
    "instagram, email",
    "Small budget",
    "",
)


def make_result(decision=FinalDecision.APPROVED, revision_count=0, revision_instructions=None):
    reviews = [
        AgentReview(
            role=spec.role,
            provider=spec.provider.value,
            scores=ReviewScore(strategy=9, brand_fit=9, copy_quality=9, creativity=9, feasibility=9),
            summary="Solid.",
        )
        for spec in ALL_ROLES
    ]
    aggregate = aggregate_review_scores(reviews)
    return CampaignReviewResult(
        agent_reviews=reviews,
        aggregate_scores=aggregate,
        overall_score=aggregate.overall,
        final_decision=decision,
        final_recommendation="Ship it.",
        revision_instructions=revision_instructions,
        revision_count=revision_count,
    )


def make_approved_state():
    state = with_review_result(
        new_session_state(), build_campaign_brief_from_form(*VALID_FORM_ARGS), make_result()
    )
    return approve(state)


class TestBuildCampaignBriefFromForm:
    def test_builds_a_valid_brief(self):
        brief = build_campaign_brief_from_form(*VALID_FORM_ARGS)
        assert brief.product_name == "Acme Running Shoes"
        assert brief.channels == ["instagram", "email"]
        assert brief.constraints is None

    def test_splits_and_trims_channels(self):
        brief = build_campaign_brief_from_form(
            "P", "D", "A", "G", "T", " instagram ,  email , tiktok ", "", ""
        )
        assert brief.channels == ["instagram", "email", "tiktok"]

    def test_blank_required_field_raises_validation_error(self):
        with pytest.raises(ValidationError):
            build_campaign_brief_from_form("", "D", "A", "G", "T", "instagram", "", "")

    def test_blank_channels_raises_validation_error(self):
        with pytest.raises(ValidationError):
            build_campaign_brief_from_form("P", "D", "A", "G", "T", "", "", "")

    def test_empty_optional_fields_become_none(self):
        brief = build_campaign_brief_from_form("P", "D", "A", "G", "T", "instagram", "  ", "  ")
        assert brief.budget_context is None
        assert brief.constraints is None


class TestApplyHumanFeedback:
    def test_no_feedback_returns_the_same_brief_object(self):
        brief = build_campaign_brief_from_form(*VALID_FORM_ARGS)
        assert apply_human_feedback(brief, None) is brief
        assert apply_human_feedback(brief, "   ") is brief

    def test_feedback_appended_to_existing_constraints(self):
        brief = build_campaign_brief_from_form(
            "P", "D", "A", "G", "T", "instagram", "", "Keep it under $5k"
        )
        revised = apply_human_feedback(brief, "Make the CTA punchier")
        assert "Keep it under $5k" in revised.constraints
        assert "Make the CTA punchier" in revised.constraints

    def test_feedback_set_when_no_prior_constraints(self):
        brief = build_campaign_brief_from_form("P", "D", "A", "G", "T", "instagram", "", "")
        revised = apply_human_feedback(brief, "Make the CTA punchier")
        assert "Make the CTA punchier" in revised.constraints


class TestFriendlyErrorMessage:
    def test_validation_error_maps_to_friendly_validation_message(self):
        try:
            build_campaign_brief_from_form("", "D", "A", "G", "T", "instagram", "", "")
        except ValidationError as exc:
            assert friendly_error_message(exc) == FRIENDLY_VALIDATION_MESSAGE
        else:
            pytest.fail("expected ValidationError")

    def test_structured_review_error_maps_to_friendly_message(self):
        assert friendly_error_message(StructuredReviewError("bad json")) == FRIENDLY_STRUCTURED_REVIEW_MESSAGE

    def test_missing_api_key_error_maps_to_friendly_message(self):
        assert (
            friendly_error_message(ValueError("OPENAI_API_KEY is not set"))
            == FRIENDLY_MISSING_KEY_MESSAGE
        )

    def test_generic_exception_gets_generic_message(self):
        msg = friendly_error_message(RuntimeError("connection reset"))
        assert "went wrong" in msg.lower()

    def test_never_echoes_the_raw_exception_text(self):
        secret_ish = ValueError("OPENAI_API_KEY is not set: sk-should-never-appear")
        msg = friendly_error_message(secret_ish)
        assert "sk-should-never-appear" not in msg


class TestStartReview:
    def test_success_populates_state_and_clears_error(self):
        with patch("app.ui.handlers.run_campaign_review", return_value=make_result()) as mock_run:
            (
                state,
                error,
                board_md,
                result_md,
                hil_md,
                send_md,
                approve_en,
                revision_en,
                send_en,
            ) = start_review(*VALID_FORM_ARGS)
        mock_run.assert_called_once()
        assert error == ""
        assert state.result is not None
        assert approve_en is True
        assert send_en is False  # not approved yet
        assert "APPROVED" in result_md

    def test_needs_revision_enables_revision_button(self):
        result = make_result(decision=FinalDecision.NEEDS_REVISION, revision_instructions="Fix it")
        with patch("app.ui.handlers.run_campaign_review", return_value=result):
            outputs = start_review(*VALID_FORM_ARGS)
        revision_en = outputs[7]
        assert revision_en is True

    def test_invalid_form_never_calls_run_campaign_review(self):
        with patch("app.ui.handlers.run_campaign_review") as mock_run:
            state, error, *_ = start_review("", "D", "A", "G", "T", "instagram", "", "")
        mock_run.assert_not_called()
        assert error == FRIENDLY_VALIDATION_MESSAGE
        assert state.result is None

    def test_workflow_exception_produces_friendly_error_and_empty_state(self):
        with patch(
            "app.ui.handlers.run_campaign_review", side_effect=StructuredReviewError("bad")
        ):
            state, error, *_ = start_review(*VALID_FORM_ARGS)
        assert error == FRIENDLY_STRUCTURED_REVIEW_MESSAGE
        assert state.result is None

    def test_each_call_starts_a_fresh_session(self):
        with patch("app.ui.handlers.run_campaign_review", return_value=make_result()):
            state, *_ = start_review(*VALID_FORM_ARGS)
        assert state.revision_used is False
        assert state.human_decision == HumanDecision.PENDING
        assert state.send_status == SendStatus.NOT_SENT


class TestApproveReview:
    def test_approves_a_pending_result_and_enables_send(self):
        state = with_review_result(
            new_session_state(), build_campaign_brief_from_form(*VALID_FORM_ARGS), make_result()
        )
        (
            new_state,
            error,
            board_md,
            result_md,
            hil_md,
            send_md,
            approve_en,
            revision_en,
            send_en,
        ) = approve_review(state)
        assert new_state.human_decision == HumanDecision.APPROVED
        assert error == ""
        assert approve_en is False
        assert revision_en is False
        assert send_en is True
        assert "Ready to send" in send_md

    def test_approving_with_no_result_yields_friendly_error_not_a_crash(self):
        state, error, *_ = approve_review(new_session_state())
        assert error != ""
        assert state.result is None

    def test_never_calls_the_workflow(self):
        state = with_review_result(
            new_session_state(), build_campaign_brief_from_form(*VALID_FORM_ARGS), make_result()
        )
        with patch("app.ui.handlers.run_campaign_review") as mock_run:
            approve_review(state)
        mock_run.assert_not_called()


class TestRequestRevision:
    def test_success_reruns_workflow_with_feedback_folded_in(self):
        initial = with_review_result(
            new_session_state(),
            build_campaign_brief_from_form(*VALID_FORM_ARGS),
            make_result(decision=FinalDecision.NEEDS_REVISION, revision_instructions="Fix CTA"),
        )
        revised_result = make_result(decision=FinalDecision.APPROVED)
        with patch(
            "app.ui.handlers.run_campaign_review", return_value=revised_result
        ) as mock_run:
            outputs = request_revision(initial, "please clarify audience")

        new_state, error = outputs[0], outputs[1]
        approve_en, revision_en, send_en = outputs[6], outputs[7], outputs[8]

        mock_run.assert_called_once()
        called_brief = mock_run.call_args.args[0]
        assert "please clarify audience" in (called_brief.constraints or "")
        assert error == ""
        assert new_state.revision_used is True
        assert new_state.result is revised_result
        assert revision_en is False  # allowance now exhausted
        assert approve_en is True
        assert send_en is False  # new result is only PENDING, not yet approved

    def test_second_request_is_rejected_without_calling_the_workflow_again(self):
        initial = with_review_result(
            new_session_state(),
            build_campaign_brief_from_form(*VALID_FORM_ARGS),
            make_result(decision=FinalDecision.NEEDS_REVISION),
        )
        with patch(
            "app.ui.handlers.run_campaign_review", return_value=make_result()
        ) as mock_run:
            after_first, _, *_r = request_revision(initial, "first")
            after_second, error, *_r2 = request_revision(after_first, "second")

        assert mock_run.call_count == 1
        assert error != ""
        assert after_second.revision_used is True

    def test_failed_rerun_still_consumes_the_allowance_no_auto_retry(self):
        initial = with_review_result(
            new_session_state(),
            build_campaign_brief_from_form(*VALID_FORM_ARGS),
            make_result(decision=FinalDecision.NEEDS_REVISION),
        )
        with patch("app.ui.handlers.run_campaign_review", side_effect=RuntimeError("boom")):
            outputs = request_revision(initial, "feedback")
        new_state, error = outputs[0], outputs[1]
        revision_en = outputs[7]

        assert new_state.revision_used is True
        assert revision_en is False
        assert error != ""

    def test_no_feedback_is_allowed(self):
        initial = with_review_result(
            new_session_state(),
            build_campaign_brief_from_form(*VALID_FORM_ARGS),
            make_result(decision=FinalDecision.NEEDS_REVISION),
        )
        with patch(
            "app.ui.handlers.run_campaign_review", return_value=make_result()
        ) as mock_run:
            new_state, error, *_rest = request_revision(initial, "")
        mock_run.assert_called_once()
        assert error == ""

    def test_requesting_with_no_result_yields_friendly_error_not_a_crash(self):
        state, error, *_ = request_revision(new_session_state(), "feedback")
        assert error != ""
        assert state.result is None


class TestSendReview:
    def test_send_before_approval_is_rejected_without_any_http_call(self):
        state = with_review_result(
            new_session_state(), build_campaign_brief_from_form(*VALID_FORM_ARGS), make_result()
        )
        with patch("app.ui.handlers.send_approved_review") as mock_send:
            new_state, error, *_rest = send_review(state)
        mock_send.assert_not_called()
        assert error != ""
        assert new_state.send_status == SendStatus.NOT_SENT

    def test_send_with_no_result_is_rejected(self):
        with patch("app.ui.handlers.send_approved_review") as mock_send:
            state, error, *_rest = send_review(new_session_state())
        mock_send.assert_not_called()
        assert error != ""

    def test_successful_send_marks_state_sent_and_disables_send_button(self):
        state = make_approved_state()
        with patch("app.ui.handlers.send_approved_review", return_value=None) as mock_send:
            outputs = send_review(state)
        new_state, error = outputs[0], outputs[1]
        send_md = outputs[5]
        approve_en, revision_en, send_en = outputs[6], outputs[7], outputs[8]

        mock_send.assert_called_once()
        assert error == ""
        assert new_state.send_status == SendStatus.SENT
        assert "Sent successfully" in send_md
        assert send_en is False
        assert approve_en is False
        assert revision_en is False

    def test_failed_send_marks_state_failed_and_allows_retry(self):
        state = make_approved_state()
        with patch(
            "app.ui.handlers.send_approved_review",
            side_effect=N8nDeliveryError("N8N_WEBHOOK_URL is not configured."),
        ):
            outputs = send_review(state)
        new_state, error = outputs[0], outputs[1]
        send_md = outputs[5]
        send_en = outputs[8]

        assert new_state.send_status == SendStatus.FAILED
        assert error == ""  # failure is shown in the send panel, not the generic error banner
        assert "Failed to send" in send_md
        assert send_en is True  # retry is allowed

    def test_unexpected_exception_never_leaks_a_traceback(self):
        state = make_approved_state()
        with patch(
            "app.ui.handlers.send_approved_review", side_effect=RuntimeError("boom, secret=xyz")
        ):
            outputs = send_review(state)
        send_md = outputs[5]
        assert "boom" not in send_md
        assert "secret=xyz" not in send_md

    def test_duplicate_send_after_success_is_prevented(self):
        state = make_approved_state()
        with patch("app.ui.handlers.send_approved_review", return_value=None) as mock_send:
            sent_once = send_review(state)[0]
            outputs = send_review(sent_once)

        # Second call must not have made another HTTP request.
        assert mock_send.call_count == 1
        error = outputs[1]
        assert error != ""

    def test_never_calls_run_campaign_review(self):
        state = make_approved_state()
        with patch("app.ui.handlers.send_approved_review", return_value=None), patch(
            "app.ui.handlers.run_campaign_review"
        ) as mock_review:
            send_review(state)
        mock_review.assert_not_called()

    def test_does_not_modify_the_review_result(self):
        state = make_approved_state()
        original_result = state.result
        with patch("app.ui.handlers.send_approved_review", return_value=None):
            new_state = send_review(state)[0]
        assert new_state.result is original_result
