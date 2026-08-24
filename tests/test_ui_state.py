"""Unit tests for app.ui.state — pure HIL session-state transitions.

No Gradio, no LLM calls.
"""
from __future__ import annotations

import pytest

from app.agents.roles import ALL_ROLES
from app.models.campaign import CampaignBrief
from app.models.review import AgentReview, CampaignReviewResult, FinalDecision, ReviewScore
from app.ui.state import (
    HilSessionState,
    HumanDecision,
    SendStatus,
    approve,
    ensure_can_send,
    mark_revision_requested,
    mark_send_failed,
    mark_send_success,
    new_session_state,
    with_review_result,
)


def make_brief(**overrides) -> CampaignBrief:
    data = dict(
        product_name="Acme Running Shoes",
        product_description="Lightweight trail running shoes.",
        target_audience="Amateur trail runners",
        campaign_goal="Drive sign-ups",
        tone="energetic",
        channels=["instagram"],
    )
    data.update(overrides)
    return CampaignBrief(**data)


def make_result(
    decision: FinalDecision = FinalDecision.APPROVED, revision_count: int = 0
) -> CampaignReviewResult:
    reviews = [
        AgentReview(
            role=spec.role,
            provider=spec.provider.value,
            scores=ReviewScore(strategy=9, brand_fit=9, copy_quality=9, creativity=9, feasibility=9),
            summary="Looks good.",
        )
        for spec in ALL_ROLES
    ]
    return CampaignReviewResult(
        agent_reviews=reviews,
        overall_score=9.0,
        final_decision=decision,
        final_recommendation="Ship it.",
        revision_count=revision_count,
    )


class TestNewSessionState:
    def test_starts_empty_and_pending(self):
        state = new_session_state()
        assert state.result is None
        assert state.original_brief is None
        assert state.human_decision == HumanDecision.PENDING
        assert state.revision_used is False
        assert state.can_approve is False
        assert state.can_request_revision is False


class TestWithReviewResult:
    def test_stores_brief_and_result_and_resets_to_pending(self):
        state = new_session_state()
        brief = make_brief()
        result = make_result()
        new_state = with_review_result(state, brief, result)
        assert new_state.original_brief is brief
        assert new_state.result is result
        assert new_state.human_decision == HumanDecision.PENDING
        assert new_state.can_approve is True

    def test_does_not_touch_revision_used_or_feedback(self):
        state = HilSessionState(revision_used=True, human_feedback="earlier feedback")
        new_state = with_review_result(state, make_brief(), make_result())
        assert new_state.revision_used is True
        assert new_state.human_feedback == "earlier feedback"

    def test_resets_send_status_for_the_new_result(self):
        state = HilSessionState(send_status=SendStatus.SENT)
        new_state = with_review_result(state, make_brief(), make_result())
        assert new_state.send_status == SendStatus.NOT_SENT
        assert new_state.send_error is None


class TestApprove:
    def test_raises_when_no_result_yet(self):
        with pytest.raises(ValueError):
            approve(new_session_state())

    def test_sets_human_decision_to_approved(self):
        state = with_review_result(new_session_state(), make_brief(), make_result())
        approved_state = approve(state)
        assert approved_state.human_decision == HumanDecision.APPROVED
        assert approved_state.can_approve is False
        assert approved_state.can_request_revision is False

    def test_preserves_the_result_for_later_phases(self):
        result = make_result()
        state = with_review_result(new_session_state(), make_brief(), result)
        approved_state = approve(state)
        # Same CampaignReviewResult object, preserved for Phase 6 export/send.
        assert approved_state.result is result


class TestMarkRevisionRequested:
    def test_raises_when_no_result_yet(self):
        with pytest.raises(ValueError):
            mark_revision_requested(new_session_state(), "feedback")

    def test_raises_when_already_approved(self):
        state = approve(with_review_result(new_session_state(), make_brief(), make_result()))
        with pytest.raises(ValueError):
            mark_revision_requested(state, "feedback")

    def test_raises_when_already_used(self):
        state = with_review_result(
            new_session_state(), make_brief(), make_result(decision=FinalDecision.NEEDS_REVISION)
        )
        once = mark_revision_requested(state, "first request")
        with pytest.raises(ValueError):
            mark_revision_requested(once, "second request")

    def test_sets_decision_feedback_and_marks_used(self):
        state = with_review_result(
            new_session_state(), make_brief(), make_result(decision=FinalDecision.NEEDS_REVISION)
        )
        new_state = mark_revision_requested(state, "please tighten the CTA")
        assert new_state.human_decision == HumanDecision.REVISION_REQUESTED
        assert new_state.human_feedback == "please tighten the CTA"
        assert new_state.revision_used is True
        assert new_state.can_request_revision is False

    def test_feedback_is_optional(self):
        state = with_review_result(new_session_state(), make_brief(), make_result())
        new_state = mark_revision_requested(state, None)
        assert new_state.human_feedback is None
        assert new_state.revision_used is True


class TestEnsureCanSend:
    def test_raises_when_no_result_yet(self):
        with pytest.raises(ValueError):
            ensure_can_send(new_session_state())

    def test_raises_when_not_yet_approved(self):
        state = with_review_result(new_session_state(), make_brief(), make_result())
        with pytest.raises(ValueError):
            ensure_can_send(state)

    def test_raises_when_already_sent(self):
        state = approve(with_review_result(new_session_state(), make_brief(), make_result()))
        state = mark_send_success(state)
        with pytest.raises(ValueError):
            ensure_can_send(state)

    def test_allows_when_approved_and_not_sent(self):
        state = approve(with_review_result(new_session_state(), make_brief(), make_result()))
        ensure_can_send(state)  # must not raise

    def test_allows_retry_after_a_failed_send(self):
        state = approve(with_review_result(new_session_state(), make_brief(), make_result()))
        state = mark_send_failed(state, "network error")
        ensure_can_send(state)  # must not raise


class TestSendStateTransitions:
    def test_can_send_only_after_approval(self):
        state = with_review_result(new_session_state(), make_brief(), make_result())
        assert state.can_send is False
        approved_state = approve(state)
        assert approved_state.can_send is True

    def test_mark_send_success_disables_further_sends(self):
        state = approve(with_review_result(new_session_state(), make_brief(), make_result()))
        sent_state = mark_send_success(state)
        assert sent_state.send_status == SendStatus.SENT
        assert sent_state.send_error is None
        assert sent_state.can_send is False

    def test_mark_send_failed_keeps_can_send_true_for_retry(self):
        state = approve(with_review_result(new_session_state(), make_brief(), make_result()))
        failed_state = mark_send_failed(state, "Timed out contacting the n8n webhook.")
        assert failed_state.send_status == SendStatus.FAILED
        assert failed_state.send_error == "Timed out contacting the n8n webhook."
        assert failed_state.can_send is True

    def test_send_never_changes_the_result_or_approval_decision(self):
        result = make_result()
        state = approve(with_review_result(new_session_state(), make_brief(), result))
        sent_state = mark_send_success(state)
        assert sent_state.result is result
        assert sent_state.human_decision == HumanDecision.APPROVED
