"""Transient, in-session Human-in-the-Loop state for the Gradio UI.

Not persisted anywhere (no database — Phase 5 explicitly excludes one) —
lives only in a `gr.State()` for the duration of one browser session.
Every transition here is a pure function (old state in, new state out, no
mutation, no Gradio import) so this whole file is unit-testable without
launching a UI.

Bounding the revision allowance: Phase 4's `run_campaign_review()` already
runs at most one *automatic* revision cycle internally before ever
returning (see `CampaignReviewResult.revision_count`, capped at 1). This
module adds one more, independent, *human-requested* revision on top of
that — also capped at 1, via `revision_used`. See README "Phase 5" for the
combined bound across both layers.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel

from app.models.campaign import CampaignBrief
from app.models.review import CampaignReviewResult


class HumanDecision(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REVISION_REQUESTED = "revision_requested"


class SendStatus(str, Enum):
    """Status of sending the approved review to n8n (Phase 6). Distinct
    from `HumanDecision`: a review can be APPROVED and still NOT_SENT, or
    APPROVED and FAILED (a send attempt that didn't go through)."""

    NOT_SENT = "not_sent"
    SENT = "sent"
    FAILED = "failed"


class HilSessionState(BaseModel):
    """One review flow's worth of UI state: the brief that was submitted,
    the latest result, where the human is in the approve/revise loop, and
    whether the approved result has been sent downstream.
    """

    original_brief: Optional[CampaignBrief] = None
    result: Optional[CampaignReviewResult] = None
    human_decision: HumanDecision = HumanDecision.PENDING
    human_feedback: Optional[str] = None
    revision_used: bool = False
    send_status: SendStatus = SendStatus.NOT_SENT
    send_error: Optional[str] = None

    @property
    def can_approve(self) -> bool:
        return self.result is not None and self.human_decision != HumanDecision.APPROVED

    @property
    def can_request_revision(self) -> bool:
        """A human-requested revision is available only when there is a
        result to react to, it hasn't already been approved, and the one
        allowed human-requested revision hasn't been used yet."""
        return (
            self.result is not None
            and self.human_decision != HumanDecision.APPROVED
            and not self.revision_used
        )

    @property
    def can_send(self) -> bool:
        """Sending is allowed only after human approval, and only while it
        hasn't already succeeded once — a failed attempt may be retried
        manually, but a confirmed success can't be re-triggered by
        accident."""
        return (
            self.result is not None
            and self.human_decision == HumanDecision.APPROVED
            and self.send_status != SendStatus.SENT
        )


def new_session_state() -> HilSessionState:
    """A fresh state for a new review flow. Each 'Start AI Review' click
    starts from one of these — the one-revision allowance is per review
    flow, not a global app-lifetime counter."""
    return HilSessionState()


def with_review_result(
    state: HilSessionState, brief: CampaignBrief, result: CampaignReviewResult
) -> HilSessionState:
    """Store a freshly completed review result.

    Deliberately does NOT touch `revision_used` or `human_feedback` — those
    persist across the human-requested revision that may have produced this
    new result (see `mark_revision_requested`). `human_decision` resets to
    PENDING because this is a new result the human hasn't reacted to yet,
    and `send_status`/`send_error` reset too — a new result has never been
    sent, regardless of whether a previous result at this brief was.
    """
    return state.model_copy(
        update={
            "original_brief": brief,
            "result": result,
            "human_decision": HumanDecision.PENDING,
            "send_status": SendStatus.NOT_SENT,
            "send_error": None,
        }
    )


def approve(state: HilSessionState) -> HilSessionState:
    """Record human approval. Makes no LLM calls — the result is already
    final; this only changes how the UI displays it."""
    if state.result is None:
        raise ValueError("Cannot approve: there is no review result yet.")
    return state.model_copy(update={"human_decision": HumanDecision.APPROVED})


def mark_revision_requested(state: HilSessionState, feedback: Optional[str]) -> HilSessionState:
    """Record that the human is spending their one allowed revision.

    Raises ValueError if there's no result yet, the result was already
    approved, or the allowance was already used — the caller (app.ui.
    handlers) checks this *before* re-running the workflow, so a disallowed
    request never reaches the LLMs at all.
    """
    if state.result is None:
        raise ValueError("Cannot request a revision: there is no review result yet.")
    if state.human_decision == HumanDecision.APPROVED:
        raise ValueError("Cannot request a revision: this review was already approved.")
    if state.revision_used:
        raise ValueError("The one allowed human-requested revision has already been used.")
    return state.model_copy(
        update={
            "human_decision": HumanDecision.REVISION_REQUESTED,
            "human_feedback": feedback,
            "revision_used": True,
        }
    )


def ensure_can_send(state: HilSessionState) -> None:
    """Raise ValueError if sending isn't currently allowed.

    Checked BEFORE any HTTP request is made (see app.ui.handlers.
    send_review) — a disallowed send never reaches the network, exactly
    like `mark_revision_requested` never reaches the LLMs for a disallowed
    revision.
    """
    if state.result is None:
        raise ValueError("Cannot send: there is no review result yet.")
    if state.human_decision != HumanDecision.APPROVED:
        raise ValueError("Cannot send: this review has not been approved yet.")
    if state.send_status == SendStatus.SENT:
        raise ValueError("This review has already been sent.")


def mark_send_success(state: HilSessionState) -> HilSessionState:
    """Record a confirmed successful send. Does not touch `result` — sending
    never modifies the CampaignReviewResult."""
    return state.model_copy(update={"send_status": SendStatus.SENT, "send_error": None})


def mark_send_failed(state: HilSessionState, message: str) -> HilSessionState:
    """Record a failed send attempt. The review remains APPROVED and
    `can_send` becomes True again — a failed send may be retried manually,
    but only via another explicit click, never automatically."""
    return state.model_copy(update={"send_status": SendStatus.FAILED, "send_error": message})
