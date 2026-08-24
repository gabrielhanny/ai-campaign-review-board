"""Service/handler functions that Gradio callbacks call into.

Deliberately Gradio-free (no `import gradio`) so all of this is
unit-testable without launching a UI or a browser — app/ui/app.py wraps
these plain-Python return values into gr.update(...) calls where needed.

Each public function here returns the same 9-tuple shape:

    (state, error_banner, board_status, result_panel, hil_panel,
     send_panel, approve_enabled, revision_enabled, send_enabled)

so app.py can wire all four Gradio callbacks (start / approve / request
revision / send) through one small adapter without duplicating rendering
logic.
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

from pydantic import ValidationError

from app.config.settings import get_settings
from app.integrations.n8n import N8nDeliveryError, build_delivery_payload, send_approved_review
from app.models.campaign import CampaignBrief
from app.ui.state import (
    HilSessionState,
    approve as _approve,
    ensure_can_send,
    mark_revision_requested,
    mark_send_failed,
    mark_send_success,
    new_session_state,
    with_review_result,
)
from app.ui.view_models import (
    render_board_status,
    render_hil_panel,
    render_result_panel,
    render_send_panel,
)
from app.workflows.review import StructuredReviewError, run_campaign_review

logger = logging.getLogger(__name__)

UiResult = Tuple[HilSessionState, str, str, str, str, str, bool, bool, bool]

FRIENDLY_VALIDATION_MESSAGE = (
    "⚠️ Please fill in all required fields (product name, description, "
    "target audience, campaign goal, tone, and at least one channel)."
)
FRIENDLY_STRUCTURED_REVIEW_MESSAGE = (
    "⚠️ One of the AI reviewers returned a response the app couldn't "
    "understand. This is usually transient — try starting the review again."
)
FRIENDLY_MISSING_KEY_MESSAGE = (
    "⚠️ Missing or invalid API key configuration. Check that OPENAI_API_KEY, "
    "GOOGLE_API_KEY, and ANTHROPIC_API_KEY are set in your .env file, then "
    "restart the app."
)
FRIENDLY_GENERIC_MESSAGE = "⚠️ Something went wrong while running the review. Please try again."


def build_campaign_brief_from_form(
    product_name: str,
    product_description: str,
    target_audience: str,
    campaign_goal: str,
    tone: str,
    channels_text: str,
    budget_context: str,
    constraints: str,
) -> CampaignBrief:
    """Turn raw Gradio form field values into a validated CampaignBrief.

    Pure — no I/O. Raises pydantic.ValidationError on invalid input (e.g. a
    required field left blank), which callers translate into
    FRIENDLY_VALIDATION_MESSAGE rather than a raw traceback.
    """
    channels = [c.strip() for c in (channels_text or "").split(",") if c.strip()]
    return CampaignBrief(
        product_name=(product_name or "").strip(),
        product_description=(product_description or "").strip(),
        target_audience=(target_audience or "").strip(),
        campaign_goal=(campaign_goal or "").strip(),
        tone=(tone or "").strip(),
        channels=channels,
        budget_context=(budget_context or "").strip() or None,
        constraints=(constraints or "").strip() or None,
    )


def apply_human_feedback(brief: CampaignBrief, feedback: Optional[str]) -> CampaignBrief:
    """Fold optional human revision feedback into the brief's `constraints`
    field for the one allowed human-requested revision.

    Same pattern as Phase 4's own revision-context folding: reuse the
    existing field rather than adding a new one to CampaignBrief's schema.
    """
    feedback = (feedback or "").strip()
    if not feedback:
        return brief
    note = f"Human reviewer feedback:\n{feedback}"
    merged = f"{brief.constraints}\n\n{note}" if brief.constraints else note
    return brief.model_copy(update={"constraints": merged})


def friendly_error_message(exc: Exception) -> str:
    """Map an exception raised while running a review into a short,
    user-safe message.

    Never includes the exception's raw text (which could echo back part of
    a stack trace or config detail) — only a fixed, category-appropriate
    message. Callers are expected to log the real exception separately
    (see logger.exception(...) calls in this module) for debugging.
    """
    if isinstance(exc, ValidationError):
        return FRIENDLY_VALIDATION_MESSAGE
    if isinstance(exc, StructuredReviewError):
        return FRIENDLY_STRUCTURED_REVIEW_MESSAGE
    if isinstance(exc, ValueError) and "API_KEY" in str(exc).upper():
        return FRIENDLY_MISSING_KEY_MESSAGE
    return FRIENDLY_GENERIC_MESSAGE


def render_ui(state: HilSessionState) -> Tuple[str, str, str, str, bool, bool, bool]:
    """Single source of truth for what the UI should show given a state.

    Returns (board_status_md, result_md, hil_md, send_md, approve_enabled,
    revision_enabled, send_enabled). Shared by every handler below so
    start/approve/revision-request/send all render identically from the
    same state.
    """
    return (
        render_board_status(state),
        render_result_panel(state),
        render_hil_panel(state),
        render_send_panel(state),
        state.can_approve,
        state.can_request_revision,
        state.can_send,
    )


def start_review(
    product_name: str,
    product_description: str,
    target_audience: str,
    campaign_goal: str,
    tone: str,
    channels_text: str,
    budget_context: str,
    constraints: str,
) -> UiResult:
    """Handle the 'Start AI Review' click.

    Always starts a brand-new session state: each review flow gets its own
    fresh one-revision allowance rather than a global, app-lifetime
    counter — see README "Phase 5" for why that's the chosen bound.
    """
    state = new_session_state()

    try:
        brief = build_campaign_brief_from_form(
            product_name,
            product_description,
            target_audience,
            campaign_goal,
            tone,
            channels_text,
            budget_context,
            constraints,
        )
    except ValidationError as exc:
        return (state, friendly_error_message(exc), *render_ui(state))

    try:
        result = run_campaign_review(brief)
    except Exception as exc:  # noqa: BLE001 - translated to a friendly message below
        logger.exception("run_campaign_review failed during initial review")
        return (state, friendly_error_message(exc), *render_ui(state))

    state = with_review_result(state, brief, result)
    return (state, "", *render_ui(state))


def approve_review(state: HilSessionState) -> UiResult:
    """Handle the 'Approve' click. Never calls an LLM — only updates the
    human_decision on the already-final result."""
    try:
        state = _approve(state)
    except ValueError as exc:
        return (state, str(exc), *render_ui(state))
    return (state, "", *render_ui(state))


def request_revision(state: HilSessionState, feedback: str) -> UiResult:
    """Handle the 'Request Revision' click.

    Reuses run_campaign_review() (Phase 4's already-bounded workflow)
    rather than building a second revision mechanism. The allowance is
    marked used *before* the re-run, so a failed re-run still consumes it —
    this app never automatically retries a failed review.
    """
    try:
        marked_state = mark_revision_requested(state, feedback)
    except ValueError as exc:
        return (state, str(exc), *render_ui(state))

    revised_brief = apply_human_feedback(marked_state.original_brief, feedback)
    try:
        new_result = run_campaign_review(revised_brief)
    except Exception as exc:  # noqa: BLE001
        logger.exception("run_campaign_review failed during human-requested revision")
        return (marked_state, friendly_error_message(exc), *render_ui(marked_state))

    final_state = with_review_result(marked_state, revised_brief, new_result)
    return (final_state, "", *render_ui(final_state))


def send_review(state: HilSessionState) -> UiResult:
    """Handle the 'Send Approved Review' click.

    Never calls run_campaign_review() or any LLM — this only reads the
    already-final CampaignReviewResult and HIL state already held in
    session, builds the Part B payload, and makes one HTTP POST via
    app.integrations.n8n. Sending never modifies `state.result`.
    """
    try:
        ensure_can_send(state)
    except ValueError as exc:
        return (state, str(exc), *render_ui(state))

    settings = get_settings()
    payload = build_delivery_payload(
        brief=state.original_brief,
        result=state.result,
        human_decision=state.human_decision.value,
        human_feedback=state.human_feedback,
        recipient_email=settings.review_delivery_email,
    )

    try:
        send_approved_review(payload, settings=settings)
    except N8nDeliveryError as exc:
        # The exception's own message is already a fixed, safe string (see
        # app/integrations/n8n.py) — safe to show directly, no need to run
        # it through friendly_error_message().
        new_state = mark_send_failed(state, str(exc))
        return (new_state, "", *render_ui(new_state))
    except Exception:  # noqa: BLE001 - defensive: never leak a raw traceback to the UI
        logger.exception("Unexpected error while sending the approved review")
        new_state = mark_send_failed(state, FRIENDLY_GENERIC_MESSAGE)
        return (new_state, "", *render_ui(new_state))

    new_state = mark_send_success(state)
    return (new_state, "", *render_ui(new_state))
