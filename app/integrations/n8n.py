"""Downstream n8n integration: send an already-approved campaign review to
n8n for Gmail delivery (Phase 6).

Architecture boundary — read this before touching this file:

- AG2 (app.agents / app.workflows.board / app.workflows.review) owns ALL AI
  orchestration. n8n never orchestrates agents, scoring, or decisions.
- Python (app.models.review) owns the deterministic approval decision.
- Gradio (app.ui) owns Human-in-the-Loop.
- n8n is ONLY a downstream automation layer: it receives an explicit JSON
  payload over a webhook and sends an email. It has no say in what gets
  sent or whether it's allowed to be sent — that gate lives in
  app.ui.handlers (human_decision must already be APPROVED).

This module does two things, deliberately kept in one small file:
1. Define the stable, explicit wire contract (the `N8n*Payload` models) —
   never `CampaignReviewResult.model_dump()` verbatim, so an internal model
   change can't silently change what n8n receives.
2. Send it over HTTP: one POST, an explicit timeout, no automatic retries,
   and no secret ever appears in a raised exception's message.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import httpx
from pydantic import BaseModel, ConfigDict, Field

from app.config.settings import Settings, get_settings
from app.models.campaign import CampaignBrief
from app.models.review import AggregateScores, CampaignReviewResult, ReviewScore

APP_NAME = "AI Campaign Review Board"
SCHEMA_VERSION = "1.0"
DEFAULT_TIMEOUT_SECONDS = 10.0


class N8nDeliveryError(Exception):
    """Raised when sending an approved review to n8n fails in a controlled
    way: missing webhook configuration, a non-2xx response, a timeout, or a
    network error. The message is always a fixed, safe string — never the
    webhook URL, a response body, or any other potentially sensitive detail.
    """


# --- Payload contract --------------------------------------------------------


class N8nAgentReviewPayload(BaseModel):
    """One specialist's review, as sent to n8n."""

    model_config = ConfigDict(extra="forbid")

    role: str
    provider: str
    summary: str
    strengths: List[str] = Field(default_factory=list)
    concerns: List[str] = Field(default_factory=list)
    scores: ReviewScore


class N8nMetadataPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_name: str = APP_NAME
    sent_at: datetime
    schema_version: str = SCHEMA_VERSION


class N8nCampaignPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    product_name: str
    product_description: str
    target_audience: str
    campaign_goal: str
    tone: str
    channels: List[str]
    budget_context: Optional[str] = None
    constraints: Optional[str] = None


class N8nReviewPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    individual_agent_reviews: List[N8nAgentReviewPayload] = Field(default_factory=list)
    aggregate_scores: Optional[AggregateScores] = None
    overall_score: Optional[float] = None
    final_decision: Optional[str] = None
    final_recommendation: Optional[str] = None
    revision_instructions: Optional[str] = None
    revision_count: int = 0


class N8nHumanPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    human_decision: str
    human_feedback: Optional[str] = None


class N8nReviewDeliveryPayload(BaseModel):
    """The full, stable JSON contract POSTed to the n8n webhook.

    Recipient is carried in the payload (`recipient_email`), read from the
    app's own `REVIEW_DELIVERY_EMAIL` setting — this keeps the n8n workflow
    itself environment-agnostic (its Gmail node just reads `recipient_email`
    from the webhook body) rather than hardcoding an address in a node.
    """

    model_config = ConfigDict(extra="forbid")

    metadata: N8nMetadataPayload
    campaign: N8nCampaignPayload
    review: N8nReviewPayload
    human: N8nHumanPayload
    recipient_email: Optional[str] = None


def build_delivery_payload(
    *,
    brief: CampaignBrief,
    result: CampaignReviewResult,
    human_decision: str,
    human_feedback: Optional[str] = None,
    recipient_email: Optional[str] = None,
    sent_at: Optional[datetime] = None,
) -> N8nReviewDeliveryPayload:
    """Build the explicit outbound payload from already-computed, already
    human-approved domain objects.

    Pure — no I/O, no LLM calls, no mutation of `brief` or `result`. Every
    field is picked deliberately; nothing is dumped wholesale from the
    internal models. `human_decision`/`human_feedback` are passed as plain
    values (not the HilSessionState/HumanDecision types) so this module has
    no dependency on the UI layer.
    """
    agent_reviews = [
        N8nAgentReviewPayload(
            role=review.role.value,
            provider=review.provider,
            summary=review.summary,
            strengths=list(review.strengths),
            concerns=list(review.concerns),
            scores=review.scores,
        )
        for review in result.agent_reviews
    ]

    return N8nReviewDeliveryPayload(
        metadata=N8nMetadataPayload(sent_at=sent_at or datetime.now(timezone.utc)),
        campaign=N8nCampaignPayload(
            product_name=brief.product_name,
            product_description=brief.product_description,
            target_audience=brief.target_audience,
            campaign_goal=brief.campaign_goal,
            tone=brief.tone,
            channels=list(brief.channels),
            budget_context=brief.budget_context,
            constraints=brief.constraints,
        ),
        review=N8nReviewPayload(
            individual_agent_reviews=agent_reviews,
            aggregate_scores=result.aggregate_scores,
            overall_score=result.overall_score,
            final_decision=result.final_decision.value if result.final_decision else None,
            final_recommendation=result.final_recommendation,
            revision_instructions=result.revision_instructions,
            revision_count=result.revision_count,
        ),
        human=N8nHumanPayload(human_decision=human_decision, human_feedback=human_feedback),
        recipient_email=recipient_email,
    )


# --- HTTP delivery -----------------------------------------------------------


def send_approved_review(
    payload: N8nReviewDeliveryPayload,
    settings: Optional[Settings] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> None:
    """POST the payload to the configured N8N_WEBHOOK_URL.

    Exactly one HTTP request, ever, per call — no automatic retries. Raises
    N8nDeliveryError (a controlled, friendly failure) if:
    - N8N_WEBHOOK_URL isn't configured,
    - the request times out or a network error occurs, or
    - the response status isn't 2xx.

    Callers decide whether/when to call this again (e.g. a manual retry
    button in the UI) — this function never loops or re-sends on its own.
    """
    settings = settings or get_settings()
    webhook_url = settings.n8n_webhook_url
    if not webhook_url:
        raise N8nDeliveryError(
            "N8N_WEBHOOK_URL is not configured, so this review can't be sent."
        )

    try:
        response = httpx.post(
            webhook_url,
            json=payload.model_dump(mode="json"),
            timeout=timeout,
        )
    except httpx.TimeoutException as exc:
        raise N8nDeliveryError("Timed out contacting the n8n webhook.") from exc
    except httpx.RequestError as exc:
        raise N8nDeliveryError("Could not reach the n8n webhook.") from exc

    if not (200 <= response.status_code < 300):
        raise N8nDeliveryError(
            f"The n8n webhook responded with an error status ({response.status_code})."
        )
