"""Orchestration for the campaign review board.

board.py: agents discuss a CampaignBrief via GroupChat / GroupChatManager.
review.py: structured per-agent scoring, a deterministic approval decision,
and one controlled revision cycle built on top of that discussion.
Human-in-the-loop lives in app.ui; downstream delivery in app.integrations.n8n.
"""
from app.workflows.board import (
    DEFAULT_MAX_ROUND,
    MAX_ROUND_UPPER_BOUND,
    run_review_board,
    validate_max_round,
)
from app.workflows.review import (
    MAX_REVISION_COUNT,
    StructuredReviewError,
    collect_structured_reviews,
    parse_structured_review,
    run_campaign_review,
)

__all__ = [
    "DEFAULT_MAX_ROUND",
    "MAX_ROUND_UPPER_BOUND",
    "run_review_board",
    "validate_max_round",
    "MAX_REVISION_COUNT",
    "StructuredReviewError",
    "collect_structured_reviews",
    "parse_structured_review",
    "run_campaign_review",
]
