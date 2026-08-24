"""Result schema for one AG2 GroupChat review-board conversation (Phase 3).

Deliberately holds only normalized conversation data — no AG2 objects, no
llm_config, no API keys. Structured scoring/decision fields (scores,
FinalDecision, revision instructions) belong to CampaignReviewResult in
app/models/review.py (Phase 4), not here — Phase 3 is discussion only.
"""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class BoardMessage(BaseModel):
    """One normalized turn from the GroupChat conversation."""

    model_config = ConfigDict(extra="forbid")

    name: str
    role: str
    content: str


class BoardConversationResult(BaseModel):
    """The outcome of one run_review_board() GroupChat session."""

    model_config = ConfigDict(extra="forbid")

    conversation_history: List[BoardMessage] = Field(default_factory=list)
    participating_agents: List[str] = Field(default_factory=list)
    message_count: int = Field(..., ge=0)
    final_text: Optional[str] = None
    max_round: int = Field(..., ge=1)
