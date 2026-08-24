"""Input schema for the campaign brief submitted for review."""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class CampaignBrief(BaseModel):
    """The marketing campaign brief that the review board evaluates."""

    model_config = ConfigDict(extra="forbid")

    product_name: str = Field(..., min_length=1)
    product_description: str = Field(..., min_length=1)
    target_audience: str = Field(..., min_length=1)
    campaign_goal: str = Field(..., min_length=1)
    tone: str = Field(..., min_length=1)
    channels: List[str] = Field(..., min_length=1)
    budget_context: Optional[str] = None
    constraints: Optional[str] = None
