"""Manual, explicit demo for running one real Phase 4 campaign review.

This module is NEVER imported or invoked automatically. Run it deliberately:

    python -m app.workflows.demo_review

WARNING — this makes REAL LLM calls and spends REAL API credits, and it
can spend up to double what the Phase 3 demo does: one GroupChat discussion
plus 3 structured-review calls per cycle, and — if the board's first
decision is NEEDS_REVISION — one full additional cycle:
  - Google Gemini   (Marketing Strategist: discussion + structured review)
  - OpenAI          (Brand & Copy Specialist: discussion + structured review)
  - Anthropic       (Creative Director: discussion + structured review)
  - OpenAI          (GroupChatManager speaker selection, once per round)
  ... all of the above again, once, only if a revision cycle is triggered.

Requires real API keys configured in .env. Prompts for interactive
confirmation before spending anything.
"""
from __future__ import annotations

import sys

from app.models.campaign import CampaignBrief
from app.models.review import FinalDecision
from app.workflows.board import DEFAULT_MAX_ROUND
from app.workflows.review import run_campaign_review

SAMPLE_BRIEF = CampaignBrief(
    product_name="TrailLight Running Shoes",
    product_description=(
        "A lightweight trail running shoe with a breathable upper and "
        "improved grip for uneven terrain."
    ),
    target_audience="Amateur trail runners aged 25-45 training for their first ultramarathon",
    campaign_goal="Drive pre-launch email sign-ups ahead of the fall release",
    tone="energetic and motivating",
    channels=["instagram", "email"],
    budget_context="Small paid social budget, mostly organic and influencer seeding",
    constraints="Must launch before the fall trail-running season starts",
)


def _print_result(result) -> None:
    print("\n" + "=" * 72)
    print("INDIVIDUAL AGENT REVIEWS")
    print("=" * 72)
    for review in result.agent_reviews:
        print(f"\n[{review.role.value}] ({review.provider})")
        print(f"  strategy={review.scores.strategy}  brand_fit={review.scores.brand_fit}  "
              f"copy_quality={review.scores.copy_quality}  creativity={review.scores.creativity}  "
              f"feasibility={review.scores.feasibility}  (avg={review.scores.average})")
        print(f"  summary: {review.summary}")
        if review.strengths:
            print(f"  strengths: {', '.join(review.strengths)}")
        if review.concerns:
            print(f"  concerns: {', '.join(review.concerns)}")

    print("\n" + "=" * 72)
    print("AGGREGATE SCORES")
    print("=" * 72)
    agg = result.aggregate_scores
    print(f"  strategy={agg.strategy}  brand_fit={agg.brand_fit}  copy_quality={agg.copy_quality}  "
          f"creativity={agg.creativity}  feasibility={agg.feasibility}")
    print(f"  overall_score = {result.overall_score}")

    print("\n" + "=" * 72)
    print("BOARD DECISION")
    print("=" * 72)
    print(f"  final_decision = {result.final_decision.value}")
    print(f"  revision_count = {result.revision_count}")
    print(f"  final_recommendation: {result.final_recommendation}")
    if result.final_decision == FinalDecision.NEEDS_REVISION:
        print(f"\n  revision_instructions:\n{result.revision_instructions}")


def main() -> int:
    print("=" * 72)
    print("WARNING: this makes REAL API calls and spends REAL credits.")
    print("One review cycle = 1 GroupChat discussion (Gemini/OpenAI/Anthropic")
    print("+ OpenAI speaker selection) + 3 structured-review calls.")
    print("If the board's decision is NEEDS_REVISION, ONE additional full")
    print("cycle runs automatically (this is the one allowed revision).")
    print("=" * 72)
    answer = input(
        f"Type 'yes' to run a real campaign review (max_round={DEFAULT_MAX_ROUND}): "
    )
    if answer.strip().lower() != "yes":
        print("Aborted — no API calls made.")
        return 0

    result = run_campaign_review(SAMPLE_BRIEF)
    _print_result(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
