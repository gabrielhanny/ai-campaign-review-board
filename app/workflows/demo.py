"""Manual, explicit demo for running one real AG2 GroupChat board review.

This module is NEVER imported or invoked automatically. Run it deliberately:

    python -m app.workflows.demo

WARNING — this makes REAL LLM calls and spends REAL API credits across all
three providers, plus OpenAI a second time for the GroupChatManager:
  - Google Gemini   (Marketing Strategist)
  - OpenAI          (Brand & Copy Specialist)
  - Anthropic       (Creative Director)
  - OpenAI          (GroupChatManager speaker selection, once per round)

Requires real API keys configured in .env. Prompts for interactive
confirmation before spending anything.
"""
from __future__ import annotations

import sys

from app.models.campaign import CampaignBrief
from app.workflows.board import DEFAULT_MAX_ROUND, run_review_board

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


def main() -> int:
    print("=" * 72)
    print("WARNING: this makes REAL API calls and spends REAL credits on:")
    print("  - Google Gemini   (Marketing Strategist)")
    print("  - OpenAI          (Brand & Copy Specialist)")
    print("  - Anthropic       (Creative Director)")
    print("  - OpenAI          (GroupChatManager speaker selection)")
    print("=" * 72)
    answer = input(
        f"Type 'yes' to run a real board review (max_round={DEFAULT_MAX_ROUND}): "
    )
    if answer.strip().lower() != "yes":
        print("Aborted — no API calls made.")
        return 0

    result = run_review_board(SAMPLE_BRIEF)

    print(f"\nParticipating agents: {', '.join(result.participating_agents)}")
    print(f"Messages exchanged: {result.message_count}")
    print(f"Configured max_round: {result.max_round}\n")
    for message in result.conversation_history:
        print(f"[{message.name}] {message.content}\n")

    if result.final_text:
        print("--- Final text ---")
        print(result.final_text)

    return 0


if __name__ == "__main__":
    sys.exit(main())
