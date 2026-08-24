"""AG2 GroupChat orchestration for the campaign review board (Phase 3).

Wires together the three Phase 2 agents (app.agents) into one shared
`autogen.GroupChat`, managed by an `autogen.GroupChatManager`. Reuses the
existing agent factory and provider config as-is — no provider setup or
role definitions are duplicated here.

Scope: this module runs a *discussion*, not a decision. No scoring, voting,
approval thresholds, revision workflow, human-in-the-loop, UI, or n8n — see
CLAUDE.md's phase roadmap for where those land.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import autogen

from app.agents.factory import build_agent
from app.agents.roles import ALL_ROLES
from app.config.providers import Provider, build_llm_config
from app.config.settings import Settings, get_settings
from app.models.board import BoardConversationResult, BoardMessage
from app.models.campaign import CampaignBrief

# --- Cost safeguards -------------------------------------------------------
#
# A GroupChat round is not free: each round is (at minimum) one speaker turn
# plus one manager speaker-selection call. Left unbounded, a discussion that
# doesn't naturally converge would keep spending API credits indefinitely.
MIN_MAX_ROUND = 1
DEFAULT_MAX_ROUND = 5
MAX_ROUND_UPPER_BOUND = 6

# Agents are instructed (see build_initial_task_message) to post a message
# starting with this marker once the board has converged. The
# GroupChatManager treats that as an explicit termination condition, so a
# discussion that reaches consensus early doesn't run out the clock on
# max_round for no reason.
TERMINATION_MARKER = "FINAL RECOMMENDATION"


def validate_max_round(max_round: int) -> int:
    """Reject an out-of-range max_round rather than silently clamping it.

    A silent clamp would let a caller believe they configured N rounds when
    they actually got fewer (or more) — an explicit error is safer than a
    surprising cost difference.
    """
    if not isinstance(max_round, int) or isinstance(max_round, bool):
        raise ValueError(f"max_round must be an int, got {type(max_round).__name__}")
    if max_round < MIN_MAX_ROUND or max_round > MAX_ROUND_UPPER_BOUND:
        raise ValueError(
            f"max_round must be between {MIN_MAX_ROUND} and {MAX_ROUND_UPPER_BOUND} "
            f"(got {max_round})"
        )
    return max_round


def build_initial_task_message(brief: CampaignBrief) -> str:
    """Turn a CampaignBrief into the board's opening discussion prompt."""
    lines = [
        "A marketing campaign brief is ready for board review.",
        "",
        f"Product: {brief.product_name}",
        f"Description: {brief.product_description}",
        f"Target audience: {brief.target_audience}",
        f"Campaign goal: {brief.campaign_goal}",
        f"Tone: {brief.tone}",
        f"Channels: {', '.join(brief.channels)}",
    ]
    if brief.budget_context:
        lines.append(f"Budget context: {brief.budget_context}")
    if brief.constraints:
        lines.append(f"Constraints: {brief.constraints}")

    lines += [
        "",
        "As a board, discuss this brief together:",
        "- Evaluate the campaign strategy.",
        "- Evaluate positioning and target audience fit.",
        "- Evaluate messaging and copy.",
        "- Challenge any weak assumptions.",
        "- Identify concrete risks.",
        "- Propose practical improvements.",
        "- Converge toward a single, concise recommendation.",
        "",
        f'Once the board agrees, one of you should post a message starting '
        f'with "{TERMINATION_MARKER}:" followed by that shared recommendation '
        f"in a few sentences. That message ends the review.",
    ]
    return "\n".join(lines)


def _is_termination_message(message: Dict[str, Any]) -> bool:
    content = message.get("content")
    if not isinstance(content, str):
        return False
    return TERMINATION_MARKER in content.upper()


def build_group_chat(
    agents: List[autogen.ConversableAgent], max_round: int
) -> autogen.GroupChat:
    """Build the shared GroupChat for the three specialist agents.

    speaker_selection_method="auto" (AG2's default) is set explicitly here
    because it's the piece that makes selection "manager-driven": the
    GroupChatManager uses its own llm_config to decide who speaks next after
    every turn, rather than a fixed round-robin order.
    """
    return autogen.GroupChat(
        agents=agents,
        messages=[],
        max_round=max_round,
        speaker_selection_method="auto",
    )


def build_group_chat_manager(
    group_chat: autogen.GroupChat, settings: Optional[Settings] = None
) -> autogen.GroupChatManager:
    """Build the GroupChatManager, backed by the cost-efficient OpenAI config.

    Reuses app.config.providers.build_llm_config exactly as the Brand & Copy
    Specialist agent does — no separate manager-specific provider setup.
    That config is also what AG2 uses internally to run "auto" speaker
    selection (see AG2's GroupChat._create_internal_agents: it falls back to
    `selector.llm_config`, i.e. the manager's own config).
    """
    settings = settings or get_settings()
    llm_config = build_llm_config(Provider.OPENAI, settings)
    return autogen.GroupChatManager(
        groupchat=group_chat,
        name="board_chat_manager",
        llm_config=llm_config,
        is_termination_msg=_is_termination_message,
    )


def _normalize_chat_history(raw_history: List[Dict[str, Any]]) -> List[BoardMessage]:
    """Convert AG2's raw message dicts into BoardMessage objects.

    Keeps only name/role/content — never passes through llm_config, cost
    data, or anything else AG2 might attach to a message.
    """
    normalized: List[BoardMessage] = []
    for entry in raw_history:
        content = entry.get("content")
        if not isinstance(content, str):
            content = "" if content is None else str(content)
        normalized.append(
            BoardMessage(
                name=entry.get("name") or entry.get("role") or "unknown",
                role=entry.get("role") or "assistant",
                content=content,
            )
        )
    return normalized


def _extract_final_text(messages: List[BoardMessage]) -> Optional[str]:
    """Find the board's converged recommendation, if one was posted.

    Falls back to the last message in the conversation, then to None for an
    empty conversation.
    """
    for message in reversed(messages):
        if TERMINATION_MARKER in message.content.upper():
            return message.content
    if messages:
        return messages[-1].content
    return None


def run_review_board(
    campaign_brief: CampaignBrief,
    max_round: int = DEFAULT_MAX_ROUND,
    settings: Optional[Settings] = None,
) -> BoardConversationResult:
    """Run one AG2 GroupChat review of a campaign brief.

    The three specialist agents (Marketing Strategist / Google Gemini,
    Brand & Copy Specialist / OpenAI, Creative Director / Anthropic) discuss
    the brief in a single shared conversation. After every turn, the
    GroupChatManager (OpenAI-backed) decides who speaks next. The
    conversation ends when a board member posts a message starting with
    "FINAL RECOMMENDATION:", or after `max_round` rounds — whichever comes
    first.

    Makes real LLM calls: one per specialist per turn, plus one OpenAI call
    per manager speaker-selection decision. Not covered by the automated
    test suite (see app/workflows/demo.py for the opt-in manual demo).
    """
    max_round = validate_max_round(max_round)
    settings = settings or get_settings()

    agents = [build_agent(spec, settings) for spec in ALL_ROLES]
    group_chat = build_group_chat(agents, max_round)
    manager = build_group_chat_manager(group_chat, settings)

    initial_message = build_initial_task_message(campaign_brief)
    chat_result = agents[0].initiate_chat(
        manager,
        message=initial_message,
        clear_history=True,
    )

    conversation_history = _normalize_chat_history(chat_result.chat_history)

    return BoardConversationResult(
        conversation_history=conversation_history,
        participating_agents=[spec.role.value for spec in ALL_ROLES],
        message_count=len(conversation_history),
        final_text=_extract_final_text(conversation_history),
        max_round=max_round,
    )
