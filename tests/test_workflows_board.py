"""Unit tests for app.workflows.board (Phase 3 GroupChat orchestration).

Agent/GroupChat/GroupChatManager *construction* never makes a network call,
so those tests use real objects. Anything that would actually run the
conversation (ConversableAgent.initiate_chat) is mocked — these tests never
call OpenAI, Gemini, Anthropic, or consume API credits.
"""
from __future__ import annotations

from unittest.mock import patch

import autogen
import pytest
from autogen.agentchat.chat import ChatResult

from app.agents.factory import build_agent
from app.agents.roles import ALL_ROLES
from app.config.settings import Settings
from app.models.board import BoardMessage
from app.models.campaign import CampaignBrief
from app.workflows import board as board_module
from app.workflows.board import (
    DEFAULT_MAX_ROUND,
    MAX_ROUND_UPPER_BOUND,
    TERMINATION_MARKER,
    _extract_final_text,
    _normalize_chat_history,
    build_group_chat,
    build_group_chat_manager,
    build_initial_task_message,
    run_review_board,
    validate_max_round,
)


def make_settings(**overrides) -> Settings:
    data = dict(
        openai_api_key="sk-test-openai",
        google_api_key="test-google-key",
        anthropic_api_key="test-anthropic-key",
    )
    data.update(overrides)
    return Settings(_env_file=None, **data)


def make_sample_brief(**overrides) -> CampaignBrief:
    data = dict(
        product_name="Acme Running Shoes",
        product_description="Lightweight trail running shoes for daily training.",
        target_audience="Amateur trail runners aged 25-45",
        campaign_goal="Drive pre-launch email sign-ups",
        tone="energetic and motivating",
        channels=["instagram", "email"],
    )
    data.update(overrides)
    return CampaignBrief(**data)


class TestValidateMaxRound:
    def test_default_is_five(self):
        assert DEFAULT_MAX_ROUND == 5

    def test_upper_bound_is_six(self):
        assert MAX_ROUND_UPPER_BOUND == 6

    @pytest.mark.parametrize("value", [1, 4, 5, 6])
    def test_accepts_values_in_range(self, value):
        assert validate_max_round(value) == value

    @pytest.mark.parametrize("value", [0, -1, 7, 100])
    def test_rejects_out_of_range_values(self, value):
        with pytest.raises(ValueError, match="max_round"):
            validate_max_round(value)

    def test_rejects_non_int(self):
        with pytest.raises(ValueError, match="max_round"):
            validate_max_round(4.5)

    def test_rejects_bool(self):
        with pytest.raises(ValueError, match="max_round"):
            validate_max_round(True)


class TestBuildGroupChat:
    def test_has_exactly_three_specialist_participants(self):
        settings = make_settings()
        agents = [build_agent(spec, settings) for spec in ALL_ROLES]
        group_chat = build_group_chat(agents, max_round=DEFAULT_MAX_ROUND)
        assert isinstance(group_chat, autogen.GroupChat)
        assert len(group_chat.agents) == 3
        assert {a.name for a in group_chat.agents} == {spec.role.value for spec in ALL_ROLES}

    def test_speaker_selection_is_manager_driven_auto(self):
        settings = make_settings()
        agents = [build_agent(spec, settings) for spec in ALL_ROLES]
        group_chat = build_group_chat(agents, max_round=DEFAULT_MAX_ROUND)
        assert group_chat.speaker_selection_method == "auto"

    def test_configured_max_round_is_applied(self):
        settings = make_settings()
        agents = [build_agent(spec, settings) for spec in ALL_ROLES]
        group_chat = build_group_chat(agents, max_round=3)
        assert group_chat.max_round == 3


class TestBuildGroupChatManager:
    def test_returns_group_chat_manager_wired_to_the_group_chat(self):
        settings = make_settings()
        agents = [build_agent(spec, settings) for spec in ALL_ROLES]
        group_chat = build_group_chat(agents, max_round=DEFAULT_MAX_ROUND)
        manager = build_group_chat_manager(group_chat, settings)
        assert isinstance(manager, autogen.GroupChatManager)
        assert manager.groupchat is group_chat

    def test_manager_uses_openai_configuration(self):
        settings = make_settings()
        agents = [build_agent(spec, settings) for spec in ALL_ROLES]
        group_chat = build_group_chat(agents, max_round=DEFAULT_MAX_ROUND)
        manager = build_group_chat_manager(group_chat, settings)
        entry = manager.llm_config.config_list[0]
        assert entry.model == settings.openai_model
        assert entry.api_type == "openai"

    def test_manager_has_explicit_termination_check_wired_up(self):
        settings = make_settings()
        agents = [build_agent(spec, settings) for spec in ALL_ROLES]
        group_chat = build_group_chat(agents, max_round=DEFAULT_MAX_ROUND)
        manager = build_group_chat_manager(group_chat, settings)
        assert manager._is_termination_msg is board_module._is_termination_message


class TestIsTerminationMessage:
    def test_detects_marker_case_insensitively(self):
        assert board_module._is_termination_message(
            {"content": f"{TERMINATION_MARKER.lower()}: ship it"}
        )

    def test_no_marker_is_not_termination(self):
        assert not board_module._is_termination_message({"content": "just discussing"})

    def test_non_string_content_is_not_termination(self):
        assert not board_module._is_termination_message({"content": None})
        assert not board_module._is_termination_message({})


class TestBuildInitialTaskMessage:
    def test_includes_brief_fields(self):
        brief = make_sample_brief()
        message = build_initial_task_message(brief)
        assert brief.product_name in message
        assert brief.product_description in message
        assert brief.target_audience in message
        assert brief.campaign_goal in message
        assert brief.tone in message
        assert "instagram" in message
        assert "email" in message

    def test_includes_optional_fields_when_present(self):
        brief = make_sample_brief(budget_context="Small budget", constraints="Launch by fall")
        message = build_initial_task_message(brief)
        assert "Small budget" in message
        assert "Launch by fall" in message

    def test_omits_optional_fields_when_absent(self):
        brief = make_sample_brief()
        message = build_initial_task_message(brief)
        assert "Budget context:" not in message
        assert "Constraints:" not in message

    def test_instructs_required_discussion_points(self):
        message = build_initial_task_message(make_sample_brief()).lower()
        for phrase in [
            "strategy",
            "positioning",
            "target audience",
            "messaging and copy",
            "weak assumptions",
            "risks",
            "practical improvements",
            "recommendation",
        ]:
            assert phrase in message

    def test_includes_termination_marker_instruction(self):
        message = build_initial_task_message(make_sample_brief())
        assert TERMINATION_MARKER in message


class TestNormalizeChatHistory:
    def test_extracts_name_role_content(self):
        raw = [
            {"content": "hello", "role": "user", "name": "marketing_strategist"},
            {"content": "hi back", "role": "assistant", "name": "brand_copy_specialist"},
        ]
        normalized = _normalize_chat_history(raw)
        assert normalized == [
            BoardMessage(name="marketing_strategist", role="user", content="hello"),
            BoardMessage(name="brand_copy_specialist", role="assistant", content="hi back"),
        ]

    def test_handles_missing_name_falls_back_to_role(self):
        normalized = _normalize_chat_history([{"content": "x", "role": "assistant"}])
        assert normalized[0].name == "assistant"

    def test_handles_none_content(self):
        raw = [{"content": None, "role": "assistant", "name": "creative_director"}]
        normalized = _normalize_chat_history(raw)
        assert normalized[0].content == ""


class TestExtractFinalText:
    def test_finds_termination_marker_message(self):
        messages = [
            BoardMessage(name="a", role="assistant", content="discussing..."),
            BoardMessage(name="b", role="assistant", content=f"{TERMINATION_MARKER}: ship it as-is"),
        ]
        assert _extract_final_text(messages) == f"{TERMINATION_MARKER}: ship it as-is"

    def test_falls_back_to_last_message_when_no_marker(self):
        messages = [
            BoardMessage(name="a", role="assistant", content="first"),
            BoardMessage(name="b", role="assistant", content="last"),
        ]
        assert _extract_final_text(messages) == "last"

    def test_returns_none_for_empty_conversation(self):
        assert _extract_final_text([]) is None


class TestRunReviewBoard:
    def test_builds_result_from_mocked_chat(self):
        settings = make_settings()
        brief = make_sample_brief()

        fake_history = [
            {"content": "Let's start.", "role": "user", "name": "marketing_strategist"},
            {"content": "Copy needs work.", "role": "assistant", "name": "brand_copy_specialist"},
            {
                "content": f"{TERMINATION_MARKER}: tighten the CTA and ship it.",
                "role": "assistant",
                "name": "creative_director",
            },
        ]
        fake_result = ChatResult(chat_history=fake_history, summary=fake_history[-1]["content"])

        with patch.object(
            autogen.ConversableAgent, "initiate_chat", return_value=fake_result
        ) as mocked:
            result = run_review_board(brief, max_round=3, settings=settings)

        mocked.assert_called_once()
        assert result.message_count == 3
        assert result.max_round == 3
        assert result.participating_agents == [spec.role.value for spec in ALL_ROLES]
        assert result.final_text == f"{TERMINATION_MARKER}: tighten the CTA and ship it."
        assert len(result.conversation_history) == 3

    def test_default_max_round_used_when_not_specified(self):
        settings = make_settings()
        fake_result = ChatResult(chat_history=[], summary="")
        with patch.object(autogen.ConversableAgent, "initiate_chat", return_value=fake_result):
            result = run_review_board(make_sample_brief(), settings=settings)
        assert result.max_round == DEFAULT_MAX_ROUND

    def test_invalid_max_round_raises_before_any_agent_is_built(self):
        settings = make_settings()
        with patch.object(autogen.ConversableAgent, "initiate_chat") as mocked:
            with pytest.raises(ValueError, match="max_round"):
                run_review_board(make_sample_brief(), max_round=99, settings=settings)
        mocked.assert_not_called()
