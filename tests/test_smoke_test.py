"""Unit tests for app.agents.smoke_test's pass/fail logic.

build_agent is fully mocked here — these tests never construct a real
provider client and never touch the network. Verifies run_smoke_test()
reports success/failure correctly; does not exercise main()/argparse.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.agents.roles import MARKETING_STRATEGIST
from app.agents.smoke_test import run_smoke_test


class TestRunSmokeTest:
    def test_success_returns_true(self):
        fake_agent = MagicMock()
        fake_agent.generate_reply.return_value = "OK"

        with patch("app.agents.smoke_test.build_agent", return_value=fake_agent):
            assert run_smoke_test(MARKETING_STRATEGIST) is True

    def test_dict_reply_shape_is_handled(self):
        fake_agent = MagicMock()
        fake_agent.generate_reply.return_value = {"content": "OK", "role": "assistant"}

        with patch("app.agents.smoke_test.build_agent", return_value=fake_agent):
            assert run_smoke_test(MARKETING_STRATEGIST) is True

    def test_provider_error_returns_false_and_does_not_raise(self):
        with patch(
            "app.agents.smoke_test.build_agent",
            side_effect=ValueError("GOOGLE_API_KEY is not set"),
        ):
            assert run_smoke_test(MARKETING_STRATEGIST) is False

    def test_generate_reply_exception_returns_false(self):
        fake_agent = MagicMock()
        fake_agent.generate_reply.side_effect = RuntimeError("connection reset")

        with patch("app.agents.smoke_test.build_agent", return_value=fake_agent):
            assert run_smoke_test(MARKETING_STRATEGIST) is False
