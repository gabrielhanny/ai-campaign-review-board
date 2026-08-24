"""Explicit, opt-in connectivity smoke tests for each LLM provider.

Each test sends one short prompt through the real provider and expects a
short reply — enough to confirm the API key and model name are valid.

This module is NEVER imported or invoked automatically (not by app startup,
not by the test suite). Run it deliberately:

    python -m app.agents.smoke_test openai
    python -m app.agents.smoke_test gemini
    python -m app.agents.smoke_test anthropic
    python -m app.agents.smoke_test all

It costs a small number of real API tokens per provider tested. Never
prints API keys or full llm_config dicts — only pass/fail and error type.
"""
from __future__ import annotations

import argparse
import sys

from app.agents.factory import build_agent
from app.agents.roles import AgentRoleSpec, BRAND_COPY_SPECIALIST, CREATIVE_DIRECTOR, MARKETING_STRATEGIST
from app.config.settings import get_settings

SMOKE_TEST_PROMPT = "Reply with exactly one word: OK."

PROVIDER_ROLE_SPECS = {
    "openai": BRAND_COPY_SPECIALIST,
    "gemini": MARKETING_STRATEGIST,
    "anthropic": CREATIVE_DIRECTOR,
}


def run_smoke_test(role_spec: AgentRoleSpec) -> bool:
    """Send one minimal request through the given role's provider.

    Returns True on success, False on failure. Never raises — a failure is
    reported so a caller can check every provider in one pass, not have the
    run aborted by the first one that's misconfigured.
    """
    settings = get_settings()
    try:
        agent = build_agent(role_spec, settings)
        reply = agent.generate_reply(
            messages=[{"role": "user", "content": SMOKE_TEST_PROMPT}]
        )
        reply_text = reply if isinstance(reply, str) else (reply or {}).get("content", "")
        print(f"[PASS] {role_spec.display_name} ({role_spec.provider.value}): received a reply ({len(reply_text)} chars)")
        return True
    except Exception as exc:  # noqa: BLE001 - smoke test reports, never crashes
        print(f"[FAIL] {role_spec.display_name} ({role_spec.provider.value}): {type(exc).__name__}: {exc}")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run one-shot LLM provider connectivity smoke tests. Costs real API tokens."
    )
    parser.add_argument(
        "provider",
        choices=[*PROVIDER_ROLE_SPECS.keys(), "all"],
        help="Which provider to test.",
    )
    args = parser.parse_args()

    targets = (
        list(PROVIDER_ROLE_SPECS.values())
        if args.provider == "all"
        else [PROVIDER_ROLE_SPECS[args.provider]]
    )
    results = [run_smoke_test(spec) for spec in targets]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
