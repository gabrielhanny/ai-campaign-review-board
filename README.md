# AI Campaign Review Board

A multi-agent, multi-model campaign review system where Gemini, OpenAI, and
Claude collaboratively review a campaign, while Python applies deterministic
scoring and Human-in-the-Loop controls final approval before n8n handles
Gmail delivery.

## Why This Project Exists

This is **not** a campaign generator or a chatbot. It's a review-and-decision
system: three independent LLM-backed reviewers (each from a different
provider) discuss and score a marketing campaign brief, a deterministic
Python policy — not an LLM — decides whether it's approved, a human makes
the final call, and an approved result is delivered downstream. The
interesting engineering surface is the orchestration, the multi-provider
agent design, the human-in-the-loop decision flow, and the cost/loop
safeguards — not the marketing copy itself.

## Architecture Overview

```
Campaign Brief
      |
AutoGen GroupChat (AG2 classic API)
      |
Gemini Marketing Strategist ─┐
OpenAI Brand & Copy Specialist ─┼── discuss together, GroupChatManager selects turns
Claude Creative Director ─┘
      |
Structured Reviews (per-agent JSON scores, one direct call each)
      |
Python Scoring / Decision Gate (deterministic, no LLM)
      |
Optional Controlled Revision (at most one automatic cycle)
      |
Human Approval (Gradio dashboard — Approve / Request Revision)
      |
n8n Webhook (downstream delivery only)
      |
Gmail
```

## Core Features

- Multi-agent — three independent reviewer agents with distinct roles
- Multi-model — a different LLM provider behind each agent, by design
- AG2 `GroupChat` for shared board discussion
- `GroupChatManager` for manager-driven speaker selection
- Structured, schema-validated reviews (Pydantic, not regex-scraped prose)
- Deterministic scoring aggregation and approval decision (pure Python)
- Human-in-the-Loop approval gate
- Bounded revision cycles (capped in code, not just by convention)
- Cost safeguards (low `max_round`, a cost-efficient orchestrator model, no
  automatic retries)
- Gradio review dashboard (not a chatbot UI)
- n8n → Gmail delivery for approved reviews
- Unit test suite with all external LLM/n8n/Gmail calls mocked

## Tech Stack

- Python
- AG2 / AutoGen classic API (`ag2==0.14.0`, imported as `autogen`)
- OpenAI API
- Google Gemini API
- Anthropic Claude API
- Pydantic / pydantic-settings
- Gradio
- httpx
- n8n
- Gmail (via n8n's Gmail node)
- pytest

## Agent Roles

| Role | Provider | Focus |
|---|---|---|
| Marketing Strategist | Google Gemini | Strategy, positioning, audience, channels, feasibility |
| Brand & Copy Specialist | OpenAI | Messaging, copy quality, CTA, brand consistency |
| Creative Director / Critical Reviewer | Anthropic Claude | Challenges assumptions, creativity, overall quality |
| GroupChatManager (orchestrator, not a reviewer) | OpenAI | Speaker selection only — deliberately a cost-efficient model, never scores the campaign |

Each agent's provider/model is centrally configured in
[app/config/settings.py](app/config/settings.py) and turned into an AG2
`llm_config` by [app/config/providers.py](app/config/providers.py) — swapping
a model is an env var change, not a code change.

## Decision Logic

The LLMs never decide approve/revise — only a deterministic Python policy
does, applied to already-validated structured scores
([app/models/review.py](app/models/review.py)):

```
APPROVED iff:
    overall_score >= 8.0
    AND
    every dimension (strategy, brand_fit, copy_quality, creativity, feasibility) >= 7.0

otherwise:
    NEEDS_REVISION
```

One weak dimension vetoes an otherwise-high overall score. This keeps the
approval gate legible, testable, and free of prompt-injection risk.

## Cost Controls

- `max_round` defaults to 5, hard-capped at an upper bound of 6
  ([app/workflows/board.py](app/workflows/board.py))
- Explicit termination marker (`FINAL RECOMMENDATION:`) lets the board end a
  discussion early instead of always spending the full round budget
- No automatic retries anywhere in the LLM call path
- At most **one** internal (automatic) revision cycle per review
  (`MAX_REVISION_COUNT = 1`)
- At most **one** additional human-requested revision per review flow
- The GroupChatManager uses a cost-efficient OpenAI model — it orchestrates
  turn-taking, it does not review the campaign
- "Send Approved Review" never re-runs any LLM — it only delivers an
  already-computed, already-approved result

## Human-in-the-Loop Flow

After a review completes, the Gradio dashboard shows the board's decision,
scores, and individual reviews, then waits for the human:

- **Approve** — records the decision; makes no further LLM calls.
- **Request Revision** — consumes the one allowed human-requested revision,
  folds any typed feedback into the brief's constraints, and re-runs the
  full review pipeline once. A second request is refused in code
  (`ensure_can_send`/`mark_revision_requested` raise `ValueError`) before
  it ever reaches an LLM.

Only after **Approve** does "Send Approved Review" become available.

## n8n Integration

- All AI orchestration stays in Python/AG2. n8n never orchestrates agents,
  scores, or decisions — it has no AI node in it at all.
- n8n is purely a downstream delivery layer: the app POSTs an explicit JSON
  payload (built in [app/integrations/n8n.py](app/integrations/n8n.py),
  never a raw model dump) to a webhook once a review is human-approved.
- Workflow: **Webhook → Build Email Content → Gmail**. A reference copy of
  the live-validated workflow JSON is kept at
  [n8n/ai-campaign-review-board-approved-review-email.json](n8n/ai-campaign-review-board-approved-review-email.json).
- The app works fully without n8n configured — `N8N_WEBHOOK_URL` unset just
  disables the send button gracefully.

## Environment Variables

Copy `.env.example` to `.env` and fill in real values (never commit `.env`):

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | Brand & Copy Specialist agent + GroupChatManager |
| `GOOGLE_API_KEY` | Marketing Strategist agent (Gemini) |
| `ANTHROPIC_API_KEY` | Creative Director agent (Claude) |
| `APP_ENV` | `development` \| `production` |
| `N8N_WEBHOOK_URL` | Production n8n webhook URL for approved-review delivery (optional) |
| `REVIEW_DELIVERY_EMAIL` | Recipient address carried in the delivery payload (optional) |

`.env.example` documents placeholders only — no real values are ever
committed.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS/Linux

pip install -r requirements.txt
copy .env.example .env      # then fill in real API keys
```

## Run

```bash
python main.py
```

Opens the Gradio dashboard locally (default `127.0.0.1:7860`). No LLM or
n8n call happens until you click **Start AI Review** in the UI.

## Testing

```bash
pytest
```

220 tests, all passing, with every OpenAI/Gemini/Anthropic/n8n/Gmail call
mocked or stubbed — the suite never spends real API credits. Separate,
clearly-labeled opt-in scripts exist for real connectivity checks and are
never run by pytest or app startup:

```bash
python -m app.agents.smoke_test all      # real 1-token-ish connectivity check per provider
python -m app.workflows.demo              # real GroupChat discussion (Phase 3 only)
python -m app.workflows.demo_review       # real full review + scoring + decision
```

Each prompts for interactive confirmation before spending anything.

## Project Structure

```
app/
  agents/
    roles.py        # role/provider/system-prompt specs for the 3 reviewers
    factory.py       # builds AG2 ConversableAgents from role specs
    smoke_test.py     # opt-in real-API connectivity check (not run by tests)
  config/
    settings.py       # env-driven Settings (pydantic-settings)
    providers.py       # Provider enum -> AG2 llm_config, provider quirks
  models/
    campaign.py        # CampaignBrief input schema
    review.py            # AgentReview/AggregateScores/decision policy
    board.py               # GroupChat conversation result schema
  workflows/
    board.py       # GroupChat + GroupChatManager orchestration
    review.py        # structured scoring, decision, one revision cycle
    demo.py             # opt-in manual GroupChat demo (real API calls)
    demo_review.py        # opt-in manual full-review demo (real API calls)
  ui/
    state.py       # HilSessionState + pure state transitions
    view_models.py    # domain objects -> Markdown (Gradio-free)
    handlers.py          # Gradio-free service layer for UI callbacks
    app.py                  # Gradio Blocks layout + event wiring
  integrations/
    n8n.py           # payload contract + HTTP delivery to n8n
n8n/
  ai-campaign-review-board-approved-review-email.json  # reference workflow export
docs/
  portfolio-notes.md  # interview talking points
  demo-guide.md         # live-demo script
tests/                  # pytest suite, one file per module above
main.py               # entry point: python main.py
requirements.txt
.env.example
```

## Current MVP Status

**Complete.** All seven planned phases are implemented: scaffolding and
schemas, the three provider agents, GroupChat/GroupChatManager orchestration,
structured scoring with a deterministic decision gate and bounded revisions,
the Gradio human-in-the-loop dashboard, a live-validated n8n → Gmail delivery
workflow, and this documentation/polish pass. 220 automated tests pass with
no real external calls.

## Future Improvements

Realistic next steps if this moved beyond a portfolio MVP — none of these
are implemented:

- Richer evaluation metrics (e.g. rubric weighting per campaign type)
- Observability (structured logging/tracing across the review pipeline)
- Persistent review history (currently in-memory per browser session only)
- A real deployment target (currently local-only via `python main.py`)
- Additional board roles (e.g. a Legal/Compliance reviewer)

## Notable Engineering Decisions

- **AG2 pinned to `0.14.0`** — AG2's `1.0.x` line removed
  `ConversableAgent`/`GroupChat`/`GroupChatManager` in favor of a different
  Agent/Task model. This project's orchestration design needs the classic
  API, so it's pinned deliberately and installs under the `autogen` import
  name.
- **Per-provider model defaults** (`gemini-3.6-flash`, `gpt-5-mini`,
  `claude-haiku-4-5`) were chosen for cost/availability and are overridable
  via `GEMINI_MODEL`/`OPENAI_MODEL`/`ANTHROPIC_MODEL` without touching code.
- **`gpt-5-mini` rejects an explicit `temperature`** — handled by a narrow
  prefix check in `app/config/providers.py`, not by special-casing an agent.
- **The decision gate is deterministic Python, not an LLM vote** — keeps the
  approve/revise boundary auditable, testable, and immune to prompt
  injection swaying the outcome.
