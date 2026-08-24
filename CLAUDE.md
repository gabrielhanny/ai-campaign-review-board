# AI Campaign Review Board

## Project Goal

Build a portfolio-ready multi-agent, multi-model AI application using AutoGen.

This project is **NOT** primarily a campaign generator. It is an AI review board where multiple specialized AI agents, each backed by a different LLM provider, collaboratively review, critique, refine, and make decisions about a marketing campaign brief. The interesting engineering surface is the orchestration, the multi-provider agent design, and the human-in-the-loop decision flow — not campaign copywriting.

## Core Architecture

- Python
- AutoGen / AG2-compatible multi-agent architecture
- Gradio UI
- OpenAI API
- Google Gemini API
- Anthropic Claude API
- Optional lightweight n8n integration via webhook, for sending approved final results to Gmail

## AI Agents

1. **Marketing Strategist** — Google Gemini
   Reviews campaign strategy, positioning, audience, channels, and KPIs.

2. **Brand & Copy Specialist** — OpenAI
   Reviews messaging, copy quality, CTA, brand consistency, and communication effectiveness.

3. **Creative Director / Critical Reviewer** — Anthropic Claude
   Challenges assumptions, identifies weaknesses, evaluates overall campaign quality, and provides critical feedback.

Each agent uses a different LLM provider intentionally — this is the multi-model portfolio angle. Provider/model choice per agent should stay easy to swap in configuration.

## Orchestration

- Use AutoGen `GroupChat` for collaboration between agents.
- Use `GroupChatManager` to orchestrate conversation flow.
- `GroupChatManager` should use a cost-efficient OpenAI model (it is an orchestrator, not a reviewer — do not use a premium model here).
- Keep conversation rounds intentionally low: approximately 4–6 maximum, to control token/API cost.
- Include explicit termination conditions to prevent uncontrolled agent loops.

## Human-in-the-Loop

- The user must be able to review the board's recommendation.
- The user can **Approve** or **Request Revision**.
- Request Revision may trigger **one** controlled additional review cycle — not an open-ended loop.
- Avoid unlimited revision loops under all circumstances; cap revision cycles explicitly in code.

## UI

- Use Gradio.
- Build a professional review-dashboard experience, not merely a chatbot interface.
- Show: campaign brief input, agent roles/status, review results, scores, final decision, and human approval controls.

## Decision System

- Agents evaluate campaign quality using structured criteria, not free-form prose alone.
- Include useful scoring: strategy, brand fit, copy quality, creativity, and overall recommendation.
- Keep the scoring system understandable and portfolio/demo friendly — legible at a glance, not a research-grade rubric.
- Prefer structured outputs (e.g. JSON-schema-constrained responses) where practical, so scores and verdicts can be parsed reliably rather than regex-scraped from prose.

## n8n Integration

- AutoGen owns **all** AI orchestration. n8n must **not** orchestrate the agents.
- n8n is only an optional downstream automation layer.
- Approved results may be sent to an n8n webhook, which can deliver them through Gmail.
- Treat this as an optional, decoupled integration — the app must work fully without n8n configured.

## Engineering Principles

- Keep this an MVP, but portfolio-ready.
- Prefer clear modular architecture over unnecessary complexity.
- Avoid over-engineering.
- Do **not** add authentication, vector databases, RAG, analytics platforms, or unnecessary infrastructure in the MVP.
- Separate concerns across: agents, configuration, workflows/orchestration, UI, models/schemas, and integrations.
- Store secrets only in environment variables. Never hardcode API keys.
- Provide `.env.example` but never modify or expose actual secrets.
- Add useful error handling for external LLM providers (timeouts, rate limits, malformed responses).
- Make provider/model configuration easy to change (e.g. central config, not scattered literals).
- Keep token/API cost in mind throughout implementation — this is a stated design constraint, not an afterthought.
- Add tests for important non-LLM business/orchestration logic where practical (e.g. revision-cycle capping, scoring aggregation, termination conditions).
- Avoid tests that unnecessarily consume real API credits — mock/stub LLM calls in tests.

## Development Workflow

- Work incrementally in phases (see below). Do not implement the entire application unless explicitly asked.
- Before major architectural changes, explain the proposed change first.
- After each phase, summarize files created/changed and how to test them.
- Do not silently introduce major dependencies — call out any new dependency before adding it.
- Prefer simple, readable Python suitable for explaining out loud in a technical interview. Clarity over cleverness.

## Phases

1. **Phase 1** — Project scaffold, dependencies, environment/configuration, schemas.
2. **Phase 2** — Three provider-specific agents and basic connectivity.
3. **Phase 3** — AutoGen `GroupChat` + `GroupChatManager` orchestration.
4. **Phase 4** — Structured review/scoring and controlled revision logic.
5. **Phase 5** — Gradio review dashboard + human-in-the-loop.
6. **Phase 6** — Optional n8n webhook → Gmail integration.
7. **Phase 7** — Tests, documentation, polish, and portfolio/demo preparation.

Currently: **Phases 1–7 are complete.** The application is a portfolio-ready MVP: scaffolding/config/schemas, the three provider agents, GroupChat/GroupChatManager orchestration, structured scoring with a deterministic decision gate and one controlled revision cycle, the Gradio HIL dashboard, a live-validated n8n workflow for Gmail delivery, and final polish/documentation/tests are all in place. Treat further work as incremental changes to a finished MVP, not new phases — confirm scope with the user before adding anything beyond polish/bug fixes.
