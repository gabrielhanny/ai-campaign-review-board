# Portfolio / Interview Notes — AI Campaign Review Board

Talking points for explaining this project verbally in an interview. Written
to be said out loud, not read as a spec.

## 1. 30-Second Pitch

"I built a multi-agent review board for marketing campaigns. Three AI
agents — each backed by a different LLM provider, Gemini, OpenAI, and
Claude — independently review a campaign brief and discuss it together
through AutoGen's GroupChat. But the approve/revise decision itself is made
by a deterministic Python policy, not an LLM vote. A human then approves or
requests one revision, and once approved, an n8n workflow delivers the
result by email. It's less about generating marketing copy and more about
the orchestration: multi-provider agent design, structured output
validation, bounded cost/loop controls, and a clean human-in-the-loop gate."

## 2. Problem Solved

Campaign review is usually either a single model rubber-stamping its own
output, or a fully manual human process. This project explores a middle
ground: multiple independent AI perspectives (strategy, brand/copy,
creative-critical) feeding into one auditable, deterministic decision, with
a human still holding final authority before anything leaves the system.

## 3. Why AutoGen/AG2 Was Chosen

AutoGen (AG2) gives a ready-made multi-agent conversation primitive
(`GroupChat` + `GroupChatManager`) instead of hand-rolling turn-taking and
message routing. It also has first-class support for wiring different
model providers into different agents, which was the whole point of the
project — I didn't want three OpenAI agents with different prompts, I
wanted genuinely different models weighing in.

One real wrinkle worth mentioning: AG2 shipped a 1.0.x rewrite that removed
the classic `ConversableAgent`/`GroupChat`/`GroupChatManager` API entirely.
I hit that during setup, diagnosed it by inspecting the installed package,
and made a deliberate call to pin to `ag2==0.14.0` (the last release with
the classic API) rather than redesign around the new Agent/Task model. Good
example of reading library source instead of guessing when the behavior
didn't match the docs.

## 4. Why Three Different LLM Providers

Two reasons. First, it's the actual portfolio angle — provider-agnostic
multi-model orchestration is a more interesting engineering problem than
three copies of the same model with different prompts. Second, it's a
reasonable design principle in its own right: independent models are less
likely to share the same blind spots than three prompts run through one
model, which matters if you actually want board members to disagree with
each other sometimes.

## 5. Why GroupChatManager Is Useful

It's the piece that decides who speaks next after each turn, using its own
LLM call — so the conversation isn't a fixed round-robin. I deliberately
gave it a cheap OpenAI model rather than a premium one, because it's doing
speaker selection, not campaign evaluation — there's no reason to spend
premium-model tokens on "whose turn is it."

## 6. Why Final Approval Is Deterministic Python, Not LLM-Only

Because I don't want the approval boundary to be whatever an LLM felt like
that run. The three agents produce structured, schema-validated scores
(Pydantic, `extra="forbid"`, 1–10 bounded ints) — and a plain Python
function decides APPROVED vs NEEDS_REVISION from those numbers:
overall ≥ 8.0 **and** every dimension ≥ 7.0. That's testable with plain unit
tests, has no prompt-injection surface, and is something I can point to and
say "this is exactly why it approved or didn't," which an LLM's free-form
judgment can't reliably give you.

## 7. How Human-in-the-Loop Works

After a review completes, the Gradio dashboard shows scores, individual
agent reviews, and the board's decision, then waits. The human can
**Approve** (no further LLM calls, just a state change) or **Request
Revision** once — that consumes a one-time allowance, folds any typed
feedback into the brief, and re-runs the whole pipeline. A second revision
request is refused in code before it ever reaches an LLM call, not just
disabled in the UI.

## 8. How Cost/Loop Safeguards Work

Several independent layers, not one: `max_round` defaults to 5 and is
hard-capped at 6 in code (an out-of-range value raises, it doesn't silently
clamp); the board can terminate early via an explicit marker message so a
converged discussion doesn't burn its full round budget; the automatic
revision cycle inside `run_campaign_review()` is capped at exactly one; the
human-requested revision is capped at exactly one more, independently
tracked; and nothing in the LLM call path retries automatically. Worst case
for one review flow is bounded and known in advance, not open-ended.

## 9. Why n8n Is Downstream Only

Because mixing two orchestration systems is a bug generator, not a feature.
All AI decision-making lives in Python/AG2; n8n's workflow has zero AI nodes
in it — it's Webhook → build the email content → Gmail send, full stop. It
only ever receives an already-approved, already-decided JSON payload. That
boundary also means the app works completely without n8n configured at
all — it just disables the send button.

## 10. Key Engineering Tradeoffs

- **Explicit payload contract vs. convenience**: `app/integrations/n8n.py`
  never dumps the internal `CampaignReviewResult` model straight into the
  outbound JSON — every field is hand-picked into its own payload models.
  More boilerplate, but an internal model change can never silently change
  what an external system receives.
- **No automatic retries anywhere** — a failed LLM call, a failed n8n
  delivery, both surface as an explicit error the user can act on rather
  than a hidden retry loop that could quietly multiply API spend.
- **In-memory session state, no database** — deliberately excluded for
  this MVP scope; the tradeoff is no review history across sessions.
- **One revision cycle, twice (once automatic, once human-requested)**
  rather than an open-ended negotiation loop — bounded cost over
  theoretically-better convergence.

## 11. What I Would Improve for Production

- Add observability/tracing across the review pipeline (right now, errors
  are logged but there's no structured tracing of a review's full path).
- Persist review history somewhere durable instead of per-browser-session
  state, so past reviews are auditable later.
- Add retry-with-backoff for transient provider errors (rate limits,
  timeouts) — currently a deliberate zero-retry policy for cost
  predictability, which is right for a demo but would need revisiting for
  real production traffic.
- Real deployment target + auth, both explicitly out of scope for this MVP.

## 12. Typical Interviewer Questions + Concise Answers

**"Why not just use one model for all three reviewers?"**
Because the interesting problem — and the more realistic one for a
multi-vendor production system — is orchestrating genuinely different
models with different strengths and failure modes, not prompting one model
three ways.

**"How do you know the LLM's structured output is trustworthy?"**
I don't trust it blindly — every reply is parsed and validated against a
strict Pydantic schema (`extra="forbid"`, bounded score ranges). A reply
that doesn't parse or validate raises a controlled `StructuredReviewError`
rather than being silently coerced into something that looks plausible.

**"What stops this from looping forever or blowing up API costs?"**
Layered caps: bounded `max_round`, one automatic revision, one
human-requested revision, zero automatic retries — see the cost-controls
answer above.

**"Why Gradio instead of a custom frontend?"**
It gets a real dashboard (not just a chat box) — form inputs, status
panels, scores, approval buttons — built and running fast, which fits an
MVP/portfolio scope better than hand-rolling a frontend for a project
that's really about the orchestration underneath it.

**"What was the hardest bug?"**
Diagnosing the AG2 1.0.x API removal — the installed package didn't match
what the docs/CLAUDE.md assumed, so I had to inspect the actual installed
source to figure out what was available, then make and document a pinning
decision rather than redesign around it.

**"How would this change for a real production system?"**
Add persistence and observability, reconsider the zero-retry policy under
real traffic, and add authentication/deployment — all deliberately excluded
from this MVP scope per the project's own engineering principles.
