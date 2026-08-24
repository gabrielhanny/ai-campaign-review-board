# Demo Guide — AI Campaign Review Board

A short, practical script for a live 3–5 minute demo.

## 1. Start the App

```bash
python main.py
```

Opens the Gradio dashboard (default `http://127.0.0.1:7860`). Nothing is
called yet — no LLM or n8n request happens until you click **Start AI
Review**.

## 2. Example Campaign Brief

Paste these into the form:

| Field | Value |
|---|---|
| Product name | TrailLight Running Shoes |
| Product description | A lightweight trail running shoe with a breathable upper and improved grip for uneven terrain. |
| Target audience | Amateur trail runners aged 25-45 training for their first ultramarathon |
| Campaign goal | Drive pre-launch email sign-ups ahead of the fall release |
| Tone | energetic and motivating |
| Channels | instagram, email |
| Budget context (optional) | Small paid social budget, mostly organic and influencer seeding |
| Constraints (optional) | Must launch before the fall trail-running season starts |

(This is the same sample brief used in the repo's own opt-in manual demo
scripts, so it's a known-good input.)

## 3. What to Point Out While the Review Runs

- The **Board Status** panel updates per agent as reviews come in — call out
  that each row is a *different provider* (Gemini / OpenAI / Anthropic),
  not the same model three times.
- Mention this is a real GroupChat discussion happening first (Gemini,
  OpenAI, Anthropic agents talking to each other, an OpenAI-backed
  GroupChatManager choosing who speaks next), *then* each agent is asked
  individually for a structured JSON score — worth narrating that split if
  asked "how does the scoring work."

## 4. Where to Show Each Piece

- **Gemini output** — Marketing Strategist card: strategy/audience/channel
  framing.
- **OpenAI output** — Brand & Copy Specialist card: messaging/CTA/brand
  consistency framing.
- **Claude output** — Creative Director card: the most critical one — point
  out it's designed to challenge the other two, not just agree.
- **Aggregate scores** — the table averaging all three agents per
  dimension; this is what the decision policy actually reads.
- **Final decision** — APPROVED or NEEDS REVISION, and say the rule out
  loud: overall ≥ 8.0 *and* every dimension ≥ 7.0, decided by plain Python,
  not another LLM call.
- **Revision behavior** — if NEEDS_REVISION, point out
  `revision_count`/"Automatic board revision cycles used" and the specific
  revision instructions generated from the weak dimensions and reviewer
  concerns.
- **Human approval** — click **Approve** (or, to show the revision path
  once, click **Request Revision** with a short feedback note — see "what
  not to do" below for why not to do this more than once).
- **Send Approved Review** — only enabled after Approve; click it and show
  the confirmation panel flip to "Sent successfully."
- **Resulting Gmail delivery** — switch to the inbox for the configured
  `REVIEW_DELIVERY_EMAIL` and show the formatted email that arrived via the
  n8n workflow (Webhook → Build Email Content → Gmail).

## 5. What NOT to Do During a Live Demo

- **Don't repeatedly rerun the review unnecessarily** — each run spends
  real API credits across three providers; run it once, maybe twice
  (initial + one revision) and stop.
- **Avoid triggering multiple revision cycles** — the app only allows one
  automatic + one human-requested revision anyway, so a second revision
  request will be visibly refused; don't try to demo that as if it's a bug.
- **Avoid exposing `.env`** — don't open or screen-share the `.env` file;
  if asked about config, show `.env.example` instead (placeholders only).
- **Don't click Send Approved Review more than once per result** — it's
  guarded in code (won't re-send after a confirmed success), but there's no
  reason to spam a real inbox during a demo.

## 6. Approximate 3–5 Minute Narrative

1. **(30s)** Open the app, explain the premise: three different AI
   providers reviewing one campaign brief, human stays in control of the
   final call.
2. **(30s)** Paste in the sample brief, point at the cost-warning note, then
   click **Start AI Review**.
3. **(60–90s)** While it runs, narrate the architecture: GroupChat
   discussion first, then structured per-agent scoring, then a
   deterministic Python decision gate — not another LLM vote.
4. **(60s)** Walk through the results: individual agent cards, aggregate
   score table, the final decision and why (tie back to the ≥8.0/≥7.0
   rule).
5. **(30s)** Click **Approve**, then **Send Approved Review**; show the
   confirmation.
6. **(30s)** Switch to Gmail, show the delivered email, and close by
   pointing back at the n8n workflow diagram: n8n only formats and sends —
   it never made any decision in this pipeline.
