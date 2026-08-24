"""Pure formatting: domain objects -> Markdown strings for the Gradio UI.

No `import gradio` here — these are plain string-building functions over
app.models / app.ui.state objects, fully unit-testable without launching a
UI or a browser. app/ui/app.py renders these strings into gr.Markdown
components.

Design note (UI polish pass): the full CampaignReviewResult always keeps
every field (all agent strengths/concerns, the complete revision_instructions
text, the complete final_recommendation text) — nothing is dropped from the
domain model. This module only decides what's *visible by default*: a
concise summary up top, with secondary detail folded into
`<details><summary>...</summary>...</details>` blocks. Plain HTML5
`<details>` (not a Gradio widget) is used deliberately so the collapsible
sections live inside the same single Markdown string this module already
returns — no change to the Gradio component wiring in app.py/handlers.py.
"""
from __future__ import annotations

import re
from typing import Dict, List

from app.agents.roles import ALL_ROLES
from app.models.review import (
    APPROVAL_MIN_DIMENSION_SCORE,
    APPROVAL_OVERALL_SCORE_THRESHOLD,
    AgentReview,
    CampaignReviewResult,
    FinalDecision,
    ReviewerRole,
)
from app.ui.state import HilSessionState, HumanDecision, SendStatus

ROLE_DISPLAY_NAMES: Dict[ReviewerRole, str] = {spec.role: spec.display_name for spec in ALL_ROLES}

PROVIDER_SHORT_NAMES: Dict[str, str] = {
    "google-gemini": "Gemini",
    "openai": "OpenAI",
    "anthropic": "Claude",
}

_DIMENSION_LABELS = (
    ("strategy", "Strategy"),
    ("brand_fit", "Brand Fit"),
    ("copy_quality", "Copy Quality"),
    ("creativity", "Creativity"),
    ("feasibility", "Feasibility"),
)

# How much of each list is visible by default — the rest stays in the
# CampaignReviewResult object untouched, just not rendered inline.
MAX_VISIBLE_STRENGTHS = 3
MAX_VISIBLE_CONCERNS = 3
MAX_PRIORITY_FIXES = 4
RECOMMENDATION_MAX_SENTENCES = 5

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_FINAL_RECOMMENDATION_PREFIX = re.compile(r"^\s*FINAL RECOMMENDATION:?\s*", re.IGNORECASE)


def _clean_recommendation_text(text: str) -> str:
    """Strip the board's own termination marker (see app.workflows.board.
    TERMINATION_MARKER) so it never leaks into the UI as visible text."""
    return _FINAL_RECOMMENDATION_PREFIX.sub("", text.strip()).strip()


def _concise_sentences(text: str, max_sentences: int) -> str:
    """First `max_sentences` sentences of `text`, marker-stripped.

    A cheap, LLM-free way to bound how much of a free-form board
    recommendation is shown by default — see README "Notable Engineering
    Decisions" for why this is a view-model concern, not a prompt change.
    """
    cleaned = _clean_recommendation_text(text)
    if not cleaned:
        return ""
    sentences = [s for s in _SENTENCE_BOUNDARY.split(cleaned) if s]
    return " ".join(sentences[:max_sentences]).strip()


def _score_bar(score: float, max_score: float = 10.0, width: int = 10) -> str:
    """A compact text-based progress bar for one score, e.g. '▓▓▓▓▓▓▓░░░'."""
    filled = max(0, min(width, round((score / max_score) * width)))
    return "▓" * filled + "░" * (width - filled)


def _dedup_round_robin(agent_reviews: List[AgentReview], attr: str, max_items: int) -> List[str]:
    """Pick up to `max_items` case-insensitively unique strings from each
    review's `attr` list (e.g. "strengths"/"concerns"), cycling across
    agents one at a time so no single reviewer crowds out the others."""
    lists = [list(getattr(review, attr)) for review in agent_reviews]
    pointers = [0] * len(lists)
    seen: set = set()
    picked: List[str] = []

    progressed = True
    while len(picked) < max_items and progressed:
        progressed = False
        for i, items in enumerate(lists):
            if len(picked) >= max_items:
                break
            while pointers[i] < len(items):
                candidate = items[pointers[i]]
                pointers[i] += 1
                key = candidate.strip().lower()
                if key and key not in seen:
                    seen.add(key)
                    picked.append(candidate)
                    progressed = True
                    break
    return picked


def _priority_fixes(result: CampaignReviewResult) -> List[str]:
    """A short, structured "what to fix" list derived directly from the
    already-computed aggregate scores (weak dimensions, then the overall
    gap, then top reviewer concerns) — not a re-parse of
    `result.revision_instructions`' prose. That full text is still shown
    verbatim in the "View Full Revision Guidance" details block."""
    fixes: List[str] = []
    agg = result.aggregate_scores
    if agg is not None:
        for dim, label in _DIMENSION_LABELS:
            score = getattr(agg, dim)
            if score < APPROVAL_MIN_DIMENSION_SCORE:
                fixes.append(
                    f"Raise **{label}** above {APPROVAL_MIN_DIMENSION_SCORE} (currently {score})."
                )
    if result.overall_score is not None and result.overall_score < APPROVAL_OVERALL_SCORE_THRESHOLD:
        fixes.append(
            f"Lift the overall score above {APPROVAL_OVERALL_SCORE_THRESHOLD} "
            f"(currently {result.overall_score})."
        )
    if len(fixes) < MAX_PRIORITY_FIXES:
        remaining = MAX_PRIORITY_FIXES - len(fixes)
        fixes.extend(_dedup_round_robin(result.agent_reviews, "concerns", remaining))
    return fixes[:MAX_PRIORITY_FIXES]


def _score_line(review: AgentReview) -> str:
    s = review.scores
    return (
        f"strategy {s.strategy} · brand_fit {s.brand_fit} · copy_quality {s.copy_quality} · "
        f"creativity {s.creativity} · feasibility {s.feasibility}  (avg {s.average}/10)"
    )


def render_board_status(state: HilSessionState) -> str:
    """One line per agent: idle before a review, or a quick score summary
    after one completes."""
    lines = ["### Board Status", ""]
    reviews_by_role = (
        {review.role: review for review in state.result.agent_reviews} if state.result else {}
    )
    for spec in ALL_ROLES:
        label = f"**{spec.display_name}** ({spec.provider.value})"
        review = reviews_by_role.get(spec.role)
        if review is None:
            lines.append(f"- {label} — _awaiting review_")
        else:
            lines.append(f"- {label} — reviewed, avg score {review.scores.average}/10")
    return "\n".join(lines)


def _render_decision_card(result: CampaignReviewResult) -> str:
    if result.final_decision == FinalDecision.APPROVED:
        lines = ["## ✅ APPROVED"]
    elif result.final_decision == FinalDecision.NEEDS_REVISION:
        lines = ["## 🔁 NEEDS REVISION"]
    else:
        lines = ["## Board Decision: _undetermined_"]

    if result.overall_score is not None:
        lines.append(f"**Overall Score:** {result.overall_score} / 10")
    lines.append(f"**Automatic board revision cycles used:** {result.revision_count} / 1")
    return "\n\n".join(lines)


def _render_score_grid(result: CampaignReviewResult) -> str:
    if result.aggregate_scores is None:
        return ""
    agg = result.aggregate_scores
    header = "| " + " | ".join(label for _, label in _DIMENSION_LABELS) + " |"
    divider = "|" + "|".join(["---"] * len(_DIMENSION_LABELS)) + "|"
    row = (
        "| "
        + " | ".join(
            f"**{getattr(agg, dim)}**<br>{_score_bar(getattr(agg, dim))}"
            for dim, _ in _DIMENSION_LABELS
        )
        + " |"
    )
    return "### Dimension Scores\n\n" + "\n".join([header, divider, row])


def _render_key_findings(result: CampaignReviewResult) -> str:
    strengths = _dedup_round_robin(result.agent_reviews, "strengths", MAX_VISIBLE_STRENGTHS)
    concerns = _dedup_round_robin(result.agent_reviews, "concerns", MAX_VISIBLE_CONCERNS)
    if not strengths and not concerns:
        return ""

    lines = ["### Key Findings", ""]
    if strengths:
        lines.append("**Top Strengths**")
        lines.append("")
        lines.extend(f"- {item}" for item in strengths)
        lines.append("")
    if concerns:
        lines.append("**Main Concerns**")
        lines.append("")
        lines.extend(f"- {item}" for item in concerns)
        lines.append("")
    return "\n".join(lines).rstrip()


def _render_recommendation_section(result: CampaignReviewResult) -> str:
    lines = ["### Recommendation", ""]

    if result.final_decision == FinalDecision.NEEDS_REVISION:
        lines.append("🔁 **Revision Required**")
        lines.append("")
        fixes = _priority_fixes(result)
        if fixes:
            lines.append("**Priority fixes:**")
            lines.append("")
            lines.extend(f"{i}. {fix}" for i, fix in enumerate(fixes, start=1))
            lines.append("")
        if result.revision_instructions:
            lines.append(
                "<details>\n<summary>▶ View Full Revision Guidance</summary>\n\n"
                f"{result.revision_instructions}\n\n</details>"
            )
        return "\n".join(lines).rstrip()

    if result.final_recommendation:
        concise = _concise_sentences(result.final_recommendation, RECOMMENDATION_MAX_SENTENCES)
        if concise:
            lines.append(f"> {concise}")
            cleaned_full = _clean_recommendation_text(result.final_recommendation)
            if concise != cleaned_full:
                lines.append("")
                lines.append(
                    "<details>\n<summary>▶ View Full Recommendation</summary>\n\n"
                    f"{result.final_recommendation}\n\n</details>"
                )
            return "\n".join(lines).rstrip()

    return ""


def _render_agent_accordions(result: CampaignReviewResult) -> str:
    if not result.agent_reviews:
        return ""
    reviews_by_role = {review.role: review for review in result.agent_reviews}

    blocks = ["### Agent Reviews", ""]
    for spec in ALL_ROLES:
        review = reviews_by_role.get(spec.role)
        if review is None:
            continue

        provider_label = PROVIDER_SHORT_NAMES.get(review.provider, review.provider)
        summary_line = f"▶ {provider_label} — {spec.display_name} (avg {review.scores.average}/10)"

        # Unlike the board-level "Key Findings" section (capped at
        # MAX_VISIBLE_*, aggregated across all three agents), this
        # accordion IS the secondary/detailed view for this one agent —
        # so it shows that agent's complete strengths/concerns lists,
        # nothing trimmed.
        body_lines = [f"_{review.summary}_", "", _score_line(review)]
        if review.strengths:
            body_lines.append("")
            body_lines.append("**Strengths:** " + "; ".join(review.strengths))
        if review.concerns:
            body_lines.append("")
            body_lines.append("**Concerns:** " + "; ".join(review.concerns))

        blocks.append(
            "<details>\n<summary>"
            + summary_line
            + "</summary>\n\n"
            + "\n".join(body_lines)
            + "\n\n</details>"
        )
        blocks.append("")
    return "\n".join(blocks).rstrip()


def render_result_panel(state: HilSessionState) -> str:
    """The main review readout, concise by default: decision, overall
    score, compact dimension scores, top strengths/concerns, a short
    recommendation, and per-agent detail folded into <details> accordions.

    Every field on `state.result` is still read from in full where it
    matters (revision_instructions, complete strengths/concerns lists,
    the full final_recommendation) — see the per-section helpers above for
    exactly what's summarized vs. kept behind a "View Full ..." toggle.
    """
    result = state.result
    if result is None:
        return "_No review yet. Fill in the campaign brief and click **Start AI Review**._"

    sections = [
        _render_decision_card(result),
        _render_score_grid(result),
        _render_key_findings(result),
        _render_recommendation_section(result),
        _render_agent_accordions(result),
    ]
    return "\n\n---\n\n".join(section for section in sections if section)


def render_hil_panel(state: HilSessionState) -> str:
    """Status line for the human-in-the-loop controls."""
    if state.result is None:
        return ""

    if state.human_decision == HumanDecision.APPROVED:
        return "✅ **You approved this review.** No further changes will be made."

    if state.human_decision == HumanDecision.REVISION_REQUESTED:
        feedback_note = f" Your feedback: _{state.human_feedback}_" if state.human_feedback else ""
        return (
            "🔁 **You requested a revision.**" + feedback_note + " "
            "The one allowed human-requested revision has been used — "
            "you can still Approve this new result."
        )

    if state.can_request_revision:
        return "Awaiting your decision — **Approve** or **Request Revision**."
    return "Awaiting your decision — **Approve** this result (revision already used)."


def render_send_panel(state: HilSessionState) -> str:
    """Status line for the 'Send Approved Review' control (Phase 6).

    Empty before approval — sending is only ever relevant once
    human_decision == APPROVED, so there's nothing to show before then.
    """
    if state.result is None or state.human_decision != HumanDecision.APPROVED:
        return ""

    if state.send_status == SendStatus.SENT:
        return "✅ **Sent successfully.** The approved review has been delivered via n8n."

    if state.send_status == SendStatus.FAILED:
        reason = state.send_error or "Unknown error."
        return f"❌ **Failed to send:** {reason} You can retry."

    return "📤 Ready to send. Click **Send Approved Review** to deliver it via n8n → Gmail."
