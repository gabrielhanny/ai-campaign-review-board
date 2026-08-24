"""Gradio Blocks construction for the AI Campaign Review Board dashboard.

Deliberately thin: layout and event wiring only. All business logic lives
in app.ui.handlers / app.ui.state / app.ui.view_models (Gradio-free) and
app.workflows.* / app.integrations.n8n — this file's only job is to render
those and translate their plain-Python return values into gr.update(...)
calls.

Visual design note: card/section styling is done with a small amount of
Gradio-compatible CSS (`CUSTOM_CSS` below — passed to `.launch(css=...)` by
main.py, per Gradio 6's API) plus `elem_classes` on existing components —
no new frontend framework, no new Gradio component types beyond what was
already here. Per-agent and revision detail collapse via plain HTML
`<details>` inside the existing Markdown outputs (see app.ui.view_models)
rather than extra `gr.Accordion` components, so the output wiring below —
and every handler in app.ui.handlers — is unchanged from before this pass.
"""
from __future__ import annotations

import gradio as gr

from app.ui.handlers import approve_review, request_revision, send_review, start_review
from app.ui.state import new_session_state
from app.ui.view_models import (
    render_board_status,
    render_hil_panel,
    render_result_panel,
    render_send_panel,
)

COST_WARNING = (
    "⚠️ **Starting a review makes real, paid calls to Google Gemini, "
    "OpenAI, and Anthropic** — and may automatically run a second round if "
    "the board's own policy requests a revision. Nothing runs until you "
    "click **Start AI Review**."
)

SEND_NOTE = (
    "Sending never re-runs any AI review — it only delivers the "
    "already-approved result via n8n → Gmail."
)

CUSTOM_CSS = """
.acrb-header h1 { margin-bottom: 0.15em; }
.acrb-subtitle { margin-top: 0; opacity: 0.75; }
.acrb-badges { font-size: 0.85em; opacity: 0.7; letter-spacing: 0.02em; margin-top: -0.4em; }
.acrb-card {
    border: 1px solid var(--border-color-primary);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 12px;
    background: var(--background-fill-secondary);
}
.acrb-card > *:first-child { margin-top: 0; }
.acrb-card > *:last-child { margin-bottom: 0; }
.acrb-note { font-size: 0.85em; opacity: 0.75; }
.acrb-btn-approve { background: #16a34a !important; border-color: #16a34a !important; color: #fff !important; }
.acrb-btn-revision { border-color: #d97706 !important; color: #d97706 !important; }
.acrb-btn-send { background: #2563eb !important; border-color: #2563eb !important; color: #fff !important; }
.acrb-card details { margin: 6px 0; }
.acrb-card details summary { cursor: pointer; font-weight: 600; }
.acrb-card details[open] summary { margin-bottom: 8px; }
.acrb-card table { font-size: 0.95em; }
"""


def _to_component_updates(handler_result):
    """Adapt a Gradio-free handler's plain-Python return tuple into the
    gr.update(...) calls Gradio expects for the three toggleable buttons.

    This is the one place gr.update leaks into the UI layer — handlers.py
    itself never imports gradio.
    """
    (
        state,
        error_banner,
        board_status,
        result_panel,
        hil_panel,
        send_panel,
        approve_enabled,
        revision_enabled,
        send_enabled,
    ) = handler_result
    return (
        state,
        error_banner,
        board_status,
        result_panel,
        hil_panel,
        send_panel,
        gr.update(interactive=approve_enabled),
        gr.update(interactive=revision_enabled),
        gr.update(interactive=send_enabled),
    )


def _on_start_review(*form_values):
    return _to_component_updates(start_review(*form_values))


def _on_approve(state):
    return _to_component_updates(approve_review(state))


def _on_request_revision(state, feedback):
    return _to_component_updates(request_revision(state, feedback))


def _on_send_review(state):
    return _to_component_updates(send_review(state))


def build_app() -> gr.Blocks:
    initial_state = new_session_state()

    with gr.Blocks(title="AI Campaign Review Board") as demo:
        state = gr.State(initial_state)

        with gr.Column(elem_classes=["acrb-header"]):
            gr.Markdown("# AI Campaign Review Board")
            gr.Markdown(
                "Multi-model campaign review powered by Gemini, OpenAI, and Claude.",
                elem_classes=["acrb-subtitle"],
            )
            gr.Markdown("Gemini · OpenAI · Claude", elem_classes=["acrb-badges"])

        with gr.Row():
            with gr.Column(scale=1):
                with gr.Column(elem_classes=["acrb-card"]):
                    gr.Markdown("## Campaign Brief")
                    product_name = gr.Textbox(label="Product name")
                    product_description = gr.Textbox(label="Product description", lines=3)
                    target_audience = gr.Textbox(label="Target audience")
                    campaign_goal = gr.Textbox(label="Campaign goal")
                    tone = gr.Textbox(label="Tone")
                    channels = gr.Textbox(
                        label="Channels (comma-separated)", placeholder="instagram, email"
                    )
                    budget_context = gr.Textbox(label="Budget context (optional)")
                    constraints = gr.Textbox(label="Constraints (optional)")

                    gr.Markdown(
                        "This review uses multiple LLM providers.", elem_classes=["acrb-note"]
                    )
                    gr.Markdown(COST_WARNING)
                    start_btn = gr.Button("🚀 Start AI Review", variant="primary")

            with gr.Column(scale=1):
                error_banner = gr.Markdown("")
                board_status = gr.Markdown(
                    render_board_status(initial_state), elem_classes=["acrb-card"]
                )
                result_panel = gr.Markdown(
                    render_result_panel(initial_state), elem_classes=["acrb-card"]
                )

                with gr.Column(elem_classes=["acrb-card"]):
                    gr.Markdown("## Human Review")
                    hil_panel = gr.Markdown(render_hil_panel(initial_state))
                    human_feedback = gr.Textbox(
                        label="Feedback for a revision request (optional)",
                        placeholder="Only used if you click Request Revision.",
                        lines=2,
                    )
                    with gr.Row():
                        approve_btn = gr.Button(
                            "✅ Approve",
                            interactive=False,
                            variant="primary",
                            elem_classes=["acrb-btn-approve"],
                        )
                        revision_btn = gr.Button(
                            "🔁 Request Revision",
                            interactive=False,
                            variant="secondary",
                            elem_classes=["acrb-btn-revision"],
                        )

                with gr.Column(elem_classes=["acrb-card"]):
                    gr.Markdown("## Send to n8n (Gmail delivery)")
                    send_panel = gr.Markdown(render_send_panel(initial_state))
                    gr.Markdown(SEND_NOTE, elem_classes=["acrb-note"])
                    send_btn = gr.Button(
                        "📤 Send Approved Review",
                        interactive=False,
                        variant="primary",
                        elem_classes=["acrb-btn-send"],
                    )

        outputs = [
            state,
            error_banner,
            board_status,
            result_panel,
            hil_panel,
            send_panel,
            approve_btn,
            revision_btn,
            send_btn,
        ]

        start_btn.click(
            fn=_on_start_review,
            inputs=[
                product_name,
                product_description,
                target_audience,
                campaign_goal,
                tone,
                channels,
                budget_context,
                constraints,
            ],
            outputs=outputs,
        )

        approve_btn.click(fn=_on_approve, inputs=[state], outputs=outputs)

        revision_btn.click(
            fn=_on_request_revision, inputs=[state, human_feedback], outputs=outputs
        )

        send_btn.click(fn=_on_send_review, inputs=[state], outputs=outputs)

    return demo
