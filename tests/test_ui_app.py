"""Smoke test for app.ui.app.

Only verifies the Gradio Blocks graph builds without error — never calls
.launch(), so no server starts, no browser is needed, and no LLM calls are
made.
"""
from __future__ import annotations

import gradio as gr

from app.ui.app import build_app


def test_build_app_returns_a_blocks_instance():
    demo = build_app()
    assert isinstance(demo, gr.Blocks)
