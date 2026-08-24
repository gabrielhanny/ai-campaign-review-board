"""Entry point for the AI Campaign Review Board application.

Launches the Gradio dashboard (Phase 5):

    python main.py

Building the app does not call any LLM or provider API — and even after
launch, no review runs until a user clicks "Start AI Review" in the UI.
"""
from __future__ import annotations

from app.ui.app import CUSTOM_CSS, build_app


def main() -> None:
    demo = build_app()
    # No share=True (no public tunnel by default) and no hardcoded
    # host/port — Gradio's own defaults (127.0.0.1:7860) are fine for a
    # local portfolio demo. css is passed here (not to gr.Blocks()) per
    # Gradio 6's launch-time CSS API.
    demo.launch(css=CUSTOM_CSS)


if __name__ == "__main__":
    main()
