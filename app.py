"""Entry point dispatcher: Streamlit Cloud safe, Gradio when run directly.

Streamlit Community Cloud executes this file as its main script.  Starting a
Gradio server there raises ``OSError`` inside Streamlit's runner, so we detect
that environment and import the Streamlit UI instead.

- `python app.py` / Hugging Face Space  -> Gradio UI on port 7860.
- `streamlit run app.py` (any cloud)   -> Streamlit UI, no second HTTP server.
"""

from __future__ import annotations

import sys
from pathlib import Path

_in_streamlit = "streamlit" in sys.modules or (
    bool(sys.argv) and Path(sys.argv[0]).name.lower().startswith("streamlit")
)

if _in_streamlit:
    # Module-level code in streamlit_app.py renders the Streamlit interface.
    import streamlit_app  # noqa: F401
else:
    import gradio as gr

    from gradio_app import demo

    if __name__ == "__main__":
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            theme=gr.themes.Soft(),
            show_error=True,
        )
