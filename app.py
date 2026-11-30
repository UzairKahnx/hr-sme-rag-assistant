"""Compatibility entry point for Streamlit Cloud.

Some deployments still have ``app.py`` configured as the main file. Running
``streamlit_app.py`` in this module's own context renders the exact same UI
without duplicating code or starting any extra server.
"""

from pathlib import Path

_source = Path(__file__).with_name("streamlit_app.py").read_text(encoding="utf-8")
exec(compile(_source, "streamlit_app.py", "exec"))
