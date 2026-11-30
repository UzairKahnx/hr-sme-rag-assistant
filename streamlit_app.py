"""Streamlit Community Cloud entry point for the HR SME RAG assistant.

Uses the exact same pipeline as app.py (Gradio). Set the Streamlit Cloud app's
main file to ``streamlit_app.py`` - do NOT point it at app.py, which starts a
Gradio HTTP server and fails inside Streamlit's runner.

API keys are read from Streamlit Secrets and copied into environment variables
before the pipeline is imported; no key is written into the code or repo.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

# --- Secrets -> environment (must happen before importing rag.config) -------
for _key in (
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "LLM_PROVIDER",
    "GROQ_MODEL",
    "GEMINI_MODEL",
):
    try:
        if _key in st.secrets and not os.getenv(_key):
            os.environ[_key] = str(st.secrets[_key])
    except Exception:
        pass  # no secrets configured locally - offline mode will be used

from rag import pipeline, vectordb  # noqa: E402
from rag.config import UPLOAD_DIR  # noqa: E402

KB_COLUMNS = ["Source file", "Type", "Pages / rows / sections", "Chunks"]
RETRIEVED_COLUMNS = ["#", "Source file", "Location", "Similarity", "Chunk text"]
EXAMPLES = [
    "How many days of annual leave does an employee get?",
    "What is the maximum length of the probationary period?",
    "How is overtime on a public holiday paid?",
    "Where are the fire extinguishers and first-aid kits?",
]

def show_table(data: pd.DataFrame) -> None:
    """Use the modern `width` argument where available, fall back gracefully."""
    try:
        st.dataframe(data, hide_index=True, width="stretch")
    except TypeError:  # Streamlit < 1.52
        st.dataframe(data, hide_index=True, use_container_width=True)


st.set_page_config(page_title="HR Policy RAG Assistant", page_icon="📚", layout="wide")
st.title("HR Policy RAG Assistant")
st.markdown(
    "Answers come **only** from the documents in the knowledge base below and "
    "cite their source. Supported uploads: PDF, DOCX, TXT/MD and CSV."
)

def load_samples() -> None:
    """Index the bundled samples without blocking the first UI render."""
    with st.spinner(
        "Indexing sample documents - the first run downloads the embedding "
        "model and can take a few minutes..."
    ):
        table, status = pipeline.bootstrap_status()
    st.session_state.kb_table = table
    st.session_state.kb_status = re.sub(r"<[^>]+>", "", status)
    st.session_state.bootstrapped = True


if "messages" not in st.session_state:
    # Do not ingest on import: on a cold cloud start that blocks the script for
    # minutes (model download + embeddings) and the page looks black.
    st.session_state.messages = []
    st.session_state.retrieved = []
    st.session_state.kb_table = []
    st.session_state.kb_status = (
        "Sample documents are bundled but not indexed yet. Press **Load sample "
        "documents** or ask a question to index them on first use."
    )
    st.session_state.bootstrapped = False

left, right = st.columns([1, 2], gap="large")

with left:
    st.subheader("1. Knowledge base")
    if st.button("Load sample documents", use_container_width=True):
        load_samples()
        st.rerun()
    uploads = st.file_uploader(
        "Upload documents (PDF / DOCX / TXT / MD / CSV)",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
    )
    if st.button("Ingest", type="primary", use_container_width=True):
        if not uploads:
            st.warning("Choose at least one file first.")
        else:
            paths = []
            for upload in uploads:
                destination = UPLOAD_DIR / Path(upload.name).name
                destination.write_bytes(upload.getbuffer())
                paths.append(str(destination))
            status, st.session_state.kb_table = pipeline.ingest_uploaded(paths)
            st.session_state.kb_status = re.sub(r"<[^>]+>", "", status)
            st.rerun()

    st.caption(st.session_state.kb_status)
    st.markdown("**What's in the knowledge base**")
    show_table(pd.DataFrame(st.session_state.kb_table, columns=KB_COLUMNS))

with right:
    st.subheader("2. Ask a question")
    st.caption("Try: " + " · ".join(f"`{question}`" for question in EXAMPLES[:2]))

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question about the HR documents")
    if question:
        if not st.session_state.bootstrapped and not st.session_state.kb_table:
            load_samples()
        history, hits, status = pipeline.respond(question, st.session_state.messages)
        st.session_state.messages = history
        st.session_state.retrieved = hits
        st.session_state.chat_status = re.sub(r"<[^>]+>", "", status)
        st.rerun()

    if "chat_status" in st.session_state:
        st.caption(st.session_state.chat_status)

    with st.expander("Retrieved chunks (top-k, similarity >= 0.30)", expanded=True):
        show_table(pd.DataFrame(st.session_state.retrieved, columns=RETRIEVED_COLUMNS))

st.markdown(
    "---\n"
    "Questions and answers are screened against `banned_words.txt`. "
    "The LLM API key is stored in Streamlit Secrets, never in the code."
)
