---
title: HR SME RAG Assistant
emoji: 📚
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
---

# HR Policy RAG Assistant

A Retrieval-Augmented Generation assistant that answers questions about HR
policies for small and medium-sized enterprises using **only** the documents
in its own knowledge base. The main source is the public
[GIZ / Jordan Ministry of Labour HR Manual for SMEs (2019)](https://www.giz.de/)
provided in `Book/`; small companion documents demonstrate the other file
formats. No private or confidential data is used.

## Live demo

**Streamlit Cloud:** https://hr-sme-rag-assistant-bzajyiblyxrga5fmutkdn3.streamlit.app/

(On first use, press **Load sample documents** or ask a question to index the
bundled files; the first run downloads the embedding model.)

## The pipeline

| Requirement | Implementation |
| --- | --- |
| **4 file types** | `rag/loaders.py` has one loader each for PDF (`.pdf`), Word (`.docx`), text (`.txt` / `.md`) and CSV (`.csv`). Samples for all four are in `sample_documents/`. |
| **Load with provenance** | Every loaded record keeps `source` (original file name) and `location` (page, row, line or paragraph number). |
| **Chunk + Embed** | `rag/chunking.py` makes ~900-character chunks (minimum ~540) with a 120-character overlap, preferring sentence boundaries. `rag/embeddings.py` embeds with `sentence-transformers/all-MiniLM-L6-v2`. |
| **ChromaDB** | `rag/vectordb.py` writes to a persistent collection (`data/chroma`, overridable with `CHROMA_PERSIST_DIR`). Each chunk carries text, vector and metadata. A SHA-256 fingerprint of the raw file is stored with every chunk, so re-uploading the same file is skipped; deterministic chunk IDs make duplicates impossible. |
| **Retrieval** | `rag/retrieval.py` takes the top 4 chunks by cosine similarity. If no chunk reaches the `MIN_SIMILARITY` threshold (0.30), the assistant says it couldn't find the answer in the documents. |
| **System prompt** | `rag/llm.py` instructs the LLM to use only the retrieved context, cite `file + page/row`, stay short (1-4 sentences), and say "I don't know" if the answer is absent. |
| **Banned words** | `rag/safety.py` checks both the question and the generated answer against `banned_words.txt`; a match replaces the output with a polite refusal. The question is screened *before* any retrieval or LLM call. |
| **Gradio app** | `app.py` provides upload, **Ingest** button, knowledge-base table, chat box and a retrieved-chunks panel with similarity scores. |

## Run locally

```bash
python -m pip install -r requirements.txt
python scripts/create_samples.py        # regenerate the sample files (optional)
python app.py                            # Gradio UI at http://localhost:7860
python -m streamlit run streamlit_app.py # Streamlit UI at http://localhost:8501
```

The Gradio UI ingests the sample documents automatically on first launch. The
Streamlit UI renders immediately and indexes them when you press **Load sample
documents** or ask your first question - this keeps a cold cloud start from
showing a blank page while the embedding model downloads. Upload your own files
and press **Ingest** to add them.

### LLM API key (not stored in the repo)

The LLM call uses Groq by default; Gemini is also supported. Set one of these
environment variables locally, and the matching **Secret** in the Space:

| Variable | Secret name in the Space | Example model |
| --- | --- | --- |
| `GROQ_API_KEY` | `GROQ_API_KEY` | `llama-3.1-8b-instant` |
| `GEMINI_API_KEY` | `GEMINI_API_KEY` | `gemini-2.0-flash` |

`LLM_PROVIDER=gemini` switches the preferred provider. Without a key the app
runs in a clearly labelled offline extractive mode so the UI can still be
tested; deploying with a Secret gives fully generated, cited answers.

Example questions:

- How many days of annual leave does an employee get?
- What is the maximum length of the probationary period?
- How is overtime on a public holiday paid?
- Where are the fire extinguishers and first-aid kits?
- What is the penalty for paying below the minimum wage?
- What is the password for the HR portal?  *(blocked by the banned-word check)*

## Deploy to Hugging Face Spaces

1. Create a free Space with the **Gradio** SDK.
2. Upload `app.py`, `rag/`, `sample_documents/`, `requirements.txt`,
   `banned_words.txt` and this `README.md` (this file's YAML front matter sets
   `sdk: gradio` and `app_file: app.py`).
3. In **Space settings → Repository secrets**, add `GROQ_API_KEY` (or
   `GEMINI_API_KEY`). Never paste a key into a file or a notebook cell.
4. The Space builds, installs `requirements.txt`, and starts `app.py` on port
   7860. The first visit ingests the bundled samples and downloads the
   embedding model.

Alternatively, with `HF_TOKEN` and `GROQ_API_KEY` set in your environment, run
`python scripts/deploy_space.py` to create the Space, upload the code and store
the LLM key as a Space Secret in one step.

The live deployment URL is recorded in `link.txt`.

## Deploy to Streamlit Community Cloud

`streamlit_app.py` is the Streamlit entry point. It uses the same `rag/`
pipeline as the Gradio app, so both UIs behave identically.

1. Push this repository to GitHub and create a Streamlit Cloud app from it.
2. In **App settings → Main file path**, set **`streamlit_app.py`**.
   Do **not** use `app.py` there: `app.py` calls `demo.launch()` and tries to
   start a second web server, which fails inside Streamlit's runner with an
   `OSError` at `app.py` line 124.
3. In **App secrets**, add `GROQ_API_KEY` (or `GEMINI_API_KEY`).
   `streamlit_app.py` copies Secrets into environment variables before the
   pipeline is imported, so no key is written into the code or repository.
4. Deploy. The page renders immediately; click **Load sample documents** (or
   ask a question) to index the bundled samples. The first indexing downloads
   the embedding model and may take a few minutes on the free tier.

For Gemini, set `GEMINI_API_KEY` as a Secret and add `LLM_PROVIDER = "gemini"`
as another Secret (or Space variable on Hugging Face).

Troubleshooting: if an older deployment still points at `app.py`, that file now
detects Streamlit's runtime and imports `streamlit_app` instead of calling
`demo.launch()`, so the previous `OSError` in `gradio/http_server.py` cannot
occur. A fresh deploy will pick `streamlit_app.py` automatically.

## Project structure

```
RagModel/
├── app.py                      # Gradio UI / HF Space entry point
├── streamlit_app.py            # Streamlit Community Cloud entry point
├── banned_words.txt            # screened against question and answer
├── requirements.txt
├── README.md                   # this file (also HF Space metadata)
├── link.txt                    # live deployment URL
├── screenshot.png              # UI screenshot
├── rag/
│   ├── config.py               # paths, model, thresholds (no secrets)
│   ├── loaders.py              # 4 loaders with source + page/row metadata
│   ├── chunking.py             # 900-char chunks, 120-char overlap, file hash
│   ├── embeddings.py           # all-MiniLM-L6-v2
│   ├── vectordb.py             # persistent ChromaDB + deduplication
│   ├── retrieval.py            # top-k + similarity gate
│   ├── llm.py                  # system prompt, Groq/Gemini, offline fallback
│   ├── safety.py               # banned-word screening
│   └── pipeline.py             # orchestration for the UI
├── scripts/
│   ├── create_samples.py       # regenerate DOCX / MD / TXT / CSV samples
│   ├── smoke_test.py           # end-to-end local checks
│   ├── deploy_space.py         # optional HF Space deployment helper
│   ├── capture_screenshot.py   # UI screenshot helper
│   ├── make_submission_zip.py  # build the LMS archive
│   └── prepare_submission.py   # build the LMS-ready submission/ folder
└── sample_documents/
    ├── giz2019_en_hr-manual-small-and-medium-sized-enterprises.pdf
    ├── hr_onboarding_guide.docx
    ├── hr_policies_faq.md
    ├── hr_helpdesk_notes.txt
    └── leave_entitlements.csv
```

## Notes

- The knowledge base is scoped to the uploaded documents: retrieved context is
  the only thing sent to the LLM as evidence.
- Embeddings and ChromaDB data are created under `data/` and are ignored by git.
- All sample content is either public (the GIZ manual) or fictional (the
  companion files). Do not upload private documents to a public deployment.
