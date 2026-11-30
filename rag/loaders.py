"""One loader per supported file type.

Every loader returns a list of *records*.  A record is a dictionary with:
    text:          the piece of text
    source:        the original file name (kept for citations)
    location:      human readable page / row / line / paragraph number
    location_type: page | row | line | paragraph
    location_no:   integer used for sorting and statistics

Keeping the source and the page/row number at load time means the metadata
survives chunking, embedding and storage in ChromaDB.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path
from typing import Callable

from .config import SUPPORTED_EXTENSIONS


def clean_text(text: str) -> str:
    """Normalise PDF ligatures and stray whitespace without losing paragraphs."""
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("\u00ad", "").replace("\u0000", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _record(text: str, source: str, location: str, location_type: str, location_no: int) -> dict:
    return {
        "text": clean_text(text),
        "source": source,
        "location": location,
        "location_type": location_type,
        "location_no": int(location_no),
    }


def load_pdf(path: Path) -> list[dict]:
    """PDF loader: one record per page, numbered from 1."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    records = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            records.append(_record(text, path.name, f"page {page_no}", "page", page_no))
    return records


def load_docx(path: Path) -> list[dict]:
    """Word loader: paragraphs plus table rows, each with its own number."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = Document(str(path))
    records = []
    para_no = 0
    table_no = 0

    # Iterate the document body in order so paragraphs and tables keep their
    # original sequence (doc.paragraphs alone would drop the tables).
    for child in document.element.body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            para_no += 1
            text = Paragraph(child, document).text
            if text.strip():
                records.append(
                    _record(text, path.name, f"paragraph {para_no}", "paragraph", para_no)
                )
        elif tag == "tbl":
            table_no += 1
            table = Table(child, document)
            for row_no, row in enumerate(table.rows, start=1):
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                text = " | ".join(cell for cell in cells if cell)
                if text.strip():
                    records.append(
                        _record(
                            text,
                            path.name,
                            f"table {table_no}, row {row_no}",
                            "row",
                            row_no,
                        )
                    )
    return records


def load_text(path: Path) -> list[dict]:
    """Text / Markdown loader: groups of lines carrying their line numbers.

    Line numbers are stored as metadata rather than injected into the text so
    answers can quote clean sentences while still citing exact line ranges.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    records = []
    group_size = 20
    for start in range(0, len(lines), group_size):
        chunk_of_lines = lines[start : start + group_size]
        first, last = start + 1, min(start + group_size, len(lines))
        # Line numbers stay in the metadata (``location``), not in the text,
        # so generated answers quote clean sentences.
        body = "\n".join(chunk_of_lines)
        if body.strip():
            records.append(
                _record(body, path.name, f"lines {first}-{last}", "line", first)
            )
    return records


def load_csv(path: Path) -> list[dict]:
    """CSV loader: one record per data row (row 1 is the header)."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        rows = list(reader)

    if not rows:
        return []

    header = [column.strip() for column in rows[0]]
    records = []
    for row_no, row in enumerate(rows[1:], start=2):
        fields = []
        for name, value in zip(header, row):
            value = (value or "").strip()
            if value:
                fields.append(f"{name}: {value}")
        if fields:
            records.append(
                _record("; ".join(fields), path.name, f"row {row_no}", "row", row_no)
            )
    return records


LOADERS: dict[str, Callable[[Path], list[dict]]] = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_text,
    ".md": load_text,
    ".csv": load_csv,
}


def load_file(path: str | Path) -> list[dict]:
    """Dispatch to the right loader based on the file extension."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Use PDF, DOCX, TXT/MD or CSV."
        )
    if suffix not in LOADERS:
        raise ValueError(f"No loader implemented for '{suffix}'.")
    return LOADERS[suffix](path)
