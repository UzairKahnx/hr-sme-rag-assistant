"""Split loaded records into 500-1000 character chunks with a small overlap."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

from .config import CHUNK_OVERLAP, CHUNK_SIZE
from .loaders import clean_text

_BOUNDARY = re.compile(r"(?:[.!?;:]\s+|\n)")


def file_fingerprint(path: str | Path) -> str:
    """SHA-256 of the raw bytes; used to make ingestion idempotent."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Character-window splitter that prefers sentence / line boundaries.

    Target length is ``chunk_size`` (900 by default).  The minimum accepted
    length is 60% of that (~540 characters) so chunks stay in the requested
    500-1000 character band.  Short final chunks are merged into the previous
    one when possible.
    """
    text = clean_text(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    minimum = int(chunk_size * 0.6)
    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            window = text[start:end]
            candidates = [
                match.end() for match in _BOUNDARY.finditer(window) if match.end() >= minimum
            ]
            if candidates:
                end = start + candidates[-1]

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)

    # Avoid tiny trailing chunks by folding them into the previous chunk.
    if len(chunks) >= 2 and len(chunks[-1]) < minimum:
        merged = chunks[-2] + "\n" + chunks[-1]
        if len(merged) <= chunk_size + 200:
            chunks = chunks[:-2] + [merged]

    return chunks


def chunk_records(
    records: Iterable[dict],
    file_hash: str,
    source: str,
    file_type: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Turn loader records into ChromaDB-ready rows with full metadata."""
    chunks = []
    for record in records:
        for index, piece in enumerate(
            split_text(record["text"], chunk_size=chunk_size, overlap=overlap)
        ):
            # Deterministic id: ingesting the same file twice cannot duplicate
            # rows even if the de-duplication pre-check is bypassed.
            uid = hashlib.sha256(
                f"{file_hash}|{record['location']}|{index}|{piece}".encode("utf-8")
            ).hexdigest()
            chunks.append(
                {
                    "id": uid,
                    "text": piece,
                    "metadata": {
                        "source": source,
                        "file_hash": file_hash,
                        "file_type": file_type,
                        "location": record["location"],
                        "location_type": record["location_type"],
                        "location_no": int(record["location_no"]),
                        "chunk_index": int(index),
                    },
                }
            )
    return chunks
