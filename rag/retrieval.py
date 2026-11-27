"""Top-k semantic retrieval with a minimum similarity gate."""

from __future__ import annotations

from .config import MIN_SIMILARITY, TOP_K
from .embeddings import embed_texts
from .vectordb import get_collection, total_chunks


def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """Return the most similar chunks above the similarity threshold.

    Similarity is cosine-based (1 - Chroma distance).  An empty list means
    "nothing similar enough", which the pipeline turns into an explicit
    "couldn't find the answer in the documents" response.
    """
    if not query.strip() or total_chunks() == 0:
        return []

    query_vector = embed_texts([query])[0]
    collection = get_collection()
    count = min(top_k, collection.count())
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=count,
        include=["documents", "metadatas", "distances"],
    )

    hits: list[dict] = []
    for document, metadata, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        similarity = 1.0 - float(distance)
        if similarity >= MIN_SIMILARITY:
            hits.append(
                {
                    "text": document,
                    "source": metadata.get("source", "unknown"),
                    "location": metadata.get("location", "unknown"),
                    "similarity": similarity,
                }
            )
    return hits
