from __future__ import annotations

from typing import Dict, Iterable, List


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> List[str]:
    """Simple whitespace-aware chunker with overlap."""
    words = text.split()
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end == len(words):
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def as_documents(docs: Iterable[Dict], chunk_size: int = 800, chunk_overlap: int = 100):
    """Yield chunked documents with propagated metadata."""
    for doc in docs:
        for i, chunk in enumerate(chunk_text(doc["text"], chunk_size, chunk_overlap)):
            yield {
                "id": f"{doc['id']}::chunk_{i}",
                "text": chunk,
                "metadata": doc.get("metadata", {}),
            }

