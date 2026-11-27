"""Chunking engine — slices documents into overlapping spans with character tracking."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from forgeai.ingest.loaders import LoadedDocument


@dataclass
class Chunk:
    chunk_id: str
    source_file: str
    text: str
    span_start: int
    span_end: int
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_document(
    doc: LoadedDocument,
    size: int = 512,
    overlap: int = 64,
) -> list[Chunk]:
    """Chunk a loaded document into overlapping text segments.

    Calculates exact start and end character offsets relative to original content.
    """
    text = doc.content
    if not text:
        return []

    if size <= overlap:
        overlap = max(0, size // 4)

    step = size - overlap
    chunks: list[Chunk] = []
    length = len(text)
    start = 0
    idx = 0

    while start < length:
        end = min(start + size, length)
        # If not at the very end, try breaking cleanly on whitespace or newline
        if end < length:
            boundary = text.rfind("\n", start + step, end)
            if boundary == -1:
                boundary = text.rfind(" ", start + step, end)
            if boundary > start:
                end = boundary

        chunk_text = text[start:end].strip()
        if chunk_text:
            # Deterministic, unique chunk ID
            short_hash = hashlib.sha256(
                f"{doc.filename}:{idx}:{chunk_text[:30]}".encode()
            ).hexdigest()[:8]
            cid = f"{doc.filename}#{idx}_{short_hash}"
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    source_file=doc.filename,
                    text=chunk_text,
                    span_start=start,
                    span_end=end,
                    metadata={"doc_type": doc.doc_type, "chunk_index": idx},
                )
            )
            idx += 1

        start = end
        # Rewind by overlap if we haven't reached the end
        if start < length and overlap > 0:
            start = max(0, start - overlap)

    return chunks


def chunk_documents(
    docs: list[LoadedDocument],
    size: int = 512,
    overlap: int = 64,
) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for d in docs:
        all_chunks.extend(chunk_document(d, size=size, overlap=overlap))
    return all_chunks
