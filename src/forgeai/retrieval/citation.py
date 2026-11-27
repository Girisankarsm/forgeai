"""Citation mapping and formatting utilities."""

from __future__ import annotations

from forgeai.core.models import CitationRef
from forgeai.ingest.chunking import Chunk


def chunk_to_citation(chunk: Chunk) -> CitationRef:
    """Convert an internal Chunk into a domain CitationRef model."""
    preview = chunk.text[:180].replace("\n", " ").strip()
    if len(chunk.text) > 180:
        preview += "..."

    return CitationRef(
        chunk_id=chunk.chunk_id,
        source_file=chunk.source_file,
        span_start=chunk.span_start,
        span_end=chunk.span_end,
        text_preview=preview,
    )
