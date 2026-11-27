"""Document loaders with defensive error handling and encoding tolerance.

Handles: PDF, CSV, DOCX, TXT, MD.
Tolerates: scanned/empty PDFs, weird encodings, large CSVs, empty files.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog

log = structlog.get_logger(__name__)


@dataclass
class LoadedDocument:
    filename: str
    content: str
    doc_type: str
    size_bytes: int
    metadata: dict[str, Any] = field(default_factory=dict)
    is_empty_or_scanned: bool = False
    warning: str | None = None


def _read_text_with_encoding_fallback(path: Path) -> str:
    """Read file bytes and try multiple encodings before falling back to replacement."""
    raw = path.read_bytes()
    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def load_txt_or_md(path: Path) -> LoadedDocument:
    size = path.stat().st_size
    if size == 0:
        return LoadedDocument(
            filename=path.name,
            content="",
            doc_type=path.suffix.lstrip(".").lower() or "txt",
            size_bytes=0,
            is_empty_or_scanned=True,
            warning="File is completely empty",
        )
    text = _read_text_with_encoding_fallback(path)
    return LoadedDocument(
        filename=path.name,
        content=text.strip(),
        doc_type=path.suffix.lstrip(".").lower() or "txt",
        size_bytes=size,
    )


def load_pdf(path: Path) -> LoadedDocument:
    from pypdf import PdfReader

    size = path.stat().st_size
    if size == 0:
        return LoadedDocument(
            filename=path.name,
            content="",
            doc_type="pdf",
            size_bytes=0,
            is_empty_or_scanned=True,
            warning="PDF file is 0 bytes",
        )

    try:
        reader = PdfReader(str(path))
        num_pages = len(reader.pages)
        pages_text: list[str] = []
        for _idx, page in enumerate(reader.pages):
            txt = page.extract_text() or ""
            pages_text.append(txt)

        full_text = "\n\n".join(pages_text).strip()
        is_scanned = len(full_text.replace(" ", "").replace("\n", "")) < 20

        warning = (
            "PDF contains little or no extractable text; it may be scanned or image-only."
            if is_scanned
            else None
        )

        return LoadedDocument(
            filename=path.name,
            content=full_text,
            doc_type="pdf",
            size_bytes=size,
            metadata={"num_pages": num_pages},
            is_empty_or_scanned=is_scanned,
            warning=warning,
        )
    except Exception as exc:
        log.warning("load_pdf.failed", filename=path.name, error=str(exc))
        return LoadedDocument(
            filename=path.name,
            content="",
            doc_type="pdf",
            size_bytes=size,
            is_empty_or_scanned=True,
            warning=f"Failed to parse PDF: {exc}",
        )


def load_docx(path: Path) -> LoadedDocument:
    import docx

    size = path.stat().st_size
    if size == 0:
        return LoadedDocument(
            filename=path.name,
            content="",
            doc_type="docx",
            size_bytes=0,
            is_empty_or_scanned=True,
            warning="DOCX file is 0 bytes",
        )

    try:
        doc = docx.Document(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        full_text = "\n\n".join(paragraphs).strip()
        return LoadedDocument(
            filename=path.name,
            content=full_text,
            doc_type="docx",
            size_bytes=size,
            metadata={"num_paragraphs": len(paragraphs)},
            is_empty_or_scanned=len(full_text) == 0,
            warning="DOCX has no readable paragraphs" if len(full_text) == 0 else None,
        )
    except Exception as exc:
        log.warning("load_docx.failed", filename=path.name, error=str(exc))
        return LoadedDocument(
            filename=path.name,
            content="",
            doc_type="docx",
            size_bytes=size,
            is_empty_or_scanned=True,
            warning=f"Failed to parse DOCX: {exc}",
        )


def load_csv(path: Path, max_rows: int = 5000) -> LoadedDocument:
    """Load and profile CSVs with row sampling for large datasets."""
    size = path.stat().st_size
    if size == 0:
        return LoadedDocument(
            filename=path.name,
            content="",
            doc_type="csv",
            size_bytes=0,
            is_empty_or_scanned=True,
            warning="CSV file is 0 bytes",
        )

    text = _read_text_with_encoding_fallback(path)
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader, None)
    except Exception as exc:
        return LoadedDocument(
            filename=path.name,
            content="",
            doc_type="csv",
            size_bytes=size,
            is_empty_or_scanned=True,
            warning=f"Malformed CSV: {exc}",
        )

    if not header:
        return LoadedDocument(
            filename=path.name,
            content="",
            doc_type="csv",
            size_bytes=size,
            is_empty_or_scanned=True,
            warning="Empty CSV (no rows/headers)",
        )

    columns = [col.strip() for col in header]
    rows: list[list[str]] = []
    total_row_count = 0
    for r in reader:
        total_row_count += 1
        if len(rows) < max_rows:
            rows.append(r)

    # Build descriptive representation for chunking and retrieval
    summary_lines = [
        f"CSV File: {path.name}",
        f"Total rows: {total_row_count}",
        f"Columns ({len(columns)}): {', '.join(columns)}",
        "",
        "Sample rows:",
    ]
    for r in rows[:100]:  # Keep the primary text chunkable with reasonable detail
        row_str = " | ".join(f"{col}: {val}" for col, val in zip(columns, r, strict=False))
        summary_lines.append(row_str)

    content = "\n".join(summary_lines)

    return LoadedDocument(
        filename=path.name,
        content=content,
        doc_type="csv",
        size_bytes=size,
        metadata={
            "columns": columns,
            "total_rows": total_row_count,
            "sampled_rows": len(rows),
        },
    )


def load_document(path: Path) -> LoadedDocument:
    """Route file to appropriate loader based on extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix == ".docx":
        return load_docx(path)
    if suffix == ".csv":
        return load_csv(path)
    if suffix in (".txt", ".md", ".markdown", ".rst"):
        return load_txt_or_md(path)

    # Fallback to text reading
    return load_txt_or_md(path)


def load_directory(folder_path: Path) -> list[LoadedDocument]:
    """Load all supported documents in a folder, filtering duplicates."""
    if not folder_path.exists() or not folder_path.is_dir():
        return []

    docs: list[LoadedDocument] = []
    seen_content_hashes: set[int] = set()

    for p in sorted(folder_path.iterdir()):
        if p.is_file() and not p.name.startswith("."):
            doc = load_document(p)
            if doc.content:
                chash = hash(doc.content)
                if chash in seen_content_hashes:
                    doc.warning = "Duplicate content detected; skipped duplicate index"
                    continue
                seen_content_hashes.add(chash)
            docs.append(doc)

    return docs
