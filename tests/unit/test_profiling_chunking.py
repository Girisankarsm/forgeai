"""Unit tests for document profiling and chunking."""

from forgeai.ingest.chunking import chunk_document
from forgeai.ingest.loaders import LoadedDocument
from forgeai.ingest.profiler import extract_headings, profile_documents


def test_extract_headings():
    text = """# HR Benefits Overview
Some intro text.

## 1. Health Insurance
Details about medical.

### Dental & Vision:
Details about eyes.
"""
    headings = extract_headings(text)
    assert any("HR Benefits Overview" in h for h in headings)
    assert any("Health Insurance" in h for h in headings)


def test_profile_documents():
    docs = [
        LoadedDocument(
            filename="policy.md",
            content="# Vacation Policy\nStaff get 25 days PTO.",
            doc_type="md",
            size_bytes=150,
        ),
        LoadedDocument(
            filename="scanned.pdf",
            content="",
            doc_type="pdf",
            size_bytes=5000,
            is_empty_or_scanned=True,
            warning="Scanned PDF detected",
        ),
    ]
    prof = profile_documents(docs)
    assert prof.total_files == 2
    assert len(prof.warnings) == 1
    assert "Vacation Policy" in prof.detected_topics
    summary = prof.to_summary_text()
    assert "policy.md" in summary
    assert "scanned.pdf" in summary


def test_chunk_document_spans_and_overlap():
    text = (
        "Paragraph 1 discusses safety procedures in the workshop.\n\n"
        "Paragraph 2 discusses personal protective equipment standards.\n\n"
        "Paragraph 3 discusses incident reporting protocols."
    )
    doc = LoadedDocument(
        filename="safety.txt",
        content=text,
        doc_type="txt",
        size_bytes=len(text),
    )
    chunks = chunk_document(doc, size=70, overlap=15)
    assert len(chunks) >= 2
    for c in chunks:
        assert c.source_file == "safety.txt"
        assert c.span_start >= 0
        assert c.span_end <= len(text)
        assert c.span_end > c.span_start
        assert text[c.span_start : c.span_end].strip() == c.text
