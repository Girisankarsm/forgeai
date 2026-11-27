"""Unit tests for document loaders."""

from pathlib import Path

from forgeai.ingest.loaders import (
    load_csv,
    load_directory,
    load_txt_or_md,
)


def test_load_txt(tmp_path: Path):
    f = tmp_path / "policy.txt"
    f.write_text("Company standard remote work policy.\nEligibility starts after 90 days.")
    doc = load_txt_or_md(f)
    assert doc.doc_type == "txt"
    assert "remote work policy" in doc.content
    assert not doc.is_empty_or_scanned
    assert doc.warning is None


def test_load_empty_txt(tmp_path: Path):
    f = tmp_path / "empty.txt"
    f.write_text("")
    doc = load_txt_or_md(f)
    assert doc.is_empty_or_scanned
    assert doc.warning is not None


def test_load_latin1_encoding(tmp_path: Path):
    f = tmp_path / "latin1.txt"
    # Write bytes with special latin-1 characters
    f.write_bytes("Café and naïve résumé".encode("latin-1"))
    doc = load_txt_or_md(f)
    assert "Café" in doc.content or "Caf" in doc.content
    assert not doc.is_empty_or_scanned


def test_load_csv_profiling(tmp_path: Path):
    f = tmp_path / "spares.csv"
    f.write_text("part_id,description,price,stock\nP100,Filter,45.50,12\nP101,Valve,120.00,4\n")
    doc = load_csv(f)
    assert doc.doc_type == "csv"
    assert doc.metadata["columns"] == ["part_id", "description", "price", "stock"]
    assert doc.metadata["total_rows"] == 2
    assert "P100" in doc.content


def test_load_directory_with_duplicates(tmp_path: Path):
    f1 = tmp_path / "doc1.txt"
    f1.write_text("Identical policy content here.")
    f2 = tmp_path / "doc2.txt"
    f2.write_text("Identical policy content here.")
    f3 = tmp_path / "doc3.txt"
    f3.write_text("Different distinct content.")

    docs = load_directory(tmp_path)
    # Only 2 distinct docs should be loaded, duplicate skipped
    assert len(docs) == 2
    filenames = [d.filename for d in docs]
    assert "doc1.txt" in filenames
    assert "doc3.txt" in filenames
