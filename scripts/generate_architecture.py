"""Refresh the generated pipeline diagram in docs/ARCHITECTURE.md."""

from pathlib import Path

from forgeai.core.pipeline import render_pipeline_mermaid

DOC_PATH = Path(__file__).resolve().parents[1] / "docs" / "ARCHITECTURE.md"
START_MARKER = "<!-- GENERATED PIPELINE GRAPH:START -->"
END_MARKER = "<!-- GENERATED PIPELINE GRAPH:END -->"


def update_architecture_diagram() -> None:
    document = DOC_PATH.read_text(encoding="utf-8")
    start = document.index(START_MARKER) + len(START_MARKER)
    end = document.index(END_MARKER, start)
    generated = f"\n\n```mermaid\n{render_pipeline_mermaid()}\n```\n"
    DOC_PATH.write_text(document[:start] + generated + document[end:], encoding="utf-8")


if __name__ == "__main__":
    update_architecture_diagram()
