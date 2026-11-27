"""Document profiling module — summarizes files, headings, CSV schemas, topics."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from forgeai.ingest.loaders import LoadedDocument


@dataclass
class FileProfile:
    filename: str
    doc_type: str
    size_bytes: int
    char_count: int
    headings: list[str] = field(default_factory=list)
    csv_columns: list[str] = field(default_factory=list)
    is_empty_or_scanned: bool = False
    warning: str | None = None


@dataclass
class DocumentProfile:
    total_files: int
    total_size_bytes: int
    file_profiles: list[FileProfile] = field(default_factory=list)
    detected_topics: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_summary_text(self) -> str:
        lines = [f"=== DOCUMENT PROFILE ({self.total_files} files, {self.total_size_bytes}B) ==="]
        if self.warnings:
            lines.append("Warnings:")
            for w in self.warnings:
                lines.append(f"  - {w}")

        lines.append("\nFiles:")
        for fp in self.file_profiles:
            warn_str = f" [WARN: {fp.warning}]" if fp.warning else ""
            line = f"  • {fp.filename} ({fp.doc_type}, {fp.size_bytes}B, {fp.char_count} chars)"
            lines.append(f"{line}{warn_str}")
            if fp.csv_columns:
                lines.append(f"    Columns: {', '.join(fp.csv_columns)}")
            if fp.headings:
                lines.append(f"    Sections: {', '.join(fp.headings[:8])}")

        if self.detected_topics:
            lines.append(f"\nExtracted Topics: {', '.join(self.detected_topics[:15])}")

        return "\n".join(lines)


_HEADING_REGEX = re.compile(
    r"^(?:#{1,4}\s+|[A-Z0-9\.\s]{3,40}:|[0-9]+\.[0-9]*\s+[A-Z])([^\n]+)", re.MULTILINE
)


def extract_headings(text: str) -> list[str]:
    matches = _HEADING_REGEX.findall(text)
    headings = [m.strip() for m in matches if len(m.strip()) > 3]
    # Deduplicate while preserving order
    seen = set()
    result = []
    for h in headings:
        if h.lower() not in seen:
            seen.add(h.lower())
            result.append(h)
    return result[:20]


def profile_documents(docs: list[LoadedDocument]) -> DocumentProfile:
    total_files = len(docs)
    total_size = sum(d.size_bytes for d in docs)
    file_profiles: list[FileProfile] = []
    all_warnings: list[str] = []
    all_headings: list[str] = []

    for d in docs:
        headings = extract_headings(d.content)
        all_headings.extend(headings)
        csv_cols = d.metadata.get("columns", [])

        if d.warning:
            all_warnings.append(f"{d.filename}: {d.warning}")

        file_profiles.append(
            FileProfile(
                filename=d.filename,
                doc_type=d.doc_type,
                size_bytes=d.size_bytes,
                char_count=len(d.content),
                headings=headings,
                csv_columns=csv_cols,
                is_empty_or_scanned=d.is_empty_or_scanned,
                warning=d.warning,
            )
        )

    # Detect topics from headings and frequent capitalized terms
    seen_topics = set()
    detected_topics = []
    for h in all_headings:
        topic_clean = re.sub(r"^[0-9\.\s]+", "", h).strip()
        if topic_clean and topic_clean.lower() not in seen_topics:
            seen_topics.add(topic_clean.lower())
            detected_topics.append(topic_clean)

    return DocumentProfile(
        total_files=total_files,
        total_size_bytes=total_size,
        file_profiles=file_profiles,
        detected_topics=detected_topics[:25],
        warnings=all_warnings,
    )
