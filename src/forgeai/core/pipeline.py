"""Canonical build-stage table and generated pipeline diagram."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StageDefinition:
    name: str
    depends_on: tuple[str, ...]
    artifact_path: str


PIPELINE_STAGES = (
    StageDefinition("intake", (), "requirements.json"),
    StageDefinition("groundability", ("intake",), "groundability.json"),
    StageDefinition("generator", ("groundability",), "agent_final.json"),
    StageDefinition("eval_generator", ("generator",), "evalset.json"),
    StageDefinition("optimizer", ("eval_generator",), "scorecard.json"),
)


def render_pipeline_mermaid() -> str:
    """Render the canonical stage table as a Mermaid flowchart."""
    lines = ["flowchart TD"]
    for stage in PIPELINE_STAGES:
        lines.append(f'    {stage.name}["{stage.name}<br/>{stage.artifact_path}"]')
    for stage in PIPELINE_STAGES:
        for dependency in stage.depends_on:
            lines.append(f"    {dependency} --> {stage.name}")
    return "\n".join(lines)
