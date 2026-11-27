"""Stage protocol — every pipeline stage implements this interface."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, TypeVar, runtime_checkable

from forgeai.llm.base import LLMClient
from forgeai.settings import Settings

In = TypeVar("In", contravariant=True)
Out = TypeVar("Out", covariant=True)


@runtime_checkable
class Stage(Protocol[In, Out]):
    """Pure-ish pipeline stage.

    Responsibilities:
    - `run()` persists its output to `run_dir/<name>_output.json`.
    - `run()` checks for existing output at start and returns it immediately
      (skip / resume behaviour).
    - `run()` never crashes on bad LLM output; it returns a typed result or
      raises `StageFailure` only for unrecoverable I/O errors.
    - Every LLM call goes through `structured_call()`.
    """

    name: str
    version: str

    async def run(
        self,
        input: In,
        *,
        run_dir: Path,
        client: LLMClient,
        settings: Settings,
    ) -> Out:
        """Execute the stage and return a typed output."""
        ...
