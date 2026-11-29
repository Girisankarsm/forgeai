"""
Startup guard against FakeLLM in non-test environments.
"""

from __future__ import annotations

import os

from forgeai.llm.base import LLMClient


def verify_llm_production_guard(client: LLMClient) -> None:
    """Allow the fake client only in an explicitly configured test process."""
    forge_env = os.environ.get("FORGE_ENV", "").lower()

    if forge_env == "test":
        from forgeai.llm.fake import FakeLLMClient

        if isinstance(client, FakeLLMClient):
            return
    elif client.__class__.__module__ == "forgeai.llm.fake":
        raise RuntimeError(
            "FakeLLMClient is available only when FORGE_ENV=test; configure a real LLM provider."
        )
