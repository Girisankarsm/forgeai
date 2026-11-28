"""
Startup guard against FakeLLM in non-test environments.
"""

from __future__ import annotations

import os

from forgeai.llm.base import LLMClient
from forgeai.llm.fake import FakeLLMClient


def verify_llm_production_guard(client: LLMClient) -> None:
    """Refuse to run if FakeLLMClient is used outside of FORGE_ENV='test' or pytest."""
    forge_env = os.environ.get("FORGE_ENV", "").lower()
    in_pytest = "PYTEST_CURRENT_TEST" in os.environ

    if isinstance(client, FakeLLMClient) and forge_env != "test" and not in_pytest:
        raise RuntimeError(
            "FATAL: FakeLLMClient cannot be used in production mode! "
            "Set FORGE_ENV='test' or configure a real LLM provider (e.g. OllamaClient)."
        )
