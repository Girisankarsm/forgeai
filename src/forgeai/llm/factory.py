"""Provider selection for production LLM clients."""

from __future__ import annotations

from forgeai.llm.base import LLMClient
from forgeai.llm.ollama import OllamaClient
from forgeai.settings import Settings


def create_llm_client(settings: Settings | None = None) -> LLMClient:
    """Create the configured production client without exposing provider secrets."""
    if settings is None:
        from forgeai.settings import get_settings

        settings = get_settings()

    if settings.llm_provider == "ollama":
        return OllamaClient(
            base_url=settings.ollama_base_url,
            timeout=settings.request_timeout,
        )

    from forgeai.llm.openai_compatible import OpenAICompatibleClient

    api_key = (
        settings.openai_compatible_api_key.get_secret_value()
        if settings.openai_compatible_api_key is not None
        else None
    )
    return OpenAICompatibleClient(
        base_url=settings.openai_compatible_base_url,
        api_key=api_key,
        timeout=settings.request_timeout,
    )
