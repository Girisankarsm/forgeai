"""Central settings — single source of truth for all configuration."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
from typing import Literal

from pydantic import AliasChoices, BaseModel, Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError

LLMRole = Literal["builder", "critic", "optimizer", "judge", "chat", "embed"]
LLMProvider = Literal["ollama", "openai_compatible"]


def model_family(model: str) -> str:
    """Return a provider-independent family prefix for bias checks."""
    name = model.rsplit("/", 1)[-1].split(":", 1)[0].lower()
    match = re.match(r"[a-z]+", name)
    return match.group(0) if match else name


def validate_model_families(builder_model: str, judge_model: str) -> None:
    builder_family = model_family(builder_model)
    judge_family = model_family(judge_model)
    if builder_family == judge_family:
        raise ValueError(
            "Builder and judge models must belong to different model families "
            f"(both resolve to '{builder_family}')."
        )


class LLMRoleConfig(BaseModel):
    model: str
    temperature: float = Field(ge=0.0, le=2.0)
    timeout: float = Field(gt=0.0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # LLM
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_keep_alive: str = Field(default="30m", min_length=1)
    ollama_num_ctx: int = Field(default=4096, ge=512)
    llm_provider: LLMProvider = "ollama"
    openai_compatible_base_url: str = Field(default="http://localhost:8001/v1")
    openai_compatible_api_key: SecretStr | None = None
    default_model: str = Field(
        default="llama3.1:8b",
        min_length=1,
        validation_alias=AliasChoices("BUILDER_MODEL", "DEFAULT_MODEL"),
    )
    critic_model: str | None = Field(default=None, min_length=1)
    optimizer_model: str | None = Field(default=None, min_length=1)
    judge_model: str = Field(default="qwen2.5:7b", min_length=1)
    chat_model: str | None = Field(default=None, min_length=1)
    embed_model: str = Field(default="nomic-embed-text", min_length=1)
    available_models: list[str] = Field(
        default_factory=lambda: [
            "llama3.1:8b",
            "qwen2.5:7b",
            "mistral-nemo:12b",
            "deepseek-r1:8b",
            "phi4:14b",
        ]
    )
    max_retries: int = Field(default=2, ge=0, le=5)
    request_timeout: float = Field(default=300.0, gt=0)
    model_call_concurrency: int = Field(default=3, ge=1, le=8)
    builder_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    critic_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    optimizer_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    judge_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    chat_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    embed_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    builder_timeout_seconds: float | None = Field(default=None, gt=0)
    critic_timeout_seconds: float | None = Field(default=None, gt=0)
    optimizer_timeout_seconds: float | None = Field(default=None, gt=0)
    judge_timeout_seconds: float | None = Field(default=None, gt=0)
    chat_timeout_seconds: float | None = Field(default=None, gt=0)
    embed_timeout_seconds: float = Field(default=30.0, gt=0)

    @model_validator(mode="after")
    def validate_llm_configuration(self) -> Settings:
        validate_model_families(self.default_model, self.judge_model)
        if self.llm_provider == "openai_compatible" and (
            self.openai_compatible_api_key is None
            or not self.openai_compatible_api_key.get_secret_value().strip()
        ):
            raise ValueError(
                "OPENAI_COMPATIBLE_API_KEY is required when LLM_PROVIDER=openai_compatible."
            )
        return self

    # Services
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)
    web_host: str = Field(default="127.0.0.1")
    web_base_url: str = Field(default="http://127.0.0.1:5173")
    web_port: int = Field(default=5173, ge=1, le=65535)

    # Pipeline
    runs_dir: Path = Field(default=Path("runs"))
    max_eval_cases: int = Field(default=30, ge=20)
    min_eval_cases: int = Field(default=20, ge=20)
    max_eval_batches: int = Field(default=60, ge=1, le=100)
    max_optimizer_iterations: int = Field(default=3, ge=1, le=3)
    default_token_budget: int = Field(default=200_000, ge=1000)
    improvement_threshold: float = Field(default=0.01, ge=0.0)
    stage_timeout_seconds: float = Field(default=7200.0, gt=0)
    run_timeout_seconds: float = Field(default=14400.0, gt=0)

    # Logging
    log_level: str = Field(default="INFO")

    def role_config(self, role: LLMRole) -> LLMRoleConfig:
        model = {
            "builder": self.default_model,
            "critic": self.critic_model or self.default_model,
            "optimizer": self.optimizer_model or self.default_model,
            "judge": self.judge_model,
            "chat": self.chat_model or self.default_model,
            "embed": self.embed_model,
        }[role]
        temperature = getattr(self, f"{role}_temperature")
        timeout = getattr(self, f"{role}_timeout_seconds", None)
        if timeout is None:
            timeout = self.embed_timeout_seconds if role == "embed" else self.request_timeout
        return LLMRoleConfig(model=model, temperature=temperature, timeout=timeout)

    def run_dir(self, run_id: str) -> Path:
        """Return the directory for a specific run, creating it if needed."""
        d = self.runs_dir / run_id
        d.mkdir(parents=True, exist_ok=True)
        return d


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return validated process-wide settings with a clear configuration error."""
    try:
        return Settings()
    except (SettingsError, ValidationError) as exc:
        raise RuntimeError(f"Invalid ForgeAI configuration:\n{exc}") from exc
