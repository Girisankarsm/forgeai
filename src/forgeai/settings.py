"""Central settings — single source of truth for all configuration."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    ollama_base_url: str = Field(default="http://localhost:11434")
    default_model: str = Field(default="llama3.1:8b")
    judge_model: str = Field(default="qwen2.5:7b")
    embed_model: str = Field(default="nomic-embed-text")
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

    # Logging
    log_level: str = Field(default="INFO")

    def run_dir(self, run_id: str) -> Path:
        """Return the directory for a specific run, creating it if needed."""
        d = self.runs_dir / run_id
        d.mkdir(parents=True, exist_ok=True)
        return d


def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
