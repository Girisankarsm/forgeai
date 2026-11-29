"""Unit tests for settings loading."""

from pathlib import Path

from forgeai.settings import Settings


def test_defaults():
    s = Settings()
    assert s.ollama_base_url == "http://localhost:11434"
    assert s.default_model == "llama3.1:8b"
    assert s.max_retries == 2
    assert s.log_level == "INFO"


def test_run_dir_creates_directory(tmp_path: Path):
    s = Settings(runs_dir=tmp_path / "runs")
    d = s.run_dir("test-run-123")
    assert d.exists()
    assert d == tmp_path / "runs" / "test-run-123"


def test_env_override(monkeypatch):
    monkeypatch.setenv("DEFAULT_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("JUDGE_MODEL", "llama3.1:8b")
    monkeypatch.setenv("MAX_RETRIES", "3")
    s = Settings()
    assert s.default_model == "qwen2.5:7b"
    assert s.max_retries == 3


def test_role_settings_allow_model_temperature_and_timeout_per_role():
    s = Settings(
        default_model="builder:1",
        critic_model="critic:1",
        judge_temperature=0.2,
        judge_timeout_seconds=45.0,
    )

    assert s.role_config("builder").model == "builder:1"
    assert s.role_config("critic").model == "critic:1"
    assert s.role_config("judge").temperature == 0.2
    assert s.role_config("judge").timeout == 45.0
    assert s.role_config("embed").model == "nomic-embed-text"


def test_get_settings():
    from forgeai.settings import get_settings

    get_settings.cache_clear()
    s = get_settings()
    assert s.ollama_base_url == "http://localhost:11434"
