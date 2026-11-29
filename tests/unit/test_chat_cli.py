import structlog
from typer.testing import CliRunner

from forgeai.cli.main import (
    _configure_chat_logging,
    _prompt_chat_user,
    app,
)


def test_chat_prompt_shows_user_label_once(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda: "hello")

    assert _prompt_chat_user() == "hello"
    assert capsys.readouterr().out == "You: "


def test_chat_hides_debug_logs_unless_verbose_or_debug_level(capsys):
    original_config = structlog.get_config()
    try:
        _configure_chat_logging(verbose=False, log_level="INFO")
        logger = structlog.get_logger("chat-cli-test")
        logger.debug("hidden-debug")
        logger.info("visible-info")
        captured = capsys.readouterr()
        default_output = captured.out + captured.err
        assert "hidden-debug" not in default_output
        assert "visible-info" in default_output

        _configure_chat_logging(verbose=True, log_level="INFO")
        structlog.get_logger("chat-cli-test").debug("verbose-debug")
        captured = capsys.readouterr()
        assert "verbose-debug" in captured.out + captured.err

        _configure_chat_logging(verbose=False, log_level="DEBUG")
        structlog.get_logger("chat-cli-test").debug("env-debug")
        captured = capsys.readouterr()
        assert "env-debug" in captured.out + captured.err
    finally:
        structlog.configure(**original_config)


def test_chat_help_exposes_verbose_flag():
    result = CliRunner().invoke(app, ["chat", "--help"])

    assert result.exit_code == 0
    assert "--verbose" in result.output
