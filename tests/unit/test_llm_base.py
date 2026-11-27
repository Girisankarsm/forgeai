"""Unit tests for LLM base types."""

import pytest
from pydantic import ValidationError

from forgeai.llm.base import LLMResponse, Message, StageFailure


def test_message_valid_roles():
    for role in ("system", "user", "assistant"):
        m = Message(role=role, content="hello")
        assert m.role == role


def test_message_invalid_role():
    with pytest.raises(ValidationError):
        Message(role="bot", content="hello")


def test_llm_response_total_tokens():
    r = LLMResponse(content="hi", model="llama3", prompt_tokens=10, completion_tokens=5)
    assert r.total_tokens == 15


def test_stage_failure_fields():
    sf = StageFailure(stage="intake", reason="all retries failed", raw_content="{}")
    assert sf.stage == "intake"
    assert "retries" in sf.reason
