"""Integration tests for structured_call() with FakeLLMClient.

Tests:
1. Valid JSON on first try -> returns parsed model.
2. Malformed JSON -> retry -> valid on retry 2 -> returns parsed model.
3. All retries return malformed JSON -> repair succeeds -> returns parsed model.
4. All retries + repair fail -> returns StageFailure.
5. Fallback returned when provided and all paths fail.
6. Trace file written for each call.
7. Network error on first attempt, success on second.
"""

import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from forgeai.llm.base import Message, StageFailure
from forgeai.llm.fake import FakeLLMClient
from forgeai.llm.structured import structured_call


class DummySchema(BaseModel):
    name: str
    value: int


VALID_JSON = json.dumps({"name": "test", "value": 42})
BROKEN_JSON = "{ name: not valid json }"
REPAIR_JSON = json.dumps({"name": "repaired", "value": 99})

MESSAGES = [Message(role="user", content="give me data")]


@pytest.mark.asyncio
async def test_valid_first_try():
    fake = FakeLLMClient()
    fake.enqueue(VALID_JSON)
    result = await structured_call(fake, MESSAGES, DummySchema, model="fake", stage="test")
    assert isinstance(result, DummySchema)
    assert result.name == "test"
    assert result.value == 42


@pytest.mark.asyncio
async def test_malformed_then_valid_on_retry():
    fake = FakeLLMClient()
    fake.enqueue(BROKEN_JSON)  # attempt 0 -> fail
    fake.enqueue(VALID_JSON)  # attempt 1 (retry) -> ok
    result = await structured_call(
        fake, MESSAGES, DummySchema, model="fake", stage="test", max_retries=2
    )
    assert isinstance(result, DummySchema)
    assert result.value == 42


@pytest.mark.asyncio
async def test_all_retries_fail_repair_succeeds():
    fake = FakeLLMClient()
    fake.enqueue(BROKEN_JSON)  # attempt 0
    fake.enqueue(BROKEN_JSON)  # attempt 1 (retry 1)
    fake.enqueue(BROKEN_JSON)  # attempt 2 (retry 2)
    fake.enqueue(REPAIR_JSON)  # repair attempt -> ok
    result = await structured_call(
        fake, MESSAGES, DummySchema, model="fake", stage="test", max_retries=2
    )
    assert isinstance(result, DummySchema)
    assert result.name == "repaired"


@pytest.mark.asyncio
async def test_all_paths_fail_returns_stage_failure():
    fake = FakeLLMClient(default_content=BROKEN_JSON)
    result = await structured_call(
        fake, MESSAGES, DummySchema, model="fake", stage="test", max_retries=1
    )
    assert isinstance(result, StageFailure)
    assert result.stage == "test"


@pytest.mark.asyncio
async def test_all_fail_does_not_return_success_shaped_fallback():
    fake = FakeLLMClient(default_content=BROKEN_JSON)
    result = await structured_call(
        fake,
        MESSAGES,
        DummySchema,
        model="fake",
        stage="test",
        max_retries=1,
    )
    assert isinstance(result, StageFailure)
    assert result.raw_content == BROKEN_JSON[:500]


@pytest.mark.asyncio
async def test_trace_written(tmp_path: Path):
    fake = FakeLLMClient()
    fake.enqueue(VALID_JSON)
    await structured_call(
        fake,
        MESSAGES,
        DummySchema,
        model="fake",
        stage="trace_test",
        run_dir=tmp_path,
    )
    trace_file = tmp_path / "trace.jsonl"
    assert trace_file.exists()
    lines = trace_file.read_text().strip().split("\n")
    assert len(lines) >= 1
    entry = json.loads(lines[0])
    assert entry["stage"] == "trace_test"
    assert entry["outcome"] == "ok"
    assert "latency_ms" in entry


@pytest.mark.asyncio
async def test_fake_llm_records_calls():
    fake = FakeLLMClient()
    fake.enqueue(VALID_JSON)
    await structured_call(fake, MESSAGES, DummySchema, model="mymodel", stage="s")
    assert len(fake.calls) >= 1
    assert fake.calls[0]["model"] == "mymodel"


@pytest.mark.asyncio
async def test_structured_call_passes_requested_temperature():
    fake = FakeLLMClient()
    fake.enqueue(VALID_JSON)
    await structured_call(
        fake,
        MESSAGES,
        DummySchema,
        model="mymodel",
        stage="temperature_test",
        temperature=0.25,
    )
    assert fake.calls[0]["temperature"] == 0.25


@pytest.mark.asyncio
async def test_structured_call_passes_requested_token_limit():
    fake = FakeLLMClient()
    fake.enqueue(VALID_JSON)
    await structured_call(
        fake,
        MESSAGES,
        DummySchema,
        model="mymodel",
        stage="token_limit_test",
        max_tokens=256,
    )
    assert fake.calls[0]["max_tokens"] == 256


@pytest.mark.asyncio
async def test_stage_failure_has_raw_content():
    fake = FakeLLMClient(default_content="NOT JSON AT ALL")
    result = await structured_call(
        fake, MESSAGES, DummySchema, model="fake", stage="s", max_retries=0
    )
    assert isinstance(result, StageFailure)
    assert len(result.raw_content) > 0
