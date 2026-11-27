"""Tests for FakeLLMClient."""

import pytest

from forgeai.llm.base import Message
from forgeai.llm.fake import FakeLLMClient

MSGS = [Message(role="user", content="hello")]


@pytest.mark.asyncio
async def test_enqueue_fifo():
    fake = FakeLLMClient()
    fake.enqueue("first")
    fake.enqueue("second")
    r1 = await fake.complete(MSGS, model="x")
    r2 = await fake.complete(MSGS, model="x")
    assert r1.content == "first"
    assert r2.content == "second"


@pytest.mark.asyncio
async def test_default_content_when_empty():
    fake = FakeLLMClient(default_content='{"ok": true}')
    r = await fake.complete(MSGS, model="x")
    assert r.content == '{"ok": true}'


@pytest.mark.asyncio
async def test_embed_returns_zeros_by_default():
    fake = FakeLLMClient()
    vecs = await fake.embed(["hello", "world"], model="x")
    assert len(vecs) == 2
    assert all(v == 0.0 for v in vecs[0])


@pytest.mark.asyncio
async def test_embed_queue():
    fake = FakeLLMClient()
    fake.enqueue_embed([[1.0, 2.0], [3.0, 4.0]])
    vecs = await fake.embed(["a", "b"], model="x")
    assert vecs == [[1.0, 2.0], [3.0, 4.0]]


@pytest.mark.asyncio
async def test_calls_recorded():
    fake = FakeLLMClient()
    fake.enqueue("hi")
    await fake.complete(MSGS, model="mymodel")
    assert fake.calls[0]["model"] == "mymodel"
    assert fake.calls[0]["returned"] == "hi"
