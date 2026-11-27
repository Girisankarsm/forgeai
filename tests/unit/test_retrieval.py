"""Unit tests for HybridRetriever and citations."""

from pathlib import Path

import numpy as np
import pytest

from forgeai.ingest.chunking import Chunk
from forgeai.llm.fake import FakeLLMClient
from forgeai.retrieval.hybrid import HybridRetriever


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="doc1#0",
            source_file="doc1.txt",
            text="Employee paid time off policy provides 20 vacation days annually.",
            span_start=0,
            span_end=65,
        ),
        Chunk(
            chunk_id="doc1#1",
            source_file="doc1.txt",
            text="Health insurance includes vision, medical, and dental care options.",
            span_start=66,
            span_end=133,
        ),
        Chunk(
            chunk_id="doc2#0",
            source_file="doc2.txt",
            text="Travel expense reimbursement requires original receipts submitted.",
            span_start=0,
            span_end=67,
        ),
    ]


@pytest.mark.asyncio
async def test_hybrid_retriever_bm25_only(sample_chunks: list[Chunk]):
    retriever = HybridRetriever(sample_chunks)
    # alpha = 0.0 -> pure BM25
    results = await retriever.retrieve("vacation days and paid time off", top_k=2, hybrid_alpha=0.0)
    assert len(results) == 2
    # The top result must be the PTO chunk
    assert results[0].chunk.chunk_id == "doc1#0"
    assert results[0].score > 0.5
    assert results[0].bm25_rank == 1


@pytest.mark.asyncio
async def test_hybrid_retriever_dense_and_rrf(sample_chunks: list[Chunk]):
    fake_llm = FakeLLMClient()
    # Provide dummy vectors for 3 chunks + 1 query
    # Chunks vectors
    fake_llm.enqueue_embed(
        [
            [0.9, 0.1, 0.0],  # chunk 0
            [0.1, 0.9, 0.0],  # chunk 1
            [0.0, 0.1, 0.9],  # chunk 2
        ]
    )
    retriever = await HybridRetriever.build(sample_chunks, fake_llm)

    # Query vector matching chunk 1 (health insurance)
    fake_llm.enqueue_embed([[0.1, 0.95, 0.0]])
    results = await retriever.retrieve(
        "dental and vision health plans",
        client=fake_llm,
        top_k=2,
        hybrid_alpha=0.8,
    )
    assert len(results) >= 1
    assert results[0].chunk.chunk_id == "doc1#1"
    assert results[0].citation.chunk_id == "doc1#1"
    assert "Health insurance" in results[0].citation.text_preview


def test_retriever_save_and_load(tmp_path: Path, sample_chunks: list[Chunk]):
    embs = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float32)
    retriever = HybridRetriever(sample_chunks, embeddings=embs)
    retriever.save(tmp_path)

    assert (tmp_path / "chunks.json").exists()
    assert (tmp_path / "embeddings.npy").exists()

    loaded = HybridRetriever.load(tmp_path)
    assert len(loaded.chunks) == 3
    assert loaded.embeddings is not None
    assert loaded.embeddings.shape == (3, 2)
