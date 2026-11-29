"""Hybrid retriever combining BM25 and dense embeddings via Reciprocal Rank Fusion."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from rank_bm25 import BM25Okapi

from forgeai.core.models import CitationRef
from forgeai.ingest.chunking import Chunk
from forgeai.llm.tracing import traced_embed
from forgeai.retrieval.citation import chunk_to_citation
from forgeai.settings import get_settings

if TYPE_CHECKING:
    from forgeai.llm.base import LLMClient


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    dense_score: float | None = None

    @property
    def citation(self) -> CitationRef:
        return chunk_to_citation(self.chunk)


def _tokenize(text: str) -> list[str]:
    """Tokenize query or document for BM25."""
    return re.findall(r"\w+", text.lower())


def _cosine_similarity(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between 1D query_vec and 2D doc_vecs."""
    q_norm = np.linalg.norm(query_vec)
    if q_norm == 0:
        return np.zeros(len(doc_vecs), dtype=np.float32)
    d_norms = np.linalg.norm(doc_vecs, axis=1)
    d_norms[d_norms == 0] = 1e-10
    sims = np.dot(doc_vecs, query_vec) / (d_norms * q_norm)
    return np.asarray(sims, dtype=np.float32)


class HybridRetriever:
    """Hybrid BM25 + dense embedding retriever with Reciprocal Rank Fusion (RRF).

    Formula:
        RRF_score(d) = (1 - alpha) / (k + rank_bm25(d)) + alpha / (k + rank_dense(d))
    where k = 60 (standard RRF constant).
    """

    def __init__(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray | None = None,
        embed_model: str | None = None,
        k_rrf: int = 60,
        trace_dir: Path | None = None,
    ) -> None:
        self.chunks = chunks
        self.embeddings = embeddings
        self.embed_model = embed_model or get_settings().embed_model
        self.k_rrf = k_rrf
        self.trace_dir = trace_dir

        # Build BM25 index
        corpus_tokens = [_tokenize(c.text) for c in self.chunks]
        self._corpus_token_sets = [set(toks) for toks in corpus_tokens]
        # Handle empty corpus cleanly
        if corpus_tokens and any(corpus_tokens):
            self.bm25 = BM25Okapi(corpus_tokens)
        else:
            self.bm25 = None

    @classmethod
    async def build(
        cls,
        chunks: list[Chunk],
        client: LLMClient,
        embed_model: str | None = None,
        trace_dir: Path | None = None,
    ) -> HybridRetriever:
        """Asynchronously build dense embeddings and construct retriever."""
        role_config = get_settings().role_config("embed")
        selected_embed_model = embed_model or role_config.model
        if not chunks:
            return cls(
                chunks=[],
                embeddings=np.empty((0, 384), dtype=np.float32),
                embed_model=selected_embed_model,
                trace_dir=trace_dir,
            )

        texts = [c.text for c in chunks]
        vecs = await traced_embed(
            client,
            texts,
            model=selected_embed_model,
            timeout=role_config.timeout,
            stage="groundability",
            run_dir=trace_dir,
        )
        emb_array = np.array(vecs, dtype=np.float32)
        return cls(
            chunks=chunks,
            embeddings=emb_array,
            embed_model=selected_embed_model,
            trace_dir=trace_dir,
        )

    async def retrieve(
        self,
        query: str,
        *,
        client: LLMClient | None = None,
        top_k: int = 5,
        hybrid_alpha: float = 0.5,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k chunks using hybrid RRF."""
        if not self.chunks:
            return []

        n_docs = len(self.chunks)
        bm25_ranks: dict[int, int] = {}
        dense_ranks: dict[int, int] = {}
        dense_scores_by_index: dict[int, float] = {}

        # 1. BM25 ranking
        if self.bm25 is not None:
            q_tokens = _tokenize(query)
            if q_tokens:
                bm25_scores = np.array(self.bm25.get_scores(q_tokens))
                # Add term frequency heuristic to defend against BM25 log(1)=0
                # artifact on tiny corpora (N <= 2)
                tf_scores = np.array(
                    [
                        sum(1 for t in q_tokens if t in self._corpus_token_sets[idx])
                        for idx in range(n_docs)
                    ],
                    dtype=np.float32,
                )
                combined_sparse = bm25_scores + tf_scores * 0.1
                sorted_bm25_indices = np.argsort(combined_sparse)[::-1]
                for rank, idx in enumerate(sorted_bm25_indices, 1):
                    if combined_sparse[idx] > 0.0:
                        bm25_ranks[int(idx)] = rank

        # 2. Dense ranking
        if self.embeddings is not None and len(self.embeddings) > 0 and client is not None:
            try:
                embed_timeout = get_settings().role_config("embed").timeout
                q_emb = await traced_embed(
                    client,
                    [query],
                    model=self.embed_model,
                    timeout=embed_timeout,
                    stage="chat",
                    run_dir=self.trace_dir,
                )
                if q_emb and len(q_emb[0]) > 0:
                    q_vec = np.array(q_emb[0], dtype=np.float32)
                    dense_scores = _cosine_similarity(q_vec, self.embeddings)
                    sorted_dense_indices = np.argsort(dense_scores)[::-1]
                    for rank, idx in enumerate(sorted_dense_indices, 1):
                        dense_scores_by_index[int(idx)] = float(dense_scores[idx])
                        if dense_scores[idx] > 0.15:
                            dense_ranks[int(idx)] = rank
            except Exception:
                pass  # Fall back smoothly to BM25

        # 3. Reciprocal Rank Fusion
        max_possible_rrf = (1.0 - hybrid_alpha) / (self.k_rrf + 1) + hybrid_alpha / (self.k_rrf + 1)
        scores: list[tuple[int, float]] = []
        for idx in range(n_docs):
            bm25_r = bm25_ranks.get(idx)
            dense_r = dense_ranks.get(idx)

            bm25_contrib = (1.0 - hybrid_alpha) / (self.k_rrf + bm25_r) if bm25_r else 0.0
            dense_contrib = hybrid_alpha / (self.k_rrf + dense_r) if dense_r else 0.0

            rrf_score = bm25_contrib + dense_contrib
            normalized_score = (
                min(1.0, rrf_score / max_possible_rrf) if max_possible_rrf > 0 else 0.0
            )
            if normalized_score >= min_score:
                scores.append((idx, normalized_score))

        # Sort descending by score
        scores.sort(key=lambda x: x[1], reverse=True)

        results: list[RetrievedChunk] = []

        for idx, norm_score in scores[:top_k]:
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    score=float(norm_score),
                    bm25_rank=bm25_ranks.get(idx),
                    dense_rank=dense_ranks.get(idx),
                    dense_score=dense_scores_by_index.get(idx),
                )
            )

        return results

    def save(self, directory: Path) -> None:
        """Persist chunks and embeddings to disk."""
        directory.mkdir(parents=True, exist_ok=True)
        meta = [
            {
                "chunk_id": c.chunk_id,
                "source_file": c.source_file,
                "text": c.text,
                "span_start": c.span_start,
                "span_end": c.span_end,
                "metadata": c.metadata,
            }
            for c in self.chunks
        ]
        (directory / "chunks.json").write_text(json.dumps(meta, indent=2))
        if self.embeddings is not None:
            np.save(directory / "embeddings.npy", self.embeddings)

    @classmethod
    def load(cls, directory: Path, embed_model: str | None = None) -> HybridRetriever:
        """Load persisted index from disk."""
        selected_embed_model = embed_model or get_settings().embed_model
        meta_file = directory / "chunks.json"
        if not meta_file.exists():
            return cls(chunks=[], embed_model=selected_embed_model, trace_dir=directory)

        raw_chunks = json.loads(meta_file.read_text())
        chunks = [
            Chunk(
                chunk_id=r["chunk_id"],
                source_file=r["source_file"],
                text=r["text"],
                span_start=r["span_start"],
                span_end=r["span_end"],
                metadata=r.get("metadata", {}),
            )
            for r in raw_chunks
        ]
        emb_file = directory / "embeddings.npy"
        embeddings = np.load(emb_file) if emb_file.exists() else None
        return cls(
            chunks=chunks,
            embeddings=embeddings,
            embed_model=selected_embed_model,
            trace_dir=directory,
        )
