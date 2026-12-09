"""Retrieval evaluation and CT-AI gates for the Plot RAG pipeline.

Everything here runs offline against an in-memory `RagIndex`, so the gates can be
re-run without Neon and without re-encoding the corpus.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ml_movie_data.rag.chunking import split_sentences
from ml_movie_data.rag.embedder import (
    DEFAULT_BATCH_SIZE,
    TextEncoder,
    build_query_text,
    embed_texts,
    l2_normalize,
)

DEFAULT_K_VALUES = (3, 5, 10)
DEFAULT_MIN_RECALL_AT_10 = 0.80
DEFAULT_MIN_MRR = 0.50
DEFAULT_MIN_STABILITY_COSINE = 0.9999
HIT_METADATA_COLUMNS = ("tmdb_id", "chunk_ordinal", "title", "text")

_SENTENCE_SPLIT_RE = re.compile(r"\s+")


@dataclass
class RagIndex:
    """In-memory cosine index over chunk embeddings."""

    chunks_df: pd.DataFrame
    embeddings: np.ndarray

    def __post_init__(self) -> None:
        if self.chunks_df.empty:
            raise ValueError("index needs chunks")
        matrix = np.asarray(self.embeddings, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("embeddings must be a 2-d array")
        if matrix.shape[0] != len(self.chunks_df):
            raise ValueError(
                f"embedding row count {matrix.shape[0]} does not match {len(self.chunks_df)} chunks"
            )
        self.embeddings = l2_normalize(matrix)
        self._records = self.chunks_df.to_dict("records")
        self._missing = [c for c in HIT_METADATA_COLUMNS if c not in self.chunks_df.columns]
        if self._missing:
            raise ValueError(f"chunks are missing required columns: {self._missing}")

    def search(
        self, query_vector: np.ndarray, k: int = DEFAULT_K_VALUES[-1]
    ) -> list[dict[str, Any]]:
        """Return the top-k chunks with `tmdb_id`, `chunk_ordinal`, text, and cosine."""
        if k <= 0:
            raise ValueError("k must be positive")
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.embeddings.shape[1]:
            raise ValueError(
                f"query dimension {query.shape[0]} does not match index dimension "
                f"{self.embeddings.shape[1]}"
            )
        normalized = l2_normalize(query.reshape(1, -1))[0]
        scores = self.embeddings @ normalized
        limit = min(int(k), scores.shape[0])
        top = np.argpartition(-scores, limit - 1)[:limit]
        ordered = top[np.argsort(-scores[top], kind="stable")]
        hits: list[dict[str, Any]] = []
        for position in ordered:
            record = self._records[int(position)]
            hits.append(
                {
                    "tmdb_id": int(record["tmdb_id"]),
                    "chunk_ordinal": int(record["chunk_ordinal"]),
                    "title": record.get("title"),
                    "text": str(record["text"]),
                    "cosine_similarity": float(scores[int(position)]),
                }
            )
        return hits


def build_self_retrieval_cases(
    chunks_df: pd.DataFrame, count: int = 200, seed: int = 20261204
) -> list[dict[str, Any]]:
    """Build held-out cases whose ground truth is the chunk's own movie."""
    if chunks_df.empty:
        raise ValueError("cannot build cases: no chunks in the corpus")
    if count <= 0:
        raise ValueError("count must be positive")
    rng = np.random.default_rng(seed)
    records = chunks_df.to_dict("records")
    order = rng.permutation(len(records))[: min(count, len(records))]
    cases: list[dict[str, Any]] = []
    for position in order:
        record = records[int(position)]
        sentences = split_sentences(str(record["text"])) or [str(record["text"])]
        query = sentences[int(rng.integers(len(sentences)))].strip()
        if not query:
            continue
        cases.append(
            {
                "query": query,
                "relevant_tmdb_ids": {int(record["tmdb_id"])},
                "source_chunk_ordinal": int(record["chunk_ordinal"]),
                "kind": "self_retrieval",
            }
        )
    if not cases:
        raise ValueError("cannot build cases: no usable chunk text")
    return cases


def evaluate_retrieval(
    index: RagIndex,
    cases: list[dict[str, Any]],
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
) -> dict[str, Any]:
    """Compute recall@k, MRR, and per-case failures for `cases`."""
    if not cases:
        raise ValueError("cannot evaluate zero cases")
    if not k_values or any(k <= 0 for k in k_values):
        raise ValueError("k_values must be positive")
    max_k = max(k_values)
    hits_by_k = {k: 0 for k in k_values}
    reciprocal_ranks: list[float] = []
    failures: list[dict[str, Any]] = []

    for case in cases:
        relevant = {int(value) for value in case["relevant_tmdb_ids"]}
        query_vector = case.get("query_vector")
        if query_vector is None:
            raise ValueError("every case needs a precomputed query_vector")
        hits = index.search(np.asarray(query_vector, dtype=np.float32), k=max_k)
        first_rank: int | None = None
        for rank, hit in enumerate(hits, start=1):
            if hit["tmdb_id"] in relevant:
                first_rank = rank
                break
        reciprocal_ranks.append(0.0 if first_rank is None else 1.0 / first_rank)
        for k in k_values:
            if first_rank is not None and first_rank <= k:
                hits_by_k[k] += 1
        if first_rank is None:
            failures.append({"query": case["query"], "relevant_tmdb_ids": sorted(relevant)})

    case_count = len(cases)
    return {
        "case_count": case_count,
        "k_values": list(k_values),
        "recall": {str(k): round(hits_by_k[k] / case_count, 6) for k in k_values},
        "mrr": round(float(np.mean(reciprocal_ranks)), 6),
        "failure_count": len(failures),
        "failures": failures[:20],
    }


def check_retrieval_quality_gate(
    report: dict[str, Any],
    min_recall: float = DEFAULT_MIN_RECALL_AT_10,
    min_mrr: float = DEFAULT_MIN_MRR,
) -> dict[str, Any]:
    """Fail-closed gate over recall@10 and MRR."""
    recall_at_10 = float(report.get("recall", {}).get("10", 0.0))
    mrr = float(report.get("mrr", 0.0))
    return {
        "passed": bool(recall_at_10 >= min_recall and mrr >= min_mrr),
        "recall_at_10": recall_at_10,
        "mrr": mrr,
        "min_recall": min_recall,
        "min_mrr": min_mrr,
    }


def check_chunk_transparency_gate(
    hits: list[dict[str, Any]], case_results: list[dict[str, Any]]
) -> dict[str, Any]:
    """Every returned hit must be citable: id, ordinal, text, and a cosine in range."""
    flattened: list[dict[str, Any]] = []
    if case_results:
        for result in case_results:
            flattened.extend(result.get("hits", []))
    else:
        flattened.extend(hits)

    empty_text = 0
    out_of_range = 0
    missing_identity = 0
    for hit in flattened:
        if not str(hit.get("text", "")).strip():
            empty_text += 1
        cosine = hit.get("cosine_similarity")
        if not isinstance(cosine, (int, float)) or not -1.0001 <= float(cosine) <= 1.0001:
            out_of_range += 1
        if hit.get("tmdb_id") is None or hit.get("chunk_ordinal") is None:
            missing_identity += 1

    return {
        "passed": bool(flattened) and not (empty_text or out_of_range or missing_identity),
        "hits_checked": len(flattened),
        "empty_text_hits": empty_text,
        "out_of_range_cosine_hits": out_of_range,
        "missing_identity_hits": missing_identity,
    }


def render_gate_report(payload: dict[str, Any]) -> str:
    """Render an ASCII-safe gate report for Windows consoles."""
    lines: list[str] = ["RAG gate report"]
    for key, value in payload.items():
        if key == "failures":
            lines.append(f"failures: {len(value)}")
            for failure in value:
                query = _SENTENCE_SPLIT_RE.sub(" ", str(failure.get("query", "")))[:80]
                lines.append(f"  - {query} -> {failure.get('relevant_tmdb_ids')}")
            continue
        lines.append(f"{key}: {value}")
    report = "\n".join(lines)
    return report.encode("ascii", "replace").decode("ascii")


def attach_query_vectors(
    cases: list[dict[str, Any]],
    encoder: TextEncoder,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[dict[str, Any]]:
    """Encode every case query with the retrieval-query prompt and attach its vector."""
    if not cases:
        raise ValueError("cannot attach vectors: no cases")
    prompted = [build_query_text(str(case["query"])) for case in cases]
    vectors = embed_texts(encoder, prompted, batch_size=batch_size)
    enriched: list[dict[str, Any]] = []
    for case, prompt, vector in zip(cases, prompted, vectors, strict=True):
        enriched.append({**case, "prompted_query": prompt, "query_vector": vector})
    return enriched


def check_embedding_stability_gate(
    encoder: TextEncoder,
    texts: Sequence[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    min_cosine: float = DEFAULT_MIN_STABILITY_COSINE,
) -> dict[str, Any]:
    """A text must embed to the same vector alone and inside a batch."""
    if not texts:
        raise ValueError("cannot check stability: no texts")
    alone = embed_texts(encoder, list(texts), batch_size=1)
    batched = embed_texts(encoder, list(texts), batch_size=max(2, batch_size))
    cosines = np.sum(alone * batched, axis=1)
    worst = float(np.min(cosines))
    return {
        "passed": bool(worst >= min_cosine),
        "min_cosine": round(worst, 6),
        "min_cosine_required": min_cosine,
        "sample_size": len(texts),
    }
