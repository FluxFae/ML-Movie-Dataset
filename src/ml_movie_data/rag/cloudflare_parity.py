"""Reproducible parity gate between the local and Cloudflare embeddinggemma-2 vectors.

S5 requires 100% parity between the local ``google/embeddinggemma-2`` index and
Cloudflare Workers AI ``@cf/google/embeddinggemma-2``. This module is that gate and
it is deliberately narrow: it takes the same texts, prompts them with the same model
card prompt functions the local index used, embeds them once locally and once
through Workers AI, and then measures two things.

* Vector parity: the per-text cosine between the local vector and the Workers AI
  vector, gated on a mean and a minimum.
* Functional parity: for the self-retrieval queries, the top-5 ``tmdb_id`` list
  retrieved from the *locally built* index with each vector set must agree.

The sample is fixed and reproducible: the seeded self-retrieval queries exported in
``rag_eval_cases.parquet`` and a seeded permutation of the chunks in
``rag_chunks.parquet``, in file order, at most 100 texts per HTTP request.

The gate fails closed. When any threshold is unmet nothing is written, the report
names the failed threshold and the worst-scoring samples, and the CLI exits non-zero.
A passing run writes a JSON artifact that other tools read as evidence, so the
artifact only ever describes a run that passed.

Credentials come from ``CLOUDFLARE_ACCOUNT_ID`` and ``CLOUDFLARE_API_TOKEN`` (the
local dotenv files are loaded first, an exported variable wins). A missing variable
raises a ``ValueError`` naming the variable; the token is never printed, logged,
stored in the artifact or included in any error message, not even when the HTTP call
itself fails. The response payload is never quoted either: a protocol violation is
reported by reason only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_movie_data.rag.embedder import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EMBEDDING_DIM,
    TextEncoder,
    build_document_text,
    build_query_text,
    embed_texts,
)
from ml_movie_data.rag.load_rag_index import load_environment
from ml_movie_data.rag.retrieval_eval import RagIndex, build_self_retrieval_cases

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "rag"
DEFAULT_OUT_PATH = DEFAULT_ARTIFACTS_DIR / "cloudflare_parity.json"

CHUNKS_FILENAME = "rag_chunks.parquet"
EMBEDDINGS_FILENAME = "rag_embeddings.npy"
CASES_FILENAME = "rag_eval_cases.parquet"
METRICS_FILENAME = "rag_metrics.json"

ACCOUNT_ID_ENV_VAR = "CLOUDFLARE_ACCOUNT_ID"
TOKEN_ENV_VAR = "CLOUDFLARE_API_TOKEN"
TOKEN_ENV_NAME_VAR = "CLOUDFLARE_TOKEN_ENV"
CLOUDFLARE_MODEL_ID = "@cf/google/embeddinggemma-2"
ENDPOINT_TEMPLATE = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model_id}"

MAX_BATCH_TEXTS = 100
DEFAULT_SAMPLE_SIZE = 200
DEFAULT_SEED = 20261204
DEFAULT_TIMEOUT_SECONDS = 120.0

# Thresholds are a human decision recorded in the feature document; do not retune
# them to make a run pass.
GATE_MEAN_COSINE = 0.99
GATE_MIN_COSINE = 0.95
GATE_TOP_K = 5
GATE_MIN_TOP_K_MATCHES = 4
GATE_MIN_TOP_K_AGREEMENT = 0.90

MAX_REPORTED_SAMPLES = 20
WORST_SAMPLE_COUNT = 5
LABEL_PREVIEW_CHARS = 80
UNKNOWN_LOCAL_MODEL = "unknown"


class CloudflareParityError(RuntimeError):
    """The Workers AI call or its response violated the contract of this gate."""


class ParityGateError(RuntimeError):
    """A parity threshold was unmet; carries the report so the CLI can print it."""

    def __init__(self, report: dict[str, Any]) -> None:
        failed = ", ".join(report.get("failed_thresholds") or ["unknown"])
        super().__init__(f"Cloudflare embeddinggemma-2 parity gate failed: {failed}")
        self.report = report


class HttpTransport:
    """Callable that performs one POST and returns ``(status, body)``."""

    def __call__(
        self, url: str, *, headers: dict[str, str], payload: dict[str, Any]
    ) -> tuple[int, bytes]:  # pragma: no cover - protocol
        raise NotImplementedError


@dataclass(frozen=True)
class ParitySample:
    """The deterministic query/document sample plus the corpus index it is scored on."""

    queries: tuple[str, ...]
    query_texts: tuple[str, ...]
    relevant_tmdb_ids: tuple[frozenset[int], ...]
    document_texts: tuple[str, ...]
    document_indices: tuple[int, ...]
    document_tmdb_ids: tuple[int, ...]
    chunks_df: pd.DataFrame
    corpus_embeddings: np.ndarray
    stored_query_vectors: np.ndarray | None
    stored_document_vectors: np.ndarray | None
    seed: int

    def __post_init__(self) -> None:
        if not self.queries or not self.document_texts:
            raise ValueError("the parity sample needs at least one query and one document")
        if not len(self.queries) == len(self.query_texts) == len(self.relevant_tmdb_ids):
            raise ValueError("query texts and relevance labels must match the query count")
        if len(self.document_texts) != len(self.document_indices):
            raise ValueError("document texts and indices must match the document count")
        matrix = np.asarray(self.corpus_embeddings, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(self.chunks_df):
            raise ValueError(
                f"corpus embeddings {matrix.shape} do not match {len(self.chunks_df)} chunks"
            )
        object.__setattr__(self, "corpus_embeddings", matrix)


# --- credentials ----------------------------------------------------------


def resolve_account_id(explicit: str | None = None) -> str:
    """Return the Cloudflare account id from the argument or the environment."""
    account_id = (explicit or os.environ.get(ACCOUNT_ID_ENV_VAR, "")).strip()
    if not account_id:
        raise ValueError(
            f"no Cloudflare account id: set {ACCOUNT_ID_ENV_VAR} in the environment "
            "or in a local dotenv file"
        )
    return account_id


def resolve_token(explicit: str | None = None, *, name: str = TOKEN_ENV_VAR) -> str:
    """Return the Workers AI token from the argument or the named variable; never echo it."""
    token = (explicit or os.environ.get(name, "")).strip()
    if not token:
        raise ValueError(
            f"no Cloudflare API token: set {name} in the environment "
            "or in a local dotenv file (a token is never read from the repository)"
        )
    return token


def endpoint_url(account_id: str) -> str:
    """The Workers AI run endpoint for the embeddinggemma-2 model."""
    return ENDPOINT_TEMPLATE.format(account_id=account_id, model_id=CLOUDFLARE_MODEL_ID)


# --- Workers AI -----------------------------------------------------------


def urllib_transport(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[int, bytes]:
    """POST the payload with the standard library; never echo the request headers."""
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except urllib.error.HTTPError as error:
        return int(error.code), error.read()
    except OSError as error:
        # The message may quote the URL and the headers, so only the class name survives.
        raise CloudflareParityError(
            f"Cloudflare Workers AI request failed ({type(error).__name__})"
        ) from None


def parse_cloudflare_vectors(body: bytes | str, *, expected_rows: int, dim: int) -> np.ndarray:
    """Validate one Workers AI response and return its ``(rows, dim)`` float32 matrix."""
    try:
        text = body.decode("utf-8") if isinstance(body, (bytes, bytearray)) else str(body)
        document = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise CloudflareParityError(
            "Cloudflare Workers AI returned a response that is not JSON"
        ) from None
    if not isinstance(document, dict):
        raise CloudflareParityError(
            "Cloudflare Workers AI returned a response that is not an object"
        )
    if document.get("success") is not True:
        raise CloudflareParityError("Cloudflare Workers AI reported success: false")
    result = document.get("result")
    data = result.get("data") if isinstance(result, dict) else None
    if not isinstance(data, list):
        raise CloudflareParityError("Cloudflare Workers AI response is missing result.data")
    if len(data) != expected_rows:
        raise CloudflareParityError(
            f"Cloudflare Workers AI returned {len(data)} vectors for {expected_rows} texts"
        )
    rows: list[Any] = []
    for position, row in enumerate(data):
        vector = row
        if isinstance(row, dict):
            index = row.get("index")
            if not isinstance(index, int) or isinstance(index, bool):
                # A missing or non-integer index would let a reordered batch through,
                # and coercing it with int() surfaces a bare ValueError instead of
                # a parity failure, so both fail closed on the same check.
                raise CloudflareParityError(
                    "Cloudflare Workers AI response row is missing an integer index"
                )
            if index != position:
                raise CloudflareParityError(
                    "Cloudflare Workers AI returned embeddings out of order"
                )
            vector = row.get("embedding")
        if not isinstance(vector, (list, tuple)):
            raise CloudflareParityError(
                "Cloudflare Workers AI response row has no embedding vector"
            )
        rows.append(vector)
    widths = sorted({len(row) for row in rows})
    if len(widths) != 1 or widths[0] != dim:
        shown = widths[0] if len(widths) == 1 else widths
        raise CloudflareParityError(
            f"Cloudflare Workers AI returned vectors of dimension {shown} instead of {dim}"
        )
    try:
        matrix = np.asarray(rows, dtype=np.float32)
    except (TypeError, ValueError):
        raise CloudflareParityError(
            "Cloudflare Workers AI returned a vector that is not a list of numbers"
        ) from None
    if matrix.shape != (expected_rows, dim):
        raise CloudflareParityError(
            f"Cloudflare Workers AI returned vectors of shape {matrix.shape} "
            f"instead of ({expected_rows}, {dim})"
        )
    if not np.all(np.isfinite(matrix)):
        raise CloudflareParityError(
            "Cloudflare Workers AI returned a vector with a NaN or infinite component"
        )
    return matrix


def _error_detail(body: bytes | str) -> str:
    """Summarize a Cloudflare error envelope: codes and messages, never the payload."""
    try:
        text = body.decode("utf-8") if isinstance(body, (bytes, bytearray)) else str(body)
        document = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return ""
    if not isinstance(document, dict):
        return ""
    errors = document.get("errors")
    if not isinstance(errors, list):
        return ""
    parts: list[str] = []
    for entry in errors[:3]:
        if not isinstance(entry, dict):
            continue
        code = entry.get("code")
        message = entry.get("message")
        if isinstance(code, int) and isinstance(message, str) and message:
            parts.append(f"{code} {message[:120]}")
        elif isinstance(message, str) and message:
            parts.append(message[:120])
    return "; ".join(parts)


def embed_with_workers_ai(
    texts: Sequence[str],
    *,
    account_id: str,
    token: str,
    transport: HttpTransport | None = None,
    batch_size: int = MAX_BATCH_TEXTS,
    dim: int = DEFAULT_EMBEDDING_DIM,
) -> np.ndarray:
    """Embed `texts` through Workers AI in requests of at most ``MAX_BATCH_TEXTS`` texts."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if batch_size > MAX_BATCH_TEXTS:
        raise ValueError(f"batch_size must not exceed {MAX_BATCH_TEXTS} texts per request")
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)
    client = transport if transport is not None else urllib_transport
    url = endpoint_url(account_id)
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    batches: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = [str(value) for value in texts[start : start + batch_size]]
        status, body = client(url, headers=headers, payload={"input": batch})
        if status != 200:
            detail = _error_detail(body)
            hint = (
                " (the token must be scoped to this account and hold Workers AI: Read)"
                if status in {401, 403}
                else ""
            )
            suffix = f": {detail}" if detail else ""
            raise CloudflareParityError(
                f"Cloudflare Workers AI returned HTTP {status}{suffix}{hint}"
            )
        batches.append(parse_cloudflare_vectors(body, expected_rows=len(batch), dim=dim))
    return np.concatenate(batches, axis=0).astype(np.float32)


# --- sample selection -----------------------------------------------------


def _stored_vectors(records: Sequence[dict[str, Any]], rows: int, dim: int) -> np.ndarray | None:
    """Stack the exported ``query_vector`` column, or return None when it is unusable."""
    if rows == 0:
        return None
    try:
        matrix = np.asarray(
            [np.asarray(record.get("query_vector"), dtype=np.float32) for record in records],
            dtype=np.float32,
        )
    except (TypeError, ValueError):
        return None
    if matrix.shape != (rows, dim):
        return None
    return matrix


def _select_queries(
    directory: Path,
    chunks_df: pd.DataFrame,
    *,
    sample_size: int,
    seed: int,
    dim: int,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[frozenset[int], ...], np.ndarray | None]:
    """Take the seeded self-retrieval queries, from the export when it exists."""
    cases_path = directory / CASES_FILENAME
    if cases_path.is_file():
        frame = pd.read_parquet(cases_path)
        if frame.empty:
            raise ValueError(f"{CASES_FILENAME} holds no self-retrieval queries")
        exported = frame.to_dict("records")
        order = np.random.default_rng(seed).permutation(len(exported))[
            : min(sample_size, len(exported))
        ]
        selected = [exported[int(position)] for position in order]
        queries = tuple(str(record["query"]) for record in selected)
        relevant = tuple(
            frozenset(int(value) for value in record["relevant_tmdb_ids"]) for record in selected
        )
        stored = _stored_vectors(selected, len(selected), dim)
    else:
        cases = build_self_retrieval_cases(chunks_df, count=sample_size, seed=seed)
        selected = cases
        queries = tuple(str(case["query"]) for case in selected)
        relevant = tuple(frozenset(case["relevant_tmdb_ids"]) for case in selected)
        stored = None
    if not queries:
        raise ValueError("the parity sample holds no queries")
    return queries, tuple(build_query_text(query) for query in queries), relevant, stored


def select_sample(
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    *,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    dim: int = DEFAULT_EMBEDDING_DIM,
) -> ParitySample:
    """Select the reproducible query and document sample and the corpus index it needs."""
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    directory = Path(artifacts_dir)
    missing = [
        name for name in (CHUNKS_FILENAME, EMBEDDINGS_FILENAME) if not (directory / name).is_file()
    ]
    if missing:
        raise ValueError(f"artifacts missing from {directory}: {', '.join(missing)}")
    chunks_df = pd.read_parquet(directory / CHUNKS_FILENAME)
    if chunks_df.empty:
        raise ValueError(f"{CHUNKS_FILENAME} holds no chunks")
    matrix = np.asarray(np.load(directory / EMBEDDINGS_FILENAME), dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(chunks_df):
        raise ValueError(
            f"corpus embeddings {matrix.shape} do not match {len(chunks_df)} chunks in "
            f"{EMBEDDINGS_FILENAME}"
        )
    if matrix.shape[1] != dim:
        raise ValueError(
            f"corpus vectors are {matrix.shape[1]}-dimensional, the parity gate compares "
            f"{dim}-dimensional vectors"
        )

    records = chunks_df.to_dict("records")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))[: min(sample_size, len(records))]
    document_indices = tuple(int(position) for position in order)
    document_texts = tuple(
        build_document_text(str(records[index]["text"]), records[index].get("title"))
        for index in document_indices
    )
    document_tmdb_ids = tuple(int(records[index]["tmdb_id"]) for index in document_indices)

    queries, query_texts, relevant, stored_queries = _select_queries(
        directory, chunks_df, sample_size=sample_size, seed=seed, dim=dim
    )
    return ParitySample(
        queries=queries,
        query_texts=query_texts,
        relevant_tmdb_ids=relevant,
        document_texts=document_texts,
        document_indices=document_indices,
        document_tmdb_ids=document_tmdb_ids,
        chunks_df=chunks_df,
        corpus_embeddings=matrix,
        stored_query_vectors=stored_queries,
        stored_document_vectors=matrix[list(document_indices)],
        seed=seed,
    )


def local_model_name(
    *, encoder: TextEncoder | None = None, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
) -> str:
    """The local embedder identity: from the encoder, else from the exported metrics."""
    if encoder is not None:
        return str(encoder.name)
    metrics_path = Path(artifacts_dir) / METRICS_FILENAME
    if metrics_path.is_file():
        index = json.loads(metrics_path.read_text(encoding="utf-8")).get("index")
        name = index.get("embedder_name") if isinstance(index, dict) else None
        if isinstance(name, str) and name:
            return name
    return UNKNOWN_LOCAL_MODEL


# --- comparison -----------------------------------------------------------


def _require_matrix(matrix: Any, expected_rows: int, dim: int, name: str) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.float32)
    if array.shape != (expected_rows, dim):
        raise ValueError(
            f"{name} vectors have shape {array.shape}, expected ({expected_rows}, {dim})"
        )
    return array


def local_vectors(
    sample: ParitySample,
    *,
    encoder: TextEncoder | None = None,
    skip_local: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Local query and document vectors: re-encoded, or reused from the artifacts."""
    dim = sample.corpus_embeddings.shape[1]
    if skip_local:
        if sample.stored_query_vectors is None:
            raise ValueError(
                f"--skip-local needs the query vectors exported in {CASES_FILENAME}; "
                "they are missing or do not match the sample"
            )
        return (
            _require_matrix(sample.stored_query_vectors, len(sample.queries), dim, "stored query"),
            _require_matrix(
                sample.stored_document_vectors,
                len(sample.document_texts),
                dim,
                "stored document",
            ),
        )
    active = encoder if encoder is not None else _default_encoder()
    queries = embed_texts(active, list(sample.query_texts), batch_size=batch_size)
    documents = embed_texts(active, list(sample.document_texts), batch_size=batch_size)
    return queries, documents


def _default_encoder(device: str | None = None) -> TextEncoder:
    """The real local encoder, constructed lazily so a dry run imports nothing heavy."""
    from ml_movie_data.rag.embedder import EmbeddingGemmaEncoder

    return EmbeddingGemmaEncoder(device=device)


def row_cosines(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Cosine similarity between matching rows of two equally shaped matrices."""
    first = np.asarray(left, dtype=np.float64)
    second = np.asarray(right, dtype=np.float64)
    if first.shape != second.shape:
        raise ValueError(f"cannot compare {first.shape} with {second.shape}")
    if first.ndim != 2:
        raise ValueError("cosine comparison needs two matrices")
    numerator = np.sum(first * second, axis=1)
    denominator = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    denominator = np.where(denominator == 0.0, 1.0, denominator)
    return numerator / denominator


def compare_top_k(
    local_ids: Sequence[int],
    workers_ids: Sequence[int],
    *,
    min_matches: int = GATE_MIN_TOP_K_MATCHES,
) -> dict[str, Any]:
    """Agree when at least `min_matches` of the top-k ``tmdb_id`` values coincide."""
    left = [int(value) for value in local_ids]
    right = [int(value) for value in workers_ids]
    matches = sum((Counter(left) & Counter(right)).values())
    return {
        "matches": matches,
        "k": max(len(left), len(right)),
        "min_matches": min_matches,
        "local_ids": left,
        "workers_ids": right,
        "passed": bool(matches >= min_matches),
    }


def check_thresholds(
    mean_cosine: float,
    min_cosine: float,
    agreement_rate: float,
    *,
    min_mean_cosine: float = GATE_MEAN_COSINE,
    min_min_cosine: float = GATE_MIN_COSINE,
    min_agreement: float = GATE_MIN_TOP_K_AGREEMENT,
) -> dict[str, Any]:
    """Fail-closed arithmetic over the three thresholds, naming every unmet one."""
    failed: list[str] = []
    # A NaN metric makes every comparison below False, so check finiteness first.
    if not (np.isfinite(mean_cosine) and np.isfinite(min_cosine) and np.isfinite(agreement_rate)):
        failed.append("non_finite_metric")
    if mean_cosine < min_mean_cosine:
        failed.append("mean_cosine")
    if min_cosine < min_min_cosine:
        failed.append("min_cosine")
    if agreement_rate < min_agreement:
        failed.append("top_k_agreement")
    return {
        "passed": not failed,
        "failed_thresholds": failed,
        "mean_cosine": float(mean_cosine),
        "min_cosine": float(min_cosine),
        "agreement_rate": float(agreement_rate),
        "min_mean_cosine": float(min_mean_cosine),
        "min_min_cosine": float(min_min_cosine),
        "min_agreement": float(min_agreement),
    }


def _preview(text: str, limit: int = LABEL_PREVIEW_CHARS) -> str:
    flat = " ".join(str(text).split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 3] + "..."


def _sample_labels(sample: ParitySample) -> list[dict[str, Any]]:
    """Human-readable identity of each compared text, in cosine order."""
    labels: list[dict[str, Any]] = [
        {"kind": "query", "index": index, "label": _preview(query)}
        for index, query in enumerate(sample.queries)
    ]
    labels.extend(
        {"kind": "document", "index": index, "tmdb_id": tmdb_id, "label": f"tmdb_id {tmdb_id}"}
        for index, tmdb_id in enumerate(sample.document_tmdb_ids)
    )
    return labels


def evaluate_parity(
    *,
    sample: ParitySample,
    local_query_vectors: np.ndarray,
    local_document_vectors: np.ndarray,
    workers_query_vectors: np.ndarray,
    workers_document_vectors: np.ndarray,
    local_model: str,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Compare both vector sets and decide the gate; writes and raises nothing."""
    dim = sample.corpus_embeddings.shape[1]
    query_count = len(sample.queries)
    document_count = len(sample.document_texts)
    local_queries = _require_matrix(local_query_vectors, query_count, dim, "local query")
    local_documents = _require_matrix(local_document_vectors, document_count, dim, "local document")
    workers_queries = _require_matrix(workers_query_vectors, query_count, dim, "Cloudflare query")
    workers_documents = _require_matrix(
        workers_document_vectors, document_count, dim, "Cloudflare document"
    )

    cosines = np.concatenate(
        [
            row_cosines(local_queries, workers_queries),
            row_cosines(local_documents, workers_documents),
        ]
    )
    labels = _sample_labels(sample)

    index = RagIndex(chunks_df=sample.chunks_df, embeddings=sample.corpus_embeddings)
    agreement: list[dict[str, Any]] = []
    for position in range(query_count):
        local_ids = [hit["tmdb_id"] for hit in index.search(local_queries[position], k=GATE_TOP_K)]
        workers_ids = [
            hit["tmdb_id"] for hit in index.search(workers_queries[position], k=GATE_TOP_K)
        ]
        agreement.append(
            compare_top_k(local_ids, workers_ids) | {"query": _preview(sample.queries[position])}
        )
    passed_queries = sum(1 for result in agreement if result["passed"])
    agreement_rate = passed_queries / query_count if query_count else 0.0

    mean_cosine = float(np.mean(cosines))
    min_cosine = float(np.min(cosines))
    verdict = check_thresholds(mean_cosine, min_cosine, agreement_rate)

    failing_samples = [
        {**labels[position], "cosine": float(cosine)}
        for position, cosine in enumerate(cosines)
        if float(cosine) < GATE_MIN_COSINE
    ]
    failing_samples.extend(
        {
            "kind": "query",
            "index": position,
            "label": result["query"],
            "matches": result["matches"],
            "local_ids": result["local_ids"],
            "workers_ids": result["workers_ids"],
        }
        for position, result in enumerate(agreement)
        if not result["passed"]
    )
    worst = [
        {**labels[position], "cosine": float(cosines[position])}
        for position in np.argsort(cosines)[:WORST_SAMPLE_COUNT]
    ]

    return {
        "generated_at": generated_at or datetime.now(UTC).isoformat(),
        "models": {"local": local_model, "cloudflare": CLOUDFLARE_MODEL_ID},
        "sample": {
            "queries": query_count,
            "documents": document_count,
            "total": query_count + document_count,
            "seed": sample.seed,
        },
        "cosine": {"mean": round(mean_cosine, 6), "min": round(min_cosine, 6)},
        "top_k": {
            "k": GATE_TOP_K,
            "min_matches": GATE_MIN_TOP_K_MATCHES,
            "agreement_rate": round(agreement_rate, 6),
            "passed_queries": passed_queries,
            "total_queries": query_count,
        },
        "thresholds": {
            "mean_cosine": GATE_MEAN_COSINE,
            "min_cosine": GATE_MIN_COSINE,
            "top_k_agreement": GATE_MIN_TOP_K_AGREEMENT,
            "k": GATE_TOP_K,
            "min_matches": GATE_MIN_TOP_K_MATCHES,
        },
        "failing_samples": failing_samples[:MAX_REPORTED_SAMPLES],
        "worst_samples": worst,
        "failed_thresholds": verdict["failed_thresholds"],
        "passed": verdict["passed"],
    }


# --- artifacts and CLI ----------------------------------------------------


def write_artifact(out: Path, report: dict[str, Any]) -> Path:
    """Write the parity artifact that other tools read as evidence."""
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def render_report(report: dict[str, Any]) -> str:
    """Render the compact human report; ASCII-safe for Windows consoles."""
    top_k = report["top_k"]
    thresholds = report["thresholds"]
    lines = [
        "Cloudflare embeddinggemma-2 parity gate",
        f"  local model:       {report['models']['local']}",
        f"  cloudflare model:  {report['models']['cloudflare']}",
        f"  samples:           {report['sample']['queries']} queries + "
        f"{report['sample']['documents']} documents = {report['sample']['total']}",
        f"  mean cosine:       {report['cosine']['mean']:.6f} (>= {thresholds['mean_cosine']})",
        f"  min cosine:        {report['cosine']['min']:.6f} (>= {thresholds['min_cosine']})",
        f"  top-{top_k['k']} agreement:   {top_k['agreement_rate']:.6f} "
        f"(>= {thresholds['top_k_agreement']}, >= {top_k['min_matches']}/{top_k['k']} ids "
        f"per query)",
        f"  gate:              {'passed' if report['passed'] else 'failed'}",
    ]
    if not report["passed"]:
        lines.append(f"  failed thresholds: {', '.join(report['failed_thresholds'])}")
        if report["worst_samples"]:
            lines.append("  worst samples:")
            for sample in report["worst_samples"]:
                lines.append(
                    f"    - {sample['label']} ({sample['kind']}) cosine {sample['cosine']}"
                )
    return "\n".join(lines).encode("ascii", "replace").decode("ascii")


def render_plan(sample: ParitySample, *, artifacts_dir: Path, out: Path) -> str:
    """Render the dry-run plan: what would be sampled, batched and written."""
    total = len(sample.queries) + len(sample.document_texts)
    batches = -(-total // MAX_BATCH_TEXTS)
    lines = [
        "Cloudflare embeddinggemma-2 parity gate (dry run: no request is made and no "
        "credentials are needed)",
        f"  artifacts:         {artifacts_dir}",
        f"  queries:           {len(sample.queries)}",
        f"  documents:         {len(sample.document_texts)}",
        f"  seed:              {sample.seed}",
        f"  local model:       {local_model_name(artifacts_dir=artifacts_dir)}",
        f"  cloudflare model:  {CLOUDFLARE_MODEL_ID}",
        "  endpoint:          "
        + ENDPOINT_TEMPLATE.format(account_id="{account_id}", model_id=CLOUDFLARE_MODEL_ID),
        f"  requests:          {batches} batch(es) of at most {MAX_BATCH_TEXTS} texts",
        f"  thresholds:        mean cosine >= {GATE_MEAN_COSINE}, min cosine >= "
        f"{GATE_MIN_COSINE}, top-{GATE_TOP_K} agreement >= {GATE_MIN_TOP_K_AGREEMENT} "
        f"(>= {GATE_MIN_TOP_K_MATCHES}/{GATE_TOP_K} ids per query)",
        f"  artifact on pass:  {out}",
    ]
    return "\n".join(lines).encode("ascii", "replace").decode("ascii")


def run_parity_gate(
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    *,
    out: Path = DEFAULT_OUT_PATH,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    skip_local: bool = False,
    encoder: TextEncoder | None = None,
    transport: HttpTransport | Callable[..., tuple[int, bytes]] | None = None,
    account_id: str | None = None,
    token: str | None = None,
    seed: int = DEFAULT_SEED,
    token_env: str = TOKEN_ENV_VAR,
    write: bool = True,
) -> dict[str, Any]:
    """Run the gate end to end: write the artifact only when every threshold holds."""
    resolved_account_id = resolve_account_id(account_id)
    resolved_token = resolve_token(token, name=token_env)
    sample = select_sample(artifacts_dir, sample_size=sample_size, seed=seed)
    local_queries, local_documents = local_vectors(sample, encoder=encoder, skip_local=skip_local)
    workers_queries = embed_with_workers_ai(
        sample.query_texts,
        account_id=resolved_account_id,
        token=resolved_token,
        transport=transport,
    )
    workers_documents = embed_with_workers_ai(
        sample.document_texts,
        account_id=resolved_account_id,
        token=resolved_token,
        transport=transport,
    )
    report = evaluate_parity(
        sample=sample,
        local_query_vectors=local_queries,
        local_document_vectors=local_documents,
        workers_query_vectors=workers_queries,
        workers_document_vectors=workers_documents,
        local_model=local_model_name(
            encoder=None if skip_local else encoder, artifacts_dir=artifacts_dir
        ),
    )
    if not report["passed"]:
        raise ParityGateError(report)
    if write:
        write_artifact(out, report)
    return report


def main(
    argv: list[str] | None = None,
    *,
    transport: HttpTransport | Callable[..., tuple[int, bytes]] | None = None,
    encoder: TextEncoder | None = None,
) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the local google/embeddinggemma-2 vectors with Cloudflare Workers AI "
            "@cf/google/embeddinggemma-2 and fail closed on any threshold"
        )
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Directory holding rag_chunks.parquet, rag_embeddings.npy and rag_eval_cases.parquet",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Queries and documents to sample per source (default: 200)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Parity artifact written only when the gate passes",
    )
    parser.add_argument(
        "--device", default=None, help="torch device for the local encoder, e.g. cuda or cpu"
    )
    parser.add_argument(
        "--skip-local",
        action="store_true",
        help="Reuse the vectors stored in the artifacts instead of re-encoding locally",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Select the sample and print the plan; no request, no credentials needed",
    )
    parser.add_argument(
        "--token-env",
        default=os.environ.get(TOKEN_ENV_NAME_VAR, TOKEN_ENV_VAR),
        help=(
            "Name of the environment variable holding the Workers AI token "
            f"(default: ${TOKEN_ENV_VAR}, or ${TOKEN_ENV_NAME_VAR} if set)"
        ),
    )
    args = parser.parse_args(argv)

    if args.dry_run:
        sample = select_sample(args.artifacts_dir, sample_size=args.sample_size)
        print(render_plan(sample, artifacts_dir=args.artifacts_dir, out=args.out))
        return

    loaded = load_environment()
    if loaded:
        print("Loaded environment from: " + ", ".join(str(path) for path in loaded))
    try:
        if encoder is None and not args.skip_local:
            encoder = _default_encoder(device=args.device)
        report = run_parity_gate(
            args.artifacts_dir,
            out=args.out,
            sample_size=args.sample_size,
            skip_local=args.skip_local,
            encoder=encoder,
            transport=transport,
            token_env=args.token_env,
        )
    except ParityGateError as error:
        print(render_report(error.report))
        raise SystemExit("Cloudflare parity gate failed") from None
    except SystemExit:
        raise
    except Exception as exc:  # CLI boundary: one clean line, never a traceback
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(render_report(report))
    print(f"Artifact: {args.out}")


if __name__ == "__main__":
    main()
