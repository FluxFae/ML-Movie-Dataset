"""Neon pgvector loading for the Plot RAG index.

A generation is written under its own name and only then promoted through an
alias, so a failed or partial load never becomes the live index.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

RAG_SCHEMA_VERSION = "1"
DEFAULT_ALIAS = "mmd-prod"
DEFAULT_BATCH_SIZE = 256

GENERATION_COLUMNS = (
    "generation",
    "embedder_name",
    "embedder_dim",
    "document_count",
    "chunk_count",
    "content_hash",
    "origin_counts",
    "distance_metric",
    "schema_version",
    "chunk_target_chars",
    "chunk_overlap_chars",
    "top_n",
    "created_at",
)
GENERATION_WRITE_COLUMNS = GENERATION_COLUMNS[:-1]

CHUNK_COLUMNS = (
    "generation",
    "tmdb_id",
    "chunk_ordinal",
    "chunk_count",
    "origin",
    "title",
    "year",
    "plot_source",
    "plot_license",
    "text",
    "embedding",
)

REQUIRED_CHUNK_FRAME_COLUMNS = ("tmdb_id", "chunk_ordinal", "chunk_count", "origin", "text")
OPTIONAL_CHUNK_FRAME_COLUMNS = ("title", "year", "plot_source", "plot_license")

_IDENTIFIER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")

INSERT_GENERATION_SQL = (
    f"INSERT INTO rag_index_generation ({', '.join(GENERATION_WRITE_COLUMNS)}) "
    f"VALUES ({', '.join(['%s'] * len(GENERATION_WRITE_COLUMNS))})"
)
INSERT_CHUNKS_SQL = (
    f"INSERT INTO rag_chunk_vector ({', '.join(CHUNK_COLUMNS)}) "
    f"VALUES ({', '.join(['%s'] * (len(CHUNK_COLUMNS) - 1))}, %s::vector)"
)
DELETE_GENERATION_SQL = "DELETE FROM rag_index_generation WHERE generation = %s"
UPSERT_ALIAS_SQL = (
    "INSERT INTO rag_index_alias (alias, generation) VALUES (%s, %s) "
    "ON CONFLICT (alias) DO UPDATE SET generation = EXCLUDED.generation, updated_at = NOW()"
)


def format_vector(values: Sequence[float] | np.ndarray) -> str:
    """Render a pgvector literal such as ``[1.5,-2,0]``."""
    return "[" + ",".join(f"{float(value):g}" for value in values) + "]"


def _validate_identifier(value: str, kind: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER_RE.match(value):
        raise ValueError(
            f"{kind} must match {_IDENTIFIER_RE.pattern} (lowercase letters, digits, '-', '_')"
        )
    return value


def build_generation_record(
    chunks_df: pd.DataFrame,
    *,
    generation: str,
    embedder_name: str,
    embedder_dim: int,
    content_hash: str,
    chunk_target_chars: int = 0,
    chunk_overlap_chars: int = 0,
    top_n: int = 0,
) -> dict[str, Any]:
    """Describe one index generation from its chunk table."""
    _validate_identifier(generation, "generation")
    if not chunks_df.empty and "origin" not in chunks_df.columns:
        raise ValueError("chunks are missing the 'origin' column")
    if embedder_dim <= 0:
        raise ValueError("embedder_dim must be positive")
    origins = chunks_df["origin"].value_counts().to_dict() if not chunks_df.empty else {}
    return {
        "generation": generation,
        "embedder_name": embedder_name,
        "embedder_dim": int(embedder_dim),
        "document_count": int(chunks_df["tmdb_id"].nunique()) if not chunks_df.empty else 0,
        "chunk_count": int(len(chunks_df)),
        "content_hash": content_hash,
        "origin_counts": {str(key): int(value) for key, value in origins.items()},
        "distance_metric": "cosine",
        "schema_version": RAG_SCHEMA_VERSION,
        "chunk_target_chars": int(chunk_target_chars),
        "chunk_overlap_chars": int(chunk_overlap_chars),
        "top_n": int(top_n),
        "created_at": None,
    }


def _batched(rows: list[tuple[Any, ...]], size: int) -> Iterable[list[tuple[Any, ...]]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def _chunk_rows(
    generation: str, chunks_df: pd.DataFrame, embeddings: np.ndarray
) -> list[tuple[Any, ...]]:
    missing = [column for column in REQUIRED_CHUNK_FRAME_COLUMNS if column not in chunks_df.columns]
    if missing:
        raise ValueError(f"chunks are missing required columns: {missing}")
    optional = {
        column: chunks_df[column].tolist()
        if column in chunks_df.columns
        else [None] * len(chunks_df)
        for column in OPTIONAL_CHUNK_FRAME_COLUMNS
    }
    rows: list[tuple[Any, ...]] = []
    for position, row in enumerate(chunks_df.to_dict("records")):
        year = optional["year"][position]
        rows.append(
            (
                generation,
                int(row["tmdb_id"]),
                int(row["chunk_ordinal"]),
                int(row["chunk_count"]),
                str(row["origin"]),
                optional["title"][position],
                None if year is None or pd.isna(year) else int(year),
                optional["plot_source"][position],
                optional["plot_license"][position],
                str(row["text"]),
                format_vector(embeddings[position]),
            )
        )
    return rows


def _generation_params(record: dict[str, Any]) -> tuple[Any, ...]:
    """Render the generation row, sending JSONB columns as JSON text."""
    params: list[Any] = []
    for column in GENERATION_WRITE_COLUMNS:
        value = record[column]
        if isinstance(value, dict):
            value = json.dumps(value, sort_keys=True)
        params.append(value)
    return tuple(params)


def load_index(
    connection: Any,
    generation_record: dict[str, Any],
    chunks_df: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    alias: str = DEFAULT_ALIAS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    replace: bool = False,
    verify_before_commit: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Write one generation, its chunk vectors, promote the alias, then commit.

    ``verify_before_commit`` runs after the alias UPSERT and before the commit, so
    a callback that raises keeps the promotion (and the whole generation) out of
    every other reader's view.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    generation = _validate_identifier(generation_record["generation"], "generation")
    _validate_identifier(alias, "alias")
    if chunks_df.empty:
        raise ValueError("refusing to load an empty chunk table")

    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("embeddings must be a 2-d array")
    if matrix.shape[0] != len(chunks_df):
        raise ValueError(
            f"embedding row count {matrix.shape[0]} does not match {len(chunks_df)} chunks"
        )
    declared_dim = int(generation_record["embedder_dim"])
    if matrix.shape[1] != declared_dim:
        raise ValueError(
            f"embedding dimension {matrix.shape[1]} does not match the declared dimension "
            f"{declared_dim}"
        )

    rows = _chunk_rows(generation, chunks_df, matrix)
    with connection.cursor() as cursor:
        if replace:
            cursor.execute(DELETE_GENERATION_SQL, (generation,))
        cursor.execute(
            INSERT_GENERATION_SQL,
            _generation_params(generation_record),
        )
        for batch in _batched(rows, batch_size):
            cursor.executemany(INSERT_CHUNKS_SQL, batch)
        cursor.execute(UPSERT_ALIAS_SQL, (alias, generation))
    if verify_before_commit is not None:
        verify_before_commit(connection)
    connection.commit()

    return {
        "generation": generation,
        "alias": alias,
        "embedder_name": generation_record["embedder_name"],
        "content_hash": generation_record["content_hash"],
        "chunks_written": len(rows),
        "documents": int(generation_record["document_count"]),
        "replaced": bool(replace),
    }
