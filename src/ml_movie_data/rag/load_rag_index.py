"""Load the exported Plot RAG artifacts into the Neon pgvector database.

A load is all-or-nothing from the reader's point of view: the schema is applied
first, the generation is written under its own name, the alias is promoted, and a
live cosine query proves the alias answers before the promotion is committed. A
generation that fails the gate is never promoted.
The connection string comes from ``DATABASE_URL`` (or ``--dsn``) and is never
stored in the repository.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_movie_data.rag.neon_loader import (
    DEFAULT_BATCH_SIZE,
    build_generation_record,
    format_vector,
    load_index,
)

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parents[3] / "artifacts" / "rag"
REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = Path(__file__).with_name("rag_schema.sql")
REQUIRED_ARTIFACTS = ("rag_chunks.parquet", "rag_embeddings.npy", "rag_metrics.json")
DSN_ENV_VAR = "DATABASE_URL"
ENV_FILE_CANDIDATES = (".env.local", ".env")
MIN_SELF_SIMILARITY = 0.9999
VERIFY_LIMIT = 5

_POSTGRES_DSN_RE = re.compile(r"^postgres(?:ql)?://")

VERIFY_SQL = (
    "SELECT c.tmdb_id, c.chunk_ordinal, c.title, c.text, "
    "1 - (c.embedding <=> %s::vector) AS similarity "
    "FROM rag_chunk_vector AS c "
    "JOIN rag_index_alias AS a ON a.generation = c.generation "
    "WHERE a.alias = %s "
    "ORDER BY c.embedding <=> %s::vector "
    "LIMIT %s"
)


def local_env_paths(base_dir: Path | None = None) -> list[Path]:
    """Return the dotenv files present in ``base_dir`` (default: the cwd), in load order."""
    root = Path(base_dir) if base_dir is not None else Path.cwd()
    return [root / name for name in ENV_FILE_CANDIDATES if (root / name).is_file()]


def _display_path(path: Path) -> str:
    """Render a path relative to the checkout when it lives inside it, absolute otherwise."""
    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(candidate)


def _shadowed_keys(path: Path) -> list[str]:
    """Return the keys a dotenv file defines that the environment already holds."""
    from dotenv import dotenv_values

    return [key for key in dotenv_values(path) if key in os.environ]


def load_environment(
    *,
    base_dir: Path | None = None,
    explicit: Path | None = None,
    shadowed: list[tuple[str, Path]] | None = None,
) -> list[Path]:
    """Load the local dotenv files, keeping already-exported variables authoritative.

    Files load in ``ENV_FILE_CANDIDATES`` order and the first value wins, so a later
    file can never correct an earlier one. When ``shadowed`` is given, every ignored
    key is appended with the file that tried to set it, so the caller can say so
    instead of silently keeping the older value.
    """
    from dotenv import load_dotenv

    def load_one(path: Path) -> None:
        if shadowed is not None:
            shadowed.extend((key, path) for key in _shadowed_keys(path))
        load_dotenv(path, override=False)

    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise ValueError(f"env file {str(path)!r} does not exist")
        load_one(path)
        return [path]
    loaded = local_env_paths(base_dir)
    if not loaded and base_dir is None:
        loaded = local_env_paths(REPO_ROOT)
    for path in loaded:
        load_one(path)
    return loaded


def environment_report_lines(
    loaded: Sequence[Path], shadowed: Sequence[tuple[str, Path]]
) -> list[tuple[str, bool]]:
    """Return the dotenv report as ``(message, goes_to_stderr)`` pairs, never a value."""
    lines: list[tuple[str, bool]] = []
    if loaded:
        rendered = ", ".join(_display_path(path) for path in loaded)
        lines.append((f"Loaded environment from: {rendered}", False))
    for key, path in shadowed:
        lines.append(
            (
                f"warning: {key} from {_display_path(path)} was ignored because the "
                "environment already sets it",
                True,
            )
        )
    return lines


def resolve_dsn(explicit: str | None = None) -> str:
    """Return the connection string from the argument or ``DATABASE_URL``."""
    dsn = (explicit or os.environ.get(DSN_ENV_VAR, "")).strip()
    if not dsn:
        raise ValueError(
            f"no connection string: set {DSN_ENV_VAR} or pass --dsn "
            "(the Neon connection string is a secret, never commit it)"
        )
    if not _POSTGRES_DSN_RE.match(dsn):
        raise ValueError(
            "connection string must be a postgres:// or postgresql:// URL "
            "(the value is a secret, so it is never echoed back)"
        )
    return dsn


def _connect(dsn: str) -> Any:
    try:
        import psycopg
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency error path
        raise RuntimeError("psycopg is not installed; run `uv sync --extra rag`") from exc
    return psycopg.connect(dsn)


def apply_schema(connection: Any) -> None:
    """Execute the versioned pgvector schema, which is idempotent."""
    with connection.cursor() as cursor:
        cursor.execute(SCHEMA_PATH.read_text(encoding="utf-8"))
    connection.commit()


def read_artifacts(artifacts_dir: Path) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Read the exported chunks, embeddings, and index identity."""
    directory = Path(artifacts_dir)
    missing = [name for name in REQUIRED_ARTIFACTS if not (directory / name).exists()]
    if missing:
        raise ValueError(f"artifacts missing from {directory}: {', '.join(missing)}")
    chunks_df = pd.read_parquet(directory / "rag_chunks.parquet")
    embeddings = np.load(directory / "rag_embeddings.npy")
    metrics = json.loads((directory / "rag_metrics.json").read_text(encoding="utf-8"))
    index = metrics.get("index")
    if not isinstance(index, dict):
        raise ValueError("rag_metrics.json is missing the 'index' block")
    return chunks_df, np.asarray(embeddings, dtype=np.float32), index


def _validate_shapes(
    chunks_df: pd.DataFrame, embeddings: np.ndarray, index: dict[str, Any]
) -> None:
    if chunks_df.empty:
        raise ValueError("refusing to load an empty chunk table")
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks_df):
        raise ValueError(
            f"embedding rows {embeddings.shape[0] if embeddings.ndim == 2 else 'n/a'} "
            f"do not match {len(chunks_df)} chunks"
        )
    declared_dim = int(index["embedder_dim"])
    if embeddings.shape[1] != declared_dim:
        raise ValueError(
            f"embedding dimension {embeddings.shape[1]} does not match the declared "
            f"dimension {declared_dim}"
        )


def verify_index(
    connection: Any,
    *,
    alias: str,
    query_vector: np.ndarray,
    expected_tmdb_id: int | None = None,
    limit: int = VERIFY_LIMIT,
) -> dict[str, Any]:
    """Run a live cosine query through the alias and prove the loaded vectors answer."""
    vector_literal = format_vector(query_vector)
    with connection.cursor() as cursor:
        cursor.execute(VERIFY_SQL, (vector_literal, alias, vector_literal, limit))
        rows = list(cursor.fetchall())
    if not rows:
        raise ValueError(f"alias {alias!r} returned no vectors; the load did not promote it")
    similarities = [float(row[4]) for row in rows]
    if any(similarity < -1.0001 or similarity > 1.0001 for similarity in similarities):
        raise ValueError(f"cosine similarity out of range for alias {alias!r}: {similarities}")
    top = max(rows, key=lambda row: float(row[4]))
    top_tmdb_id = int(top[0])
    top_similarity = float(top[4])
    if top_similarity < MIN_SELF_SIMILARITY:
        raise ValueError(
            f"live self-retrieval failed: top similarity {top_similarity} is below the "
            f"{MIN_SELF_SIMILARITY} floor (the stored vectors do not match the artifacts)"
        )
    if expected_tmdb_id is not None and top_tmdb_id != expected_tmdb_id:
        raise ValueError(
            f"live self-retrieval failed: expected tmdb_id {expected_tmdb_id} but the nearest "
            f"chunk is {top_tmdb_id} at similarity {top_similarity}"
        )
    return {
        "alias": alias,
        "hit_count": len(rows),
        "top_tmdb_id": top_tmdb_id,
        "top_similarity": round(top_similarity, 6),
        "self_retrieval_ok": True,
    }


def load_from_artifacts(
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    *,
    dsn: str,
    generation: str | None = None,
    alias: str | None = None,
    replace: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    connect: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Apply the schema, write one generation, promote the alias, verify before commit."""
    chunks_df, embeddings, index = read_artifacts(artifacts_dir)
    _validate_shapes(chunks_df, embeddings, index)
    generation_name = generation or str(index["generation"])
    alias_name = alias or str(index["alias"])
    record = build_generation_record(
        chunks_df,
        generation=generation_name,
        embedder_name=str(index["embedder_name"]),
        embedder_dim=int(index["embedder_dim"]),
        content_hash=str(index["content_hash"]),
        chunk_target_chars=int(index.get("chunk_target_chars", 0)),
        chunk_overlap_chars=int(index.get("chunk_overlap_chars", 0)),
        top_n=int(index.get("top_n", 0)),
    )

    own_connection = connect is None
    connection = (connect or _connect)(dsn)
    verified: list[dict[str, Any]] = []

    def verify_before_commit(gate_connection: Any) -> None:
        """Prove the promoted alias answers, inside the promotion's transaction."""
        verified.append(
            verify_index(
                gate_connection,
                alias=alias_name,
                query_vector=embeddings[0],
                expected_tmdb_id=int(chunks_df.iloc[0]["tmdb_id"]),
            )
        )

    try:
        apply_schema(connection)
        written = load_index(
            connection,
            record,
            chunks_df,
            embeddings,
            alias=alias_name,
            batch_size=batch_size,
            replace=replace,
            verify_before_commit=verify_before_commit,
        )
    finally:
        if own_connection:
            connection.close()
    return {
        **written,
        "embedder_dim": int(index["embedder_dim"]),
        "embedder_name": str(index["embedder_name"]),
        "verify": verified[0],
    }


def render_load_report(report: dict[str, Any]) -> str:
    """Render the load outcome and its live evidence for the CLI."""
    verify = report["verify"]
    return "\n".join(
        [
            "Plot RAG load",
            f"  generation:      {report['generation']}"
            + (" (replaced)" if report.get("replaced") else ""),
            f"  alias:           {report['alias']}",
            f"  chunks written:  {report['chunks_written']}",
            f"  documents:       {report['documents']}",
            f"  content hash:    {report['content_hash']}",
            "Live self-retrieval gate",
            f"  hits:            {verify['hit_count']} through alias {verify['alias']}",
            f"  top match:       tmdb_id {verify['top_tmdb_id']} "
            f"at cosine {verify['top_similarity']}",
            f"  gate:            {'passed' if verify['self_retrieval_ok'] else 'failed'}",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load the exported Plot RAG artifacts into Neon pgvector"
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Directory holding rag_chunks.parquet, rag_embeddings.npy and rag_metrics.json",
    )
    parser.add_argument("--dsn", default=None, help=f"Connection string (default: ${DSN_ENV_VAR})")
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Dotenv file to load (default: .env.local, then .env, from the working directory)",
    )
    parser.add_argument("--generation", default=None, help="Generation name (default: metrics)")
    parser.add_argument("--alias", default=None, help="Alias to promote (default: metrics)")
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Rows per executemany batch"
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Delete the generation first, allowing a re-run of the same name",
    )
    parser.add_argument(
        "--schema-only",
        action="store_true",
        help="Apply the pgvector schema and exit without loading artifacts",
    )
    args = parser.parse_args()
    try:
        _run(args)
    except SystemExit:
        raise
    except Exception as exc:  # CLI boundary: one clean line, never a traceback
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def _run(args: argparse.Namespace) -> None:
    shadowed: list[tuple[str, Path]] = []
    loaded = load_environment(explicit=args.env_file, shadowed=shadowed)
    for message, to_stderr in environment_report_lines(loaded, shadowed):
        print(message, file=sys.stderr if to_stderr else sys.stdout)
    dsn = resolve_dsn(args.dsn)
    if args.schema_only:
        connection = _connect(dsn)
        try:
            apply_schema(connection)
        finally:
            connection.close()
        print(f"Applied {SCHEMA_PATH.name} to the configured database")
        return

    report = load_from_artifacts(
        args.artifacts_dir,
        dsn=dsn,
        generation=args.generation,
        alias=args.alias,
        replace=args.replace,
        batch_size=args.batch_size,
    )
    print(render_load_report(report))


if __name__ == "__main__":
    main()
