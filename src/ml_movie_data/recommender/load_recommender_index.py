"""Load the precomputed item-to-item recommender exports into PostgreSQL.

The published artifact is two Parquet tables; this module owns the one the site reads on
every movie page. It validates the export before it touches the database, writes in
batches, verifies the row count inside the same transaction, and only then commits, so a
bad load leaves the previous content untouched.

The connection string follows the same rule as the RAG loader: ``DATABASE_URL`` from the
environment or ``--dsn``, a ``.env.local`` file authored by a human, and it is never
echoed back.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

SCHEMA_PATH = Path(__file__).with_name("neon_schema.sql")
ARTIFACT_NAME = "movie_item_recommendations.parquet"
REQUIRED_COLUMNS = ("source_tmdb_id", "recommended_tmdb_id", "rank", "similarity_score")
DEFAULT_MODEL_VERSION = "mmd-rec-v1"
DEFAULT_BATCH_SIZE = 5000
DEFAULT_ARTIFACTS_DIR = Path("artifacts/recommender")

INSERT_SQL = (
    "INSERT INTO movie_item_recommendations "
    "(source_tmdb_id, recommended_tmdb_id, rank, similarity_score, model_version) "
    "VALUES (%s, %s, %s, %s, %s)"
)
DELETE_SQL = "DELETE FROM movie_item_recommendations"
COUNT_SQL = "SELECT COUNT(*) FROM movie_item_recommendations"


def read_recommendations(path: Path) -> pd.DataFrame:
    """Read the export and refuse it early when a column the loader needs is absent."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")
    frame = pd.read_parquet(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{ARTIFACT_NAME} is missing required column(s): {', '.join(missing)}")
    frame = frame.loc[:, list(REQUIRED_COLUMNS)].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"{ARTIFACT_NAME} is empty: nothing to load")
    return frame


def validate_recommendations(frame: pd.DataFrame) -> dict[str, Any]:
    """Check the invariants the serving table depends on, and summarise the load."""
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing required column(s): {', '.join(missing)}")
    if frame.empty:
        raise ValueError("refusing to load an empty recommendation table")

    for column in ("source_tmdb_id", "recommended_tmdb_id", "rank"):
        if frame[column].isna().any():
            raise ValueError(f"{column} contains null values")

    for column in ("source_tmdb_id", "recommended_tmdb_id"):
        if (frame[column].astype("int64") <= 0).any():
            raise ValueError(f"{column} must be a positive tmdb id")

    sources = frame["source_tmdb_id"].astype("int64")
    targets = frame["recommended_tmdb_id"].astype("int64")
    if (sources == targets).any():
        raise ValueError("at least one row where a movie recommends itself")

    scores = frame["similarity_score"]
    if scores.isna().any():
        raise ValueError("similarity_score contains null values")
    if ((scores < 0.0) | (scores > 1.0)).any():
        raise ValueError(
            "similarity_score must stay within [0, 1]: it is cosine over normalised factors"
        )

    ranks = frame["rank"].astype("int64")
    if (ranks < 1).any():
        raise ValueError("rank must start at 1")
    counts = ranks.groupby(sources).size()
    for source, expected_last in counts.items():
        got = sorted(ranks[sources == source].tolist())
        if got != list(range(1, int(expected_last) + 1)):
            raise ValueError(
                f"rank sequence for source_tmdb_id {source} is not 1..{int(expected_last)}"
            )

    return {
        "rows": int(len(frame)),
        "sources": int(frame["source_tmdb_id"].nunique()),
        "min_neighbours": int(counts.min()),
        "max_neighbours": int(counts.max()),
    }


def _execute_schema(connection: Any) -> None:
    with connection.cursor() as cursor:
        cursor.execute(SCHEMA_PATH.read_text(encoding="utf-8"))


def apply_schema(connection: Any) -> None:
    """Apply the serving schema on its own, which is idempotent."""
    _execute_schema(connection)
    connection.commit()


def verify_loaded(connection: Any, *, expected_rows: int) -> None:
    """Fail the load when the table does not hold exactly what was asked for."""
    with connection.cursor() as cursor:
        cursor.execute(COUNT_SQL)
        rows = cursor.fetchall()
    total = int(rows[0][0]) if rows else 0
    if total != expected_rows:
        raise RuntimeError(f"row count mismatch after load: {total} != {expected_rows}")


def load_recommendations(
    connection: Any,
    frame: pd.DataFrame,
    *,
    model_version: str = DEFAULT_MODEL_VERSION,
    batch_size: int = DEFAULT_BATCH_SIZE,
    replace: bool = False,
    verify_before_commit: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Write the precomputed neighbours, one transaction, verify, then commit."""
    summary = validate_recommendations(frame)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    version = str(model_version).strip()
    if not version:
        raise ValueError("model_version must not be empty")

    tuples = [
        (int(source), int(recommended), int(rank), float(score), version)
        for source, recommended, rank, score in frame[list(REQUIRED_COLUMNS)].itertuples(
            index=False, name=None
        )
    ]

    try:
        _execute_schema(connection)
        with connection.cursor() as cursor:
            if replace:
                cursor.execute(DELETE_SQL)
            for start in range(0, len(tuples), batch_size):
                cursor.executemany(INSERT_SQL, tuples[start : start + batch_size])
        if verify_before_commit is not None:
            verify_before_commit(connection)
        connection.commit()
    except Exception:
        connection.rollback()
        raise

    return {**summary, "model_version": version, "replace": replace}


def _connect(dsn: str) -> Any:
    try:
        import psycopg
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency error path
        raise RuntimeError("psycopg is not installed; run `uv sync --extra rag`") from exc
    return psycopg.connect(dsn)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="load_recommender_index",
        description=(
            "Load the precomputed item-to-item recommender exports into PostgreSQL. "
            "Connects with DATABASE_URL or --dsn; the value is never echoed."
        ),
    )
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--dsn", default=None, help="connection string; defaults to DATABASE_URL")
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--model-version", default=DEFAULT_MODEL_VERSION)
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="rows per INSERT statement"
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="delete the current table content in the same transaction before inserting",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the artifacts and print the plan without opening a connection",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        frame = read_recommendations(Path(args.artifacts_dir) / ARTIFACT_NAME)
        summary = validate_recommendations(frame)

        if args.dry_run:
            print("recommender load: dry run (nothing is written, no connection is opened)")
            print(f"  artifact: {ARTIFACT_NAME}")
            print(f"  model_version: {args.model_version}")
            print(json.dumps(summary, indent=2))
            return

        from ml_movie_data.rag.load_rag_index import load_environment, resolve_dsn

        loaded = load_environment(explicit=args.env_file)
        for path in loaded:
            print(f"Loaded environment from: {path}")

        dsn = resolve_dsn(args.dsn)
        connection = _connect(dsn)
        try:
            result = load_recommendations(
                connection,
                frame,
                model_version=args.model_version,
                batch_size=args.batch_size,
                replace=args.replace,
                verify_before_commit=lambda active: verify_loaded(
                    active, expected_rows=int(len(frame))
                ),
            )
        finally:
            connection.close()

        print("recommender load: committed")
        print(json.dumps(result, indent=2))
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - the CLI has a single error boundary
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
