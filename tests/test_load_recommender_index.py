"""Tests for loading the precomputed item-to-item recommender into PostgreSQL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from ml_movie_data.recommender.load_recommender_index import (
    REQUIRED_COLUMNS,
    apply_schema,
    load_recommendations,
    main,
    read_recommendations,
    validate_recommendations,
)


class FakeCursor:
    def __init__(self, log: list[tuple[str, str, Any]]) -> None:
        self.log = log

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False

    def execute(self, sql: str, params: object = None) -> None:
        self.log.append(("execute", sql, params))

    def executemany(self, sql: str, params_seq: list[object]) -> None:
        self.log.append(("executemany", sql, list(params_seq)))

    def fetchall(self) -> list[tuple[object, ...]]:
        return []


class FakeConnection:
    def __init__(self) -> None:
        self.log: list[tuple[str, str, Any]] = []
        self.commits = 0
        self.rollbacks = 0

    def cursor(self) -> FakeCursor:
        return FakeCursor(self.log)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1

    def inserts(self) -> list[list[tuple[object, ...]]]:
        return [params for kind, _sql, params in self.log if kind == "executemany"]


def _frame(rows: list[tuple[object, ...]] | None = None) -> pd.DataFrame:
    if rows is None:
        rows = [
            (10, 11, 1, 0.9),
            (10, 12, 2, 0.8),
            (20, 21, 1, 0.7),
            (20, 22, 2, 0.6),
            (30, 31, 1, 0.5),
            (30, 32, 2, 0.4),
        ]
    return pd.DataFrame(rows, columns=list(REQUIRED_COLUMNS))


def _write(frame: pd.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "movie_item_recommendations.parquet"
    frame.to_parquet(path, index=False)
    return path


# --- reading --------------------------------------------------------------


def test_read_recommendations_names_the_missing_column(tmp_path: Path) -> None:
    frame = _frame().drop(columns=["similarity_score"])
    path = _write(frame, tmp_path)

    with pytest.raises(ValueError, match="similarity_score"):
        read_recommendations(path)


def test_read_recommendations_refuses_an_empty_table(tmp_path: Path) -> None:
    path = _write(_frame().iloc[0:0], tmp_path)

    with pytest.raises(ValueError, match="empty"):
        read_recommendations(path)


def test_read_recommendations_returns_the_export(tmp_path: Path) -> None:
    path = _write(_frame(), tmp_path)

    frame = read_recommendations(path)

    assert len(frame) == 6
    assert list(frame.columns) == list(REQUIRED_COLUMNS)


# --- validation -----------------------------------------------------------


def test_validate_rejects_a_self_recommendation() -> None:
    frame = _frame([(10, 10, 1, 0.9)])

    with pytest.raises(ValueError, match="recommends itself"):
        validate_recommendations(frame)


def test_validate_rejects_a_score_outside_the_unit_interval() -> None:
    frame = _frame([(10, 11, 1, 1.4)])

    with pytest.raises(ValueError, match="similarity_score"):
        validate_recommendations(frame)


def test_validate_rejects_a_rank_sequence_with_a_gap() -> None:
    frame = _frame([(10, 11, 1, 0.9), (10, 12, 3, 0.8)])

    with pytest.raises(ValueError, match="rank"):
        validate_recommendations(frame)


def test_validate_rejects_a_null_tmdb_id() -> None:
    frame = _frame([(10, None, 1, 0.9)])

    with pytest.raises(ValueError, match="tmdb"):
        validate_recommendations(frame)


def test_validate_summarises_what_is_about_to_be_loaded() -> None:
    summary = validate_recommendations(_frame())

    assert summary == {"rows": 6, "sources": 3, "min_neighbours": 2, "max_neighbours": 2}


# --- loading --------------------------------------------------------------


def test_load_inserts_in_batches_and_commits_once() -> None:
    connection = FakeConnection()

    result = load_recommendations(connection, _frame(), model_version="mmd-rec-v1", batch_size=4)

    assert [len(batch) for batch in connection.inserts()] == [4, 2]
    stamped = {row[4] for batch in connection.inserts() for row in batch}
    assert stamped == {"mmd-rec-v1"}
    assert connection.commits == 1
    assert result["rows"] == 6
    assert result["model_version"] == "mmd-rec-v1"


def test_load_replaces_the_previous_content_when_asked() -> None:
    connection = FakeConnection()

    load_recommendations(connection, _frame(), model_version="v2", replace=True)

    executed = [sql for kind, sql, _params in connection.log if kind == "execute"]
    assert any("DELETE FROM movie_item_recommendations" in sql for sql in executed)
    assert connection.commits == 1


def test_load_keeps_the_previous_content_without_replace() -> None:
    connection = FakeConnection()

    load_recommendations(connection, _frame(), model_version="v2")

    executed = [sql for kind, sql, _params in connection.log if kind == "execute"]
    assert not any("DELETE FROM movie_item_recommendations" in sql for sql in executed)


def test_verification_failure_prevents_the_commit() -> None:
    connection = FakeConnection()

    def verify(_connection: Any) -> None:
        raise RuntimeError("row counts do not match")

    with pytest.raises(RuntimeError, match="row counts"):
        load_recommendations(connection, _frame(), model_version="v1", verify_before_commit=verify)

    assert connection.commits == 0
    assert connection.rollbacks == 1


def test_load_refuses_an_invalid_frame_before_touching_the_database() -> None:
    connection = FakeConnection()

    with pytest.raises(ValueError, match="recommends itself"):
        load_recommendations(connection, _frame([(10, 10, 1, 0.9)]), model_version="v1")

    assert connection.log == []


def test_apply_schema_executes_the_ddl_file() -> None:
    connection = FakeConnection()

    apply_schema(connection)

    executed = [sql for kind, sql, _params in connection.log if kind == "execute"]
    assert any("CREATE TABLE IF NOT EXISTS movie_item_recommendations" in sql for sql in executed)
    assert connection.commits == 1


# --- CLI ------------------------------------------------------------------


def test_dry_run_validates_the_artifacts_without_a_connection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(_frame(), tmp_path)

    main(["--artifacts-dir", str(tmp_path), "--dry-run"])

    captured = capsys.readouterr()
    assert "dry run" in captured.out
    assert '"rows": 6' in captured.out.replace("\n", " ")
    assert captured.err == ""


def test_dry_run_reports_a_broken_export_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(_frame([(10, 10, 1, 0.9)]), tmp_path)

    with pytest.raises(SystemExit) as excinfo:
        main(["--artifacts-dir", str(tmp_path), "--dry-run"])

    assert excinfo.value.code not in (0, None)
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ")
    assert "recommends itself" in captured.err
    assert "Traceback" not in captured.err


def test_dry_run_names_the_missing_artifact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--artifacts-dir", str(tmp_path), "--dry-run"])

    assert excinfo.value.code not in (0, None)
    captured = capsys.readouterr()
    assert "movie_item_recommendations.parquet" in captured.err


def test_main_requires_a_dsn_for_a_real_load(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    _write(_frame(), tmp_path)
    # An explicit empty env file keeps the checkout's own dotenv out of the test, so a
    # developer with a real DATABASE_URL still exercises the missing-credential path.
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("", encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        main(["--artifacts-dir", str(tmp_path), "--env-file", str(empty_env)])

    assert excinfo.value.code not in (0, None)
    captured = capsys.readouterr()
    assert "DATABASE_URL" in captured.err
    assert "Traceback" not in captured.err


def test_the_summary_is_json_serialisable() -> None:
    summary = validate_recommendations(_frame())

    assert json.loads(json.dumps(summary)) == summary
