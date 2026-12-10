"""Tests for the Neon loader CLI that moves the exported RAG artifacts into pgvector."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_movie_data.rag import load_rag_index as loader
from ml_movie_data.rag.load_rag_index import (
    DEFAULT_ARTIFACTS_DIR,
    MIN_SELF_SIMILARITY,
    apply_schema,
    environment_report_lines,
    load_environment,
    load_from_artifacts,
    local_env_paths,
    read_artifacts,
    render_load_report,
    resolve_dsn,
    verify_index,
)
from ml_movie_data.rag.neon_loader import build_generation_record, load_index

DSN = "postgresql://user:secret@ep-example.eu-central-1.aws.neon.tech/mmd"


class FakeCursor:
    def __init__(self, db: FakeConnection) -> None:
        self.db = db

    def execute(self, sql: str, params: object = None) -> None:
        self.db.statements.append((" ".join(sql.split()), params))

    def executemany(self, sql: str, params_seq: list[object]) -> None:
        self.db.statements.append((" ".join(sql.split()), list(params_seq)))

    def fetchall(self) -> list[tuple[object, ...]]:
        return list(self.db.rows)

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class FakeConnection:
    def __init__(self, rows: list[tuple[object, ...]] | None = None) -> None:
        self.statements: list[tuple[str, object]] = []
        self.rows = list(rows or [])
        self.commits = 0
        self.closed = False

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def close(self) -> None:
        self.closed = True


def _chunks(count: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "tmdb_id": 100 + idx,
                "chunk_ordinal": 0,
                "chunk_count": 1,
                "origin": "plot",
                "title": f"Movie {idx}",
                "year": 2000 + idx,
                "plot_source": "cmu",
                "plot_license": "CC-BY-SA-3.0",
                "text": f"Plot text for movie {idx}.",
            }
            for idx in range(count)
        ]
    )


def _embeddings(count: int = 3, dim: int = 4) -> np.ndarray:
    matrix = np.arange(1, count * dim + 1, dtype=np.float32).reshape(count, dim)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def _metrics() -> dict[str, object]:
    return {
        "index": {
            "generation": "mmd-v1",
            "alias": "mmd-prod",
            "embedder_name": "hf:google/embeddinggemma-2@abc123",
            "embedder_dim": 4,
            "distance_metric": "cosine",
            "document_count": 3,
            "chunk_count": 3,
            "content_hash": "deadbeef",
            "origin_counts": {"plot": 3},
            "chunk_target_chars": 1200,
            "chunk_overlap_chars": 200,
            "top_n": 5000,
        }
    }


def _write_artifacts(tmp_path: Path, *, embeddings: np.ndarray | None = None) -> Path:
    _chunks(3).to_parquet(tmp_path / "rag_chunks.parquet")
    np.save(tmp_path / "rag_embeddings.npy", _embeddings() if embeddings is None else embeddings)
    (tmp_path / "rag_metrics.json").write_text(json.dumps(_metrics()), encoding="utf-8")
    return tmp_path


# --- dotenv discovery -----------------------------------------------------


ENV_LOCAL = ".env" + ".local"
ENV_PLAIN = ".env"


@pytest.fixture()
def isolated_environment():
    """Keep DATABASE_URL out of the real environment and restore it afterwards."""
    saved = os.environ.pop("DATABASE_URL", None)
    try:
        yield
    finally:
        os.environ.pop("DATABASE_URL", None)
        if saved is not None:
            os.environ["DATABASE_URL"] = saved


def _write_env_file(path: Path, dsn: str) -> Path:
    path.write_text(f"# local\n\nDATABASE_URL={dsn}\n", encoding="utf-8")
    return path


def test_local_env_paths_prefers_env_local_over_env(tmp_path: Path) -> None:
    _write_env_file(tmp_path / ENV_PLAIN, "postgresql://plain/db")
    _write_env_file(tmp_path / ENV_LOCAL, "postgresql://local/db")
    found = local_env_paths(tmp_path)
    assert [path.name for path in found] == [ENV_LOCAL, ENV_PLAIN]


def test_local_env_paths_ignores_a_directory_without_env_files(tmp_path: Path) -> None:
    assert local_env_paths(tmp_path) == []


def test_load_environment_sets_database_url_from_env_local(
    tmp_path: Path, isolated_environment: None
) -> None:
    _write_env_file(tmp_path / ENV_LOCAL, DSN)
    loaded = load_environment(base_dir=tmp_path)
    assert [path.name for path in loaded] == [ENV_LOCAL]
    assert os.environ["DATABASE_URL"] == DSN
    assert resolve_dsn() == DSN


def test_load_environment_prefers_env_local_over_env(
    tmp_path: Path, isolated_environment: None
) -> None:
    _write_env_file(tmp_path / ENV_PLAIN, "postgresql://plain/db")
    _write_env_file(tmp_path / ENV_LOCAL, DSN)
    load_environment(base_dir=tmp_path)
    assert os.environ["DATABASE_URL"] == DSN


def test_load_environment_never_overrides_an_exported_variable(
    tmp_path: Path, isolated_environment: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_env_file(tmp_path / ENV_LOCAL, DSN)
    monkeypatch.setenv("DATABASE_URL", "postgresql://from-shell/db")
    load_environment(base_dir=tmp_path)
    assert os.environ["DATABASE_URL"] == "postgresql://from-shell/db"


def test_load_environment_is_a_noop_without_env_files(
    tmp_path: Path, isolated_environment: None
) -> None:
    assert load_environment(base_dir=tmp_path) == []
    with pytest.raises(ValueError, match="DATABASE_URL"):
        resolve_dsn()


def test_load_environment_falls_back_to_the_repository_root(
    tmp_path: Path, isolated_environment: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_env_file(tmp_path / ENV_LOCAL, DSN)
    monkeypatch.setattr(loader, "REPO_ROOT", tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    loaded = load_environment()
    assert [path.name for path in loaded] == [ENV_LOCAL]
    assert os.environ["DATABASE_URL"] == DSN


def test_load_environment_rejects_an_explicit_file_that_does_not_exist(
    tmp_path: Path, isolated_environment: None
) -> None:
    with pytest.raises(ValueError, match="missing.env"):
        load_environment(explicit=tmp_path / "missing.env")


def test_load_environment_reports_a_value_a_later_file_cannot_override(
    tmp_path: Path, isolated_environment: None
) -> None:
    _write_env_file(tmp_path / ENV_LOCAL, DSN)
    _write_env_file(tmp_path / ENV_PLAIN, "postgresql://stale/db")
    shadowed: list[tuple[str, Path]] = []

    loaded = load_environment(base_dir=tmp_path, shadowed=shadowed)

    assert [path.name for path in loaded] == [ENV_LOCAL, ENV_PLAIN]
    assert os.environ["DATABASE_URL"] == DSN
    assert [(key, path.name) for key, path in shadowed] == [("DATABASE_URL", ENV_PLAIN)]


def test_environment_report_lines_warn_about_an_ignored_variable_without_its_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fixture lives in a nested directory under a patched REPO_ROOT, so the
    # rendered line can only match when the path is shortened: a bare constant
    # (or dropping _display_path) would print the directory prefix or the whole
    # absolute path instead of "nested/local/.env".
    monkeypatch.setattr(loader, "REPO_ROOT", tmp_path)
    nested = tmp_path / "nested" / "local"
    nested.mkdir(parents=True)
    loaded_path = nested / ENV_LOCAL
    ignored_path = nested / ENV_PLAIN
    for path in (loaded_path, ignored_path):
        path.write_text("", encoding="utf-8")

    lines = environment_report_lines([loaded_path], [("DATABASE_URL", ignored_path)])

    assert lines[0] == (f"Loaded environment from: nested/local/{ENV_LOCAL}", False)
    assert lines[1] == (
        f"warning: DATABASE_URL from nested/local/{ENV_PLAIN} was ignored because the "
        "environment already sets it",
        True,
    )
    for message, _stderr in lines:
        assert str(nested) not in message
        assert str(ignored_path) not in message
    assert not any("postgresql://" in message for message, _stderr in lines)


def test_display_path_is_repository_relative_inside_the_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loader, "REPO_ROOT", tmp_path)

    inside = tmp_path / ".env.local"
    inside.write_text("", encoding="utf-8")
    assert loader._display_path(inside) == ".env.local"

    outside = tmp_path.parent / "elsewhere" / ".env"
    assert loader._display_path(outside) == str(outside)


# --- DSN resolution -------------------------------------------------------


def test_resolve_dsn_prefers_the_explicit_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://from-env/db")
    assert resolve_dsn(DSN) == DSN


def test_resolve_dsn_falls_back_to_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DSN)
    assert resolve_dsn() == DSN


def test_resolve_dsn_fails_closed_without_a_connection_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValueError, match="DATABASE_URL"):
        resolve_dsn()


def test_resolve_dsn_rejects_a_non_postgres_connection_string() -> None:
    with pytest.raises(ValueError, match="postgres"):
        resolve_dsn("mysql://user@host/db")


def test_resolve_dsn_refuses_a_non_postgres_url_without_echoing_it() -> None:
    secret = "mysql://loader:s3cr3t-pass@db.example.internal/app"
    with pytest.raises(ValueError) as excinfo:
        resolve_dsn(secret)
    message = str(excinfo.value)
    assert "postgres:// or postgresql://" in message
    for fragment in ("mysql", "loader", "s3cr3t", "example.internal"):
        assert fragment not in message


# --- schema ---------------------------------------------------------------


def test_apply_schema_executes_the_versioned_schema_and_commits() -> None:
    connection = FakeConnection()
    apply_schema(connection)
    (sql, _params) = connection.statements[0]
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "CREATE TABLE IF NOT EXISTS rag_chunk_vector" in sql
    assert "CREATE TABLE IF NOT EXISTS rag_index_alias" in sql
    assert connection.commits == 1


# --- artifacts ------------------------------------------------------------


def test_read_artifacts_loads_chunks_embeddings_and_index_metadata(tmp_path: Path) -> None:
    artifacts = _write_artifacts(tmp_path)
    chunks, embeddings, index = read_artifacts(artifacts)
    assert len(chunks) == 3
    assert embeddings.shape == (3, 4)
    assert index["generation"] == "mmd-v1"
    assert index["embedder_dim"] == 4


def test_default_artifacts_dir_is_absolute_and_inside_the_repository() -> None:
    # artifacts/ is gitignored, so only the path shape can be asserted:
    # a fresh clone and CI never have the directory.
    assert DEFAULT_ARTIFACTS_DIR.is_absolute()
    assert DEFAULT_ARTIFACTS_DIR.name == "rag"
    assert DEFAULT_ARTIFACTS_DIR.parent.name == "artifacts"
    assert DEFAULT_ARTIFACTS_DIR.parts[-2:] == ("artifacts", "rag")


def test_read_artifacts_names_every_missing_file(tmp_path: Path) -> None:
    (tmp_path / "rag_metrics.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="rag_chunks.parquet"):
        read_artifacts(tmp_path)


# --- live verification ----------------------------------------------------


def _hits() -> list[tuple[object, ...]]:
    return [
        (100, 0, "Movie 0", "Plot text for movie 0.", 0.9999999),
        (101, 0, "Movie 1", "Plot text for movie 1.", 0.42),
    ]


class FailingBatchCursor(FakeCursor):
    """Fake cursor whose second ``executemany`` batch raises mid-load."""

    def __init__(self, db: FakeConnection) -> None:
        super().__init__(db)
        self.batches = 0

    def executemany(self, sql: str, params_seq: list[object]) -> None:
        self.batches += 1
        if self.batches == 2:
            raise RuntimeError("chunk batch rejected")
        super().executemany(sql, params_seq)


class FailingBatchConnection(FakeConnection):
    def cursor(self) -> FailingBatchCursor:
        return FailingBatchCursor(self)


def test_verify_index_orders_by_cosine_distance_and_reports_the_top_hit() -> None:
    connection = FakeConnection(_hits())
    report = verify_index(connection, alias="mmd-prod", query_vector=np.ones(4, dtype=np.float32))
    (sql, params) = connection.statements[0]
    assert "rag_chunk_vector" in sql
    assert "rag_index_alias" in sql
    assert "<=> %s::vector" in sql
    assert "ORDER BY c.embedding <=> %s::vector" in sql
    assert params[1] == "mmd-prod"
    assert report["hit_count"] == 2
    assert report["top_tmdb_id"] == 100
    assert report["self_retrieval_ok"] is True


def test_verify_index_fails_closed_when_the_alias_returns_nothing() -> None:
    connection = FakeConnection([])
    with pytest.raises(ValueError, match="mmd-prod"):
        verify_index(connection, alias="mmd-prod", query_vector=np.ones(4, dtype=np.float32))


def test_verify_index_fails_closed_when_the_exact_vector_is_not_retrieved() -> None:
    connection = FakeConnection([(101, 0, "Movie 1", "text", 0.42)])
    with pytest.raises(ValueError, match=f"{MIN_SELF_SIMILARITY}"):
        verify_index(
            connection,
            alias="mmd-prod",
            query_vector=np.ones(4, dtype=np.float32),
            expected_tmdb_id=100,
        )


def test_verify_index_fails_closed_when_the_nearest_chunk_is_another_movie() -> None:
    connection = FakeConnection([(101, 0, "Movie 1", "text", 0.99999)])
    with pytest.raises(ValueError, match="expected tmdb_id 100"):
        verify_index(
            connection,
            alias="mmd-prod",
            query_vector=np.ones(4, dtype=np.float32),
            expected_tmdb_id=100,
        )


# --- orchestration --------------------------------------------------------


class RecordingConnect:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection
        self.dsns: list[str] = []

    def __call__(self, dsn: str) -> FakeConnection:
        self.dsns.append(dsn)
        return self.connection


def test_load_from_artifacts_applies_schema_then_writes_then_verifies(tmp_path: Path) -> None:
    artifacts = _write_artifacts(tmp_path)
    connection = FakeConnection(_hits())
    connect = RecordingConnect(connection)

    report = load_from_artifacts(artifacts, dsn=DSN, connect=connect)

    assert connect.dsns == [DSN]
    statements = [sql for sql, _params in connection.statements]
    schema_at = next(i for i, sql in enumerate(statements) if "CREATE EXTENSION" in sql)
    generation_at = next(
        i for i, sql in enumerate(statements) if sql.startswith("INSERT INTO rag_index_generation")
    )
    alias_at = next(
        i for i, sql in enumerate(statements) if sql.startswith("INSERT INTO rag_index_alias")
    )
    verify_at = next(i for i, sql in enumerate(statements) if "ORDER BY c.embedding" in sql)
    assert schema_at < generation_at < alias_at < verify_at
    assert report["generation"] == "mmd-v1"
    assert report["alias"] == "mmd-prod"
    assert report["chunks_written"] == 3
    assert report["documents"] == 3
    assert report["verify"]["self_retrieval_ok"] is True
    assert connection.commits == 2


def _record(chunks: pd.DataFrame) -> dict[str, object]:
    return build_generation_record(
        chunks,
        generation="mmd-v1",
        embedder_name="hf:google/embeddinggemma-2@abc123",
        embedder_dim=4,
        content_hash="deadbeef",
    )


def test_load_index_never_promotes_the_alias_when_a_chunk_batch_fails() -> None:
    chunks = _chunks(3)
    embeddings = _embeddings(3)
    connection = FailingBatchConnection(_hits())
    with pytest.raises(RuntimeError, match="chunk batch rejected"):
        load_index(
            connection,
            _record(chunks),
            chunks,
            embeddings,
            alias="mmd-prod",
            batch_size=2,
        )
    statements = [sql for sql, _params in connection.statements]
    assert not any("rag_index_alias" in sql for sql in statements)
    assert connection.commits == 0


def test_load_from_artifacts_does_not_commit_the_promotion_when_verification_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = _write_artifacts(tmp_path)
    connection = FakeConnection(_hits())

    def failing_verify(*args: object, **kwargs: object) -> dict[str, object]:
        raise ValueError("live self-retrieval failed")

    monkeypatch.setattr(loader, "verify_index", failing_verify)
    with pytest.raises(ValueError, match="live self-retrieval failed"):
        load_from_artifacts(artifacts, dsn=DSN, connect=RecordingConnect(connection))
    # Only the schema DDL committed; the promotion never became visible.
    assert connection.commits == 1
    assert any("rag_index_alias" in sql for sql, _params in connection.statements)


def test_load_from_artifacts_validates_artifacts_before_opening_a_connection(
    tmp_path: Path,
) -> None:
    artifacts = _write_artifacts(tmp_path, embeddings=np.ones((3, 8), dtype=np.float32))
    connect = RecordingConnect(FakeConnection(_hits()))
    with pytest.raises(ValueError, match="dimension"):
        load_from_artifacts(artifacts, dsn=DSN, connect=connect)
    assert connect.dsns == []


def test_load_from_artifacts_uses_the_metrics_identity_by_default(tmp_path: Path) -> None:
    artifacts = _write_artifacts(tmp_path)
    connection = FakeConnection(_hits())
    report = load_from_artifacts(artifacts, dsn=DSN, connect=RecordingConnect(connection))
    assert report["embedder_name"] == "hf:google/embeddinggemma-2@abc123"
    assert report["embedder_dim"] == 4


def test_load_from_artifacts_can_replace_an_existing_generation(tmp_path: Path) -> None:
    artifacts = _write_artifacts(tmp_path)
    connection = FakeConnection(_hits())
    report = load_from_artifacts(
        artifacts, dsn=DSN, connect=RecordingConnect(connection), replace=True
    )
    statements = [sql for sql, _params in connection.statements]
    delete_at = next(
        i for i, sql in enumerate(statements) if sql.startswith("DELETE FROM rag_index_generation")
    )
    generation_at = next(
        i for i, sql in enumerate(statements) if sql.startswith("INSERT INTO rag_index_generation")
    )
    assert delete_at < generation_at
    assert report["replaced"] is True


def test_load_from_artifacts_fails_closed_on_dimension_mismatch(tmp_path: Path) -> None:
    artifacts = _write_artifacts(tmp_path, embeddings=np.ones((3, 8), dtype=np.float32))
    connection = FakeConnection(_hits())
    with pytest.raises(ValueError, match="dimension"):
        load_from_artifacts(artifacts, dsn=DSN, connect=RecordingConnect(connection))
    assert connection.statements == []


def test_main_rejects_a_non_postgres_dsn_without_leaking_the_secret(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["load_rag_index", "--dsn", "postgresql+psycopg://user:S3CRET@host/db"]
    )
    monkeypatch.setattr(loader, "load_environment", lambda **kwargs: [])
    with pytest.raises(SystemExit) as excinfo:
        loader.main()
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert "postgres" in captured.err
    assert "Traceback" not in captured.err
    assert "S3CRET" not in captured.out
    assert "S3CRET" not in captured.err


def test_main_reports_a_missing_connection_string_without_a_traceback(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["load_rag_index"])
    monkeypatch.setattr(loader, "load_environment", lambda **kwargs: [])
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(SystemExit) as excinfo:
        loader.main()
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert "DATABASE_URL" in captured.err
    assert "Traceback" not in captured.err


def test_render_load_report_states_the_live_evidence(tmp_path: Path) -> None:
    report = {
        "generation": "mmd-v1",
        "alias": "mmd-prod",
        "chunks_written": 19209,
        "documents": 5000,
        "content_hash": "84721f9f",
        "replaced": False,
        "verify": {
            "alias": "mmd-prod",
            "hit_count": 5,
            "top_tmdb_id": 11888,
            "top_similarity": 1.0,
            "self_retrieval_ok": True,
        },
    }
    rendered = render_load_report(report)
    assert "mmd-v1" in rendered
    assert "mmd-prod" in rendered
    assert "19209" in rendered
    assert "1.0" in rendered
