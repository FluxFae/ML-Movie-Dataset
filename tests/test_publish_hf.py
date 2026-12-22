"""Tests for the Hugging Face Hub publishing CLI, which is dry-run by default."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from ml_movie_data.publish_hf import (
    DEFAULT_NAMESPACE,
    TOKEN_ENV_VAR,
    PushFailed,
    build_plan,
    ensure_publishable,
    main,
    push_plan,
    render_plan,
    resolve_token,
    run_publish,
)

TOKEN = "hf_FAKE_TOKEN_THAT_MUST_NEVER_BE_PRINTED"

DATASET_UPLOADS = [
    ("artifacts/catalog/master_catalog.parquet", "data/master_catalog.parquet"),
    ("artifacts/catalog/master_catalog_enriched.parquet", "data/master_catalog_enriched.parquet"),
    ("artifacts/catalog/catalog_join_report.json", "data/catalog_join_report.json"),
    ("artifacts/catalog/wikipedia_enrichment_report.json", "data/wikipedia_enrichment_report.json"),
    ("docs/DATASET_CARD.md", "README.md"),
]

SENTIMENT_UPLOADS = [
    ("artifacts/sentiment/onnx_int8/model_int8.onnx", "model_int8.onnx"),
    ("artifacts/sentiment/onnx_int8/config.json", "config.json"),
    ("artifacts/sentiment/onnx_int8/tokenizer.json", "tokenizer.json"),
    ("artifacts/sentiment/onnx_int8/tokenizer_config.json", "tokenizer_config.json"),
    ("docs/MODEL_CARD.md", "README.md"),
]

RECOMMENDER_UPLOADS = [
    ("artifacts/recommender/movie_latent_vectors.parquet", "data/movie_latent_vectors.parquet"),
    (
        "artifacts/recommender/movie_item_recommendations.parquet",
        "data/movie_item_recommendations.parquet",
    ),
    ("docs/DATASET_CARD_RECOMMENDER.md", "README.md"),
]

METRICS_UPLOADS = [
    ("artifacts/recommender/recommender_metrics.json", "recommender_metrics.json"),
    ("artifacts/sentiment/sentiment_metrics.json", "sentiment_metrics.json"),
    ("artifacts/rag/rag_metrics.json", "rag_metrics.json"),
    ("artifacts/rag/cloudflare_parity.json", "cloudflare_parity.json"),
]

METRICS_PIPELINE_MODULES = {
    "recommender_metrics.json": "ml_movie_data.recommender.train_recommender",
    "sentiment_metrics.json": "ml_movie_data.sentiment.train_sentiment",
    "rag_metrics.json": "ml_movie_data.rag.build_rag_index",
    "cloudflare_parity.json": "ml_movie_data.rag.cloudflare_parity",
}

METRICS_FIXTURE_TEXTS = {
    "artifacts/recommender/recommender_metrics.json": (
        '{\n  "generated_at": "2026-01-01T00:00:00+00:00",\n  "ndcg_at_10": 0.42\n}\n'
    ),
    "artifacts/sentiment/sentiment_metrics.json": (
        '{\n  "generated_at": "2026-01-02T00:00:00+00:00",\n'
        '  "gates_recomputed_at": "2026-01-03T00:00:00+00:00",\n'
        '  "f1": 0.9\n}\n'
    ),
    "artifacts/rag/rag_metrics.json": ('{\n  "generated_at": "2026-01-04T00:00:00+00:00"\n}\n'),
    "artifacts/rag/cloudflare_parity.json": (
        '{\n  "generated_at": "2026-01-05T00:00:00+00:00"\n}\n'
    ),
}


class RecordingApi:
    """Fake ``HfApi`` that records every call and touches nothing."""

    def __init__(self, repo_sha: str | None = "a" * 40) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.repo_sha = repo_sha

    def create_repo(self, **kwargs: object) -> None:
        self.calls.append(("create_repo", dict(kwargs)))

    def upload_file(self, **kwargs: object) -> None:
        self.calls.append(("upload_file", dict(kwargs)))

    def repo_info(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(("repo_info", dict(kwargs)))
        return SimpleNamespace(sha=self.repo_sha)

    def call_names(self) -> list[str]:
        return [name for name, _kwargs in self.calls]

    def uploaded(self) -> list[tuple[str, str]]:
        return [
            (str(call["path_or_fileobj"]), str(call["path_in_repo"]))
            for name, call in self.calls
            if name == "upload_file"
        ]


class ExplodingApi:
    """Fake ``HfApi`` that fails the test if anything is uploaded."""

    def create_repo(self, **_kwargs: object) -> None:
        raise AssertionError("the API must not be called")

    def upload_file(self, **_kwargs: object) -> None:
        raise AssertionError("the API must not be called")

    def repo_info(self, **_kwargs: object) -> None:
        raise AssertionError("the API must not be called")


class FailingUploadApi:
    """Fake ``HfApi`` that accepts ``succeeding`` uploads and then fails once."""

    def __init__(self, succeeding: int, repo_sha: str | None = "b" * 40) -> None:
        self.succeeding = succeeding
        self.repo_sha = repo_sha
        self.calls: list[tuple[str, dict[str, object]]] = []

    def create_repo(self, **kwargs: object) -> None:
        self.calls.append(("create_repo", dict(kwargs)))

    def repo_info(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(("repo_info", dict(kwargs)))
        return SimpleNamespace(sha=self.repo_sha)

    def upload_file(self, **kwargs: object) -> None:
        uploaded_so_far = [name for name, _kwargs in self.calls if name == "upload_file"]
        if len(uploaded_so_far) >= self.succeeding:
            raise RuntimeError("the Hub rejected this file")
        self.calls.append(("upload_file", dict(kwargs)))

    def uploaded(self) -> list[str]:
        return [str(call["path_in_repo"]) for name, call in self.calls if name == "upload_file"]


class VanishingFileApi:
    """Fake ``HfApi`` that deletes the local file while the upload is running."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []

    def create_repo(self, **kwargs: object) -> None:
        self.calls.append(("create_repo", dict(kwargs)))

    def upload_file(self, **kwargs: object) -> None:
        Path(str(kwargs["path_or_fileobj"])).unlink()
        self.calls.append(("upload_file", dict(kwargs)))


class VanishingAheadApi:
    """Fake ``HfApi`` that deletes a later planned file while an upload is running."""

    def __init__(self, vanishing_local_path: Path) -> None:
        self.vanishing_local_path = vanishing_local_path
        self.calls: list[tuple[str, dict[str, object]]] = []

    def create_repo(self, **kwargs: object) -> None:
        self.calls.append(("create_repo", dict(kwargs)))

    def upload_file(self, **kwargs: object) -> None:
        self.vanishing_local_path.unlink()
        self.calls.append(("upload_file", dict(kwargs)))


class FailingCreateRepoApi:
    """Fake ``HfApi`` that cannot create the repository, so nothing is uploaded."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []

    def create_repo(self, **kwargs: object) -> None:
        self.calls.append(("create_repo", dict(kwargs)))
        raise RuntimeError("the Hub refused the repository creation")

    def upload_file(self, **_kwargs: object) -> None:  # pragma: no cover - never reached
        raise AssertionError("nothing may be uploaded when the repository is missing")


def test_push_plan_records_the_size_it_uploaded_when_the_file_disappears(
    tmp_path: Path,
) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)
    plan = build_plan("dataset", root=root)
    expected = [(upload.repo_path, upload.local_path.stat().st_size) for upload in plan.uploads]

    uploaded = push_plan(plan, token=TOKEN, api=VanishingFileApi())

    # The size is read before the upload and stays next to the repository path it
    # belongs to, so a re-ordered stat() or a wrong repo path fails this pin.
    assert uploaded == expected
    assert [repo_path for repo_path, _size in uploaded] == [
        repo for _local, repo in DATASET_UPLOADS
    ]


def test_push_plan_names_the_file_that_vanished_mid_plan_and_the_earlier_successes(
    tmp_path: Path,
) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)
    plan = build_plan("dataset", root=root)
    first, vanished = plan.uploads[0], plan.uploads[1]
    first_size = first.local_path.stat().st_size

    with pytest.raises(PushFailed) as excinfo:
        push_plan(plan, token=TOKEN, api=VanishingAheadApi(vanished.local_path))

    failure = excinfo.value
    assert failure.uploaded == [(first.repo_path, first_size)]
    assert failure.failed_path == vanished.repo_path
    message = str(failure)
    assert "1 file uploaded before the failure" in message
    assert vanished.repo_path in message
    assert first.repo_path in message
    assert TOKEN not in message
    assert str(root) not in message
    assert isinstance(failure.__cause__, FileNotFoundError)


class ArgumentRecordingApi:
    """Fake ``HfApi`` that records every positional and keyword argument it receives."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    def create_repo(self, *args: object, **kwargs: object) -> None:
        self.calls.append(("create_repo", args, dict(kwargs)))

    def upload_file(self, *args: object, **kwargs: object) -> None:
        self.calls.append(("upload_file", args, dict(kwargs)))

    def repo_info(self, *args: object, **kwargs: object) -> SimpleNamespace:
        self.calls.append(("repo_info", args, dict(kwargs)))
        return SimpleNamespace(sha="c" * 40)


@pytest.fixture()
def isolated_token(monkeypatch: pytest.MonkeyPatch):
    """Keep ``HF_TOKEN`` out of the environment, restoring it afterwards."""
    saved = monkeypatch.delenv(TOKEN_ENV_VAR, raising=False)
    yield
    if saved is not None:  # pragma: no cover - only runs when a token was exported
        monkeypatch.setenv(TOKEN_ENV_VAR, saved)


def _make_root(tmp_path: Path, uploads: list[tuple[str, str]]) -> Path:
    """Create every required local file so a plan can be built under ``tmp_path``."""
    for local, _repo in uploads:
        path = tmp_path / local
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"placeholder for {local}".encode())
    return tmp_path


def _make_metrics_root(tmp_path: Path) -> Path:
    """Create the four metrics JSONs with real timestamps for manifest assertions."""
    root = _make_root(tmp_path, METRICS_UPLOADS)
    for local, text in METRICS_FIXTURE_TEXTS.items():
        (root / local).write_text(text, encoding="utf-8")
    return root


# --- planning -------------------------------------------------------------


def test_build_plan_defaults_to_the_namespace_the_card_cites(tmp_path: Path) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)

    plan = build_plan("dataset", root=root)

    # The card tells readers to run load_dataset("FluxFae/ml-movie-catalog-2026"),
    # so the default destination has to be that same owner.
    assert plan.repo_id == "FluxFae/ml-movie-catalog-2026"


def test_build_plan_for_dataset_lists_the_catalog_artifacts_and_data_card(
    tmp_path: Path,
) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)

    plan = build_plan("dataset", root=root)

    assert plan.target == "dataset"
    assert plan.repo_id == f"{DEFAULT_NAMESPACE}/ml-movie-catalog-2026"
    assert plan.repo_type == "dataset"
    assert [
        (upload.local_path.relative_to(root).as_posix(), upload.repo_path)
        for upload in plan.uploads
    ] == DATASET_UPLOADS


def test_build_plan_for_sentiment_lists_the_onnx_model_config_tokenizer_and_model_card(
    tmp_path: Path,
) -> None:
    root = _make_root(tmp_path, SENTIMENT_UPLOADS)

    plan = build_plan("sentiment", root=root)

    assert plan.repo_id == f"{DEFAULT_NAMESPACE}/movie-review-sentiment-onnx-int8"
    assert plan.repo_type == "model"
    assert [
        (upload.local_path.relative_to(root).as_posix(), upload.repo_path)
        for upload in plan.uploads
    ] == SENTIMENT_UPLOADS


def test_build_plan_for_recommender_lists_vectors_recommendations_and_model_card(
    tmp_path: Path,
) -> None:
    root = _make_root(tmp_path, RECOMMENDER_UPLOADS)

    plan = build_plan("recommender", root=root)

    assert plan.repo_id == f"{DEFAULT_NAMESPACE}/ml-movie-recommender-2026"
    assert plan.repo_type == "dataset"
    assert [
        (upload.local_path.relative_to(root).as_posix(), upload.repo_path)
        for upload in plan.uploads
    ] == RECOMMENDER_UPLOADS


def test_build_plan_shares_the_repository_readme_across_targets(tmp_path: Path) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)

    plan = build_plan("dataset", root=root, namespace="someone-else")

    assert plan.repo_id == "someone-else/ml-movie-catalog-2026"
    readme = [upload for upload in plan.uploads if upload.repo_path == "README.md"]
    assert [upload.local_path.name for upload in readme] == ["DATASET_CARD.md"]


def test_build_plan_rejects_an_unknown_target(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dataset, sentiment, recommender"):
        build_plan("translate", root=tmp_path)


def test_build_plan_names_the_missing_file_and_uploads_nothing(tmp_path: Path) -> None:
    root = _make_root(tmp_path, SENTIMENT_UPLOADS)
    (root / "artifacts/sentiment/onnx_int8/model_int8.onnx").unlink()

    with pytest.raises(ValueError, match="model_int8.onnx"):
        build_plan("sentiment", root=root)


def test_build_plan_names_every_missing_artifact_not_just_the_first(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as excinfo:
        build_plan("recommender", root=tmp_path)

    message = str(excinfo.value)
    assert "movie_latent_vectors.parquet" in message
    assert "movie_item_recommendations.parquet" in message
    assert "DATASET_CARD_RECOMMENDER.md" in message


# --- refused paths --------------------------------------------------------


def test_ensure_publishable_rejects_a_dotenv_file(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("HF_TOKEN=placeholder\n", encoding="utf-8")

    with pytest.raises(ValueError, match="dotenv"):
        ensure_publishable(dotenv, root=tmp_path)


def test_ensure_publishable_rejects_a_local_dotenv_file(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env.local"
    dotenv.write_text("HF_TOKEN=placeholder\n", encoding="utf-8")

    with pytest.raises(ValueError, match="dotenv"):
        ensure_publishable(dotenv, root=tmp_path)


def test_ensure_publishable_rejects_a_path_inside_the_virtualenv(tmp_path: Path) -> None:
    artifact = tmp_path / ".venv" / "artifacts" / "master_catalog.parquet"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"x")

    with pytest.raises(ValueError, match=".venv"):
        ensure_publishable(artifact, root=tmp_path)


def test_ensure_publishable_rejects_a_path_inside_git_metadata(tmp_path: Path) -> None:
    artifact = tmp_path / ".git" / "config"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("[core]\n", encoding="utf-8")

    with pytest.raises(ValueError, match=".git"):
        ensure_publishable(artifact, root=tmp_path)


def test_ensure_publishable_rejects_the_local_dataset_directory(tmp_path: Path) -> None:
    artifact = tmp_path / "data" / "ml-latest" / "ratings.csv"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("userId,movieId\n", encoding="utf-8")

    with pytest.raises(ValueError, match="data/"):
        ensure_publishable(artifact, root=tmp_path)


def test_ensure_publishable_rejects_the_wikipedia_growth_cache(tmp_path: Path) -> None:
    cache = tmp_path / "artifacts" / "catalog" / "wikipedia_plot_cache.jsonl"
    cache.parent.mkdir(parents=True)
    cache.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="wikipedia_plot_cache.jsonl"):
        ensure_publishable(cache, root=tmp_path)


def test_ensure_publishable_rejects_a_path_that_resolves_outside_the_checkout(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside.parquet"
    outside.write_bytes(b"x")
    root = tmp_path / "repo"
    (root / "artifacts").mkdir(parents=True)
    escaping = root / "artifacts" / ".." / ".." / "outside.parquet"

    with pytest.raises(ValueError, match="outside"):
        ensure_publishable(escaping, root=root)


def test_ensure_publishable_rejects_a_symlink_pointing_outside_the_checkout(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    (root / "artifacts").mkdir(parents=True)
    secret = tmp_path / "store" / "credentials.json"
    secret.parent.mkdir()
    secret.write_text("{}\n", encoding="utf-8")
    link = root / "artifacts" / "looks_inside.json"
    try:
        link.symlink_to(secret)
    except (OSError, NotImplementedError):  # pragma: no cover - platform dependent
        pytest.skip("this platform cannot create symlinks without extra privileges")

    with pytest.raises(ValueError, match="outside"):
        ensure_publishable(link, root=root)


def test_ensure_publishable_accepts_a_normal_artifact(tmp_path: Path) -> None:
    artifact = tmp_path / "artifacts" / "catalog" / "master_catalog.parquet"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"x")

    ensure_publishable(artifact, root=tmp_path)


def test_run_publish_refuses_a_forbidden_root_before_any_api_call(tmp_path: Path) -> None:
    root = _make_root(tmp_path / ".venv", RECOMMENDER_UPLOADS)

    with pytest.raises(ValueError, match=".venv"):
        run_publish("recommender", push=True, token=TOKEN, api=ExplodingApi(), root=root)


# --- dry run --------------------------------------------------------------


def test_run_publish_dry_run_never_touches_the_api(tmp_path: Path) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)

    result = run_publish("dataset", api=ExplodingApi(), root=root)

    assert result["dry_run"] is True
    assert result["uploaded"] == []
    assert result["plan"].repo_id == f"{DEFAULT_NAMESPACE}/ml-movie-catalog-2026"


def test_run_publish_dry_run_needs_no_token(tmp_path: Path, isolated_token: None) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)

    result = run_publish("dataset", root=root)

    assert result["dry_run"] is True


# --- push -----------------------------------------------------------------


def test_resolve_token_fails_closed_without_the_variable(isolated_token: None) -> None:
    with pytest.raises(ValueError, match=TOKEN_ENV_VAR):
        resolve_token()


def test_push_plan_refuses_without_a_token_and_calls_no_api(
    tmp_path: Path, isolated_token: None
) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)
    plan = build_plan("dataset", root=root)
    api = RecordingApi()

    with pytest.raises(ValueError, match=TOKEN_ENV_VAR):
        push_plan(plan, api=api)

    assert api.calls == []


def test_push_plan_creates_the_repo_then_uploads_every_file_in_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _make_root(tmp_path, SENTIMENT_UPLOADS)
    plan = build_plan("sentiment", root=root)
    api = RecordingApi()

    uploaded = push_plan(plan, token=TOKEN, api=api)

    assert api.call_names() == ["create_repo"] + ["upload_file"] * len(SENTIMENT_UPLOADS)
    create = api.calls[0][1]
    assert create["repo_id"] == f"{DEFAULT_NAMESPACE}/movie-review-sentiment-onnx-int8"
    assert create["repo_type"] == "model"
    assert create["exist_ok"] is True
    assert [repo_path for _local, repo_path in api.uploaded()] == [
        repo for _local, repo in SENTIMENT_UPLOADS
    ]
    assert all(call["repo_id"] == plan.repo_id for name, call in api.calls if name == "upload_file")
    assert all(call["repo_type"] == "model" for name, call in api.calls if name == "upload_file")
    assert [repo_path for repo_path, _size in uploaded] == [
        repo for _local, repo in SENTIMENT_UPLOADS
    ]
    captured = capsys.readouterr()
    assert TOKEN not in captured.out
    assert TOKEN not in captured.err


def test_run_publish_push_uploads_the_planned_files(tmp_path: Path) -> None:
    root = _make_root(tmp_path, RECOMMENDER_UPLOADS)
    api = RecordingApi()

    result = run_publish("recommender", push=True, token=TOKEN, api=api, root=root)

    assert result["dry_run"] is False
    assert len(result["uploaded"]) == len(RECOMMENDER_UPLOADS)
    assert [repo_path for repo_path, _size in result["uploaded"]] == [
        repo for _local, repo in RECOMMENDER_UPLOADS
    ]


def test_push_plan_raises_no_failure_when_every_upload_succeeds(tmp_path: Path) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)
    plan = build_plan("dataset", root=root)

    uploaded = push_plan(plan, token=TOKEN, api=RecordingApi())

    assert [repo_path for repo_path, _size in uploaded] == [
        repo for _local, repo in DATASET_UPLOADS
    ]


def test_push_plan_reports_the_files_it_uploaded_before_the_failure(tmp_path: Path) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)
    plan = build_plan("dataset", root=root)
    api = FailingUploadApi(succeeding=2)

    with pytest.raises(PushFailed) as excinfo:
        push_plan(plan, token=TOKEN, api=api)

    failure = excinfo.value
    assert [repo_path for repo_path, _size in failure.uploaded] == [
        repo for _local, repo in DATASET_UPLOADS[:2]
    ]
    assert [size for _repo, size in failure.uploaded] == [
        (root / local).stat().st_size for local, _repo in DATASET_UPLOADS[:2]
    ]
    assert failure.failed_path == DATASET_UPLOADS[2][1]
    message = str(failure)
    assert "2 files uploaded before the failure" in message
    assert DATASET_UPLOADS[2][1] in message
    assert DATASET_UPLOADS[0][1] in message
    assert TOKEN not in message
    assert str(root) not in message
    assert (root / DATASET_UPLOADS[0][0]).as_posix() not in message


def test_push_plan_reports_an_empty_upload_list_when_the_first_file_fails(
    tmp_path: Path,
) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)
    plan = build_plan("dataset", root=root)

    with pytest.raises(PushFailed) as excinfo:
        push_plan(plan, token=TOKEN, api=FailingUploadApi(succeeding=0))

    failure = excinfo.value
    assert failure.uploaded == []
    assert failure.failed_path == DATASET_UPLOADS[0][1]
    assert "0 files uploaded before the failure" in str(failure)


def test_push_plan_reports_a_create_repo_failure_with_no_uploads(tmp_path: Path) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)
    plan = build_plan("dataset", root=root)
    api = FailingCreateRepoApi()

    with pytest.raises(PushFailed) as excinfo:
        push_plan(plan, token=TOKEN, api=api)

    failure = excinfo.value
    assert failure.uploaded == []
    assert failure.failed_path == plan.repo_id
    assert [name for name, _kwargs in api.calls] == ["create_repo"]
    message = str(failure)
    assert plan.repo_id in message
    assert "0 files uploaded before the failure" in message
    # Nothing reached the Hub, so the message must not claim a partial publish.
    assert "partially published" not in message
    assert "the Hub is unchanged" in message
    assert TOKEN not in message
    assert str(root) not in message
    assert isinstance(failure.__cause__, RuntimeError)


def test_main_reports_a_create_repo_failure_as_one_error_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)
    monkeypatch.setenv(TOKEN_ENV_VAR, TOKEN)

    with pytest.raises(SystemExit) as excinfo:
        main(["--push", "dataset"], api=FailingCreateRepoApi(), root=root)

    assert excinfo.value.code not in (0, None)
    captured = capsys.readouterr()
    assert captured.err.count("\n") == 1
    assert captured.err.startswith("error: ")
    assert f"{DEFAULT_NAMESPACE}/ml-movie-catalog-2026" in captured.err
    assert "the Hub is unchanged" in captured.err
    assert "partially published" not in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""
    assert TOKEN not in captured.out
    assert TOKEN not in captured.err


def test_main_reports_a_file_that_vanished_mid_push_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)
    monkeypatch.setenv(TOKEN_ENV_VAR, TOKEN)
    vanished_local = root / DATASET_UPLOADS[1][0]

    with pytest.raises(SystemExit) as excinfo:
        main(["--push", "dataset"], api=VanishingAheadApi(vanished_local), root=root)

    assert excinfo.value.code not in (0, None)
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ")
    assert "1 file uploaded before the failure" in captured.err
    assert DATASET_UPLOADS[0][1] in captured.err
    assert DATASET_UPLOADS[1][1] in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""
    assert TOKEN not in captured.out
    assert TOKEN not in captured.err


def test_main_reports_the_partial_upload_and_exits_non_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)
    monkeypatch.setenv(TOKEN_ENV_VAR, TOKEN)

    with pytest.raises(SystemExit) as excinfo:
        main(["--push", "dataset"], api=FailingUploadApi(succeeding=2), root=root)

    assert excinfo.value.code not in (0, None)
    captured = capsys.readouterr()
    # The accounting goes to stderr, so an operator capturing only stderr still
    # learns whether the Hub is half-published; stdout claims no success.
    assert captured.err.startswith("error: ")
    assert DATASET_UPLOADS[0][1] in captured.err
    assert DATASET_UPLOADS[1][1] in captured.err
    assert DATASET_UPLOADS[2][1] in captured.err
    assert "2 files uploaded before the failure" in captured.err
    assert "partially published" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""
    assert TOKEN not in captured.out
    assert TOKEN not in captured.err
    assert str(root) not in captured.err


def test_push_plan_never_forwards_the_token_to_any_api_argument(tmp_path: Path) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)
    plan = build_plan("dataset", root=root)
    api = ArgumentRecordingApi()

    push_plan(plan, token=TOKEN, api=api)

    # Guard the whole call surface, not just the kwargs these two names use today:
    # a regression that forwards the token anywhere below is caught here.
    expected_calls = ["create_repo"] + ["upload_file"] * len(DATASET_UPLOADS)
    assert [name for name, _args, _kwargs in api.calls] == expected_calls
    for name, args, kwargs in api.calls:
        for value in args:
            assert TOKEN not in str(value), f"{name} received the token as a positional argument"
        for key, value in kwargs.items():
            assert TOKEN not in key, f"{name} received the token as a keyword name"
            assert TOKEN not in str(value), f"{name} received the token in {key}"


# --- rendering and CLI ----------------------------------------------------


def test_render_plan_names_the_repo_the_files_and_the_mode(tmp_path: Path) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)
    plan = build_plan("dataset", root=root)

    text = render_plan(plan, dry_run=True)

    assert plan.repo_id in text
    assert "dataset" in text
    assert "README.md" in text
    assert "data/master_catalog.parquet" in text
    assert "dry run" in text.lower()


def test_main_defaults_to_dry_run_and_uploads_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)

    main(["dataset"], api=ExplodingApi(), root=root)

    captured = capsys.readouterr()
    assert f"{DEFAULT_NAMESPACE}/ml-movie-catalog-2026" in captured.out
    assert "README.md" in captured.out
    assert TOKEN not in captured.out


def test_main_dry_run_flag_prints_the_plan_without_a_token(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], isolated_token: None
) -> None:
    root = _make_root(tmp_path, RECOMMENDER_UPLOADS)

    main(["--dry-run", "recommender"], api=ExplodingApi(), root=root)

    captured = capsys.readouterr()
    assert f"{DEFAULT_NAMESPACE}/ml-movie-recommender-2026" in captured.out
    assert "data/movie_latent_vectors.parquet" in captured.out
    assert captured.err == ""


def test_main_push_reports_the_upload_without_echoing_the_token(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _make_root(tmp_path, SENTIMENT_UPLOADS)
    monkeypatch.setenv(TOKEN_ENV_VAR, TOKEN)
    api = RecordingApi()

    main(["--push", "sentiment"], api=api, root=root)

    captured = capsys.readouterr()
    assert len(api.uploaded()) == len(SENTIMENT_UPLOADS)
    assert "model_int8.onnx" in captured.out
    assert TOKEN not in captured.out
    assert TOKEN not in captured.err


def test_main_push_without_a_token_reports_one_error_line_and_exits_non_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], isolated_token: None
) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)
    api = RecordingApi()

    with pytest.raises(SystemExit) as excinfo:
        main(["--push", "dataset"], api=api, root=root)

    assert excinfo.value.code not in (0, None)
    captured = capsys.readouterr()
    assert api.calls == []
    assert captured.err.count("\n") == 1
    assert captured.err.startswith("error: ")
    assert TOKEN_ENV_VAR in captured.err
    assert "Traceback" not in captured.err
    assert TOKEN not in captured.out
    assert TOKEN not in captured.err


def test_main_reports_a_refused_plan_as_one_error_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _make_root(tmp_path, SENTIMENT_UPLOADS)
    (root / SENTIMENT_UPLOADS[0][0]).unlink()
    monkeypatch.setenv(TOKEN_ENV_VAR, TOKEN)
    api = RecordingApi()

    with pytest.raises(SystemExit) as excinfo:
        main(["--push", "sentiment"], api=api, root=root)

    assert excinfo.value.code not in (0, None)
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ")
    assert "model_int8.onnx" in captured.err
    assert "Traceback" not in captured.err
    assert api.calls == []
    assert TOKEN not in captured.out
    assert TOKEN not in captured.err


def test_build_plan_for_sentiment_never_ships_a_metrics_file(tmp_path: Path) -> None:
    """The serving numbers stay internal, so the public repo has a fixed JSON surface."""
    root = _make_root(tmp_path, SENTIMENT_UPLOADS)

    plan = build_plan("sentiment", root=root)

    json_paths = sorted(u.repo_path for u in plan.uploads if u.repo_path.endswith(".json"))
    assert json_paths == ["config.json", "tokenizer.json", "tokenizer_config.json"]


def test_build_plan_for_recommender_never_ships_a_metrics_file(tmp_path: Path) -> None:
    """The gate figures stay internal, so the public repo has no metrics surface at all."""
    root = _make_root(tmp_path, RECOMMENDER_UPLOADS)

    plan = build_plan("recommender", root=root)

    published = sorted(u.repo_path for u in plan.uploads)
    assert published == [
        "README.md",
        "data/movie_item_recommendations.parquet",
        "data/movie_latent_vectors.parquet",
    ]


def test_build_plan_for_metrics_ships_the_four_gate_json_to_the_private_dataset(
    tmp_path: Path,
) -> None:
    """The gate figures leave the public repos and land in the private serving dataset."""
    root = _make_root(tmp_path, METRICS_UPLOADS)

    plan = build_plan("metrics", root=root)

    assert plan.repo_id == f"{DEFAULT_NAMESPACE}/ml-movie-serving-metrics"
    assert plan.repo_type == "dataset"
    assert plan.private is True
    assert [
        (upload.local_path.relative_to(root).as_posix(), upload.repo_path)
        for upload in plan.uploads
    ] == METRICS_UPLOADS


def test_push_plan_asks_the_hub_for_a_private_metrics_repository(tmp_path: Path) -> None:
    """A missing metrics repo must never be created public: the request says private."""
    root = _make_metrics_root(tmp_path)
    plan = build_plan("metrics", root=root)
    api = RecordingApi()

    push_plan(plan, token=TOKEN, api=api)

    assert api.call_names() == (
        ["create_repo"] + ["upload_file"] * len(METRICS_UPLOADS) + ["repo_info", "upload_file"]
    )
    assert api.calls[0][1] == {
        "repo_id": f"{DEFAULT_NAMESPACE}/ml-movie-serving-metrics",
        "repo_type": "dataset",
        "exist_ok": True,
        "private": True,
    }
    assert [repo_path for _local, repo_path in api.uploaded()] == [
        repo for _local, repo in METRICS_UPLOADS
    ] + ["manifest.json"]


def test_push_plan_writes_the_metrics_publish_manifest(tmp_path: Path) -> None:
    root = _make_metrics_root(tmp_path)
    plan = build_plan("metrics", root=root)
    api = RecordingApi(repo_sha="1" * 40)

    push_plan(plan, token=TOKEN, api=api)

    manifest_path = root / "manifests" / "ml-movie-serving-metrics.json"
    raw = manifest_path.read_bytes()
    assert raw.endswith(b"\n")
    assert b"\r\n" not in raw
    text = raw.decode("utf-8")
    assert TOKEN not in text
    manifest = json.loads(text)
    assert manifest["schema_version"] == 1
    assert manifest["artifact"] == "ml-movie-serving-metrics"
    assert manifest["hf_repo"] == plan.repo_id
    assert manifest["hf_revision_sha"] == "1" * 40
    assert re.fullmatch(r"[0-9a-f]{40}", manifest["data_git_commit"])
    assert datetime.fromisoformat(manifest["published_at"]).tzinfo is not None
    assert set(manifest["files"]) == {
        "recommender_metrics.json",
        "sentiment_metrics.json",
        "rag_metrics.json",
        "cloudflare_parity.json",
    }
    expected_generated_at = {
        "recommender_metrics.json": "2026-01-01T00:00:00+00:00",
        "sentiment_metrics.json": "2026-01-02T00:00:00+00:00",
        "rag_metrics.json": "2026-01-04T00:00:00+00:00",
        "cloudflare_parity.json": "2026-01-05T00:00:00+00:00",
    }
    for local, repo_path in METRICS_UPLOADS:
        data = (root / local).read_bytes()
        entry = manifest["files"][repo_path]
        assert entry["size_bytes"] == len(data)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
        assert entry["generated_at"] == expected_generated_at[repo_path]
        assert entry["pipeline_module"] == METRICS_PIPELINE_MODULES[repo_path]
        assert list(entry) == [
            key
            for key in (
                "size_bytes",
                "sha256",
                "generated_at",
                "gates_recomputed_at",
                "pipeline_module",
            )
            if key in entry
        ]
    assert "gates_recomputed_at" not in manifest["files"]["recommender_metrics.json"]
    assert (
        manifest["files"]["sentiment_metrics.json"]["gates_recomputed_at"]
        == "2026-01-03T00:00:00+00:00"
    )
    assert "gates_recomputed_at" not in manifest["files"]["rag_metrics.json"]
    assert "gates_recomputed_at" not in manifest["files"]["cloudflare_parity.json"]


def test_push_plan_metrics_uploads_the_manifest_after_asking_repo_info(
    tmp_path: Path,
) -> None:
    root = _make_metrics_root(tmp_path)
    plan = build_plan("metrics", root=root)
    api = RecordingApi(repo_sha="2" * 40)

    uploaded = push_plan(plan, token=TOKEN, api=api)

    assert api.call_names() == (
        ["create_repo"] + ["upload_file"] * len(METRICS_UPLOADS) + ["repo_info", "upload_file"]
    )
    assert api.calls[-2][1] == {"repo_id": plan.repo_id, "repo_type": plan.repo_type}
    manifest_path = root / "manifests" / "ml-movie-serving-metrics.json"
    assert api.calls[-1][1] == {
        "path_or_fileobj": str(manifest_path),
        "path_in_repo": "manifest.json",
        "repo_id": plan.repo_id,
        "repo_type": plan.repo_type,
    }
    assert [repo_path for repo_path, _size in uploaded] == [
        repo for _local, repo in METRICS_UPLOADS
    ] + ["manifest.json"]
    assert uploaded[-1][1] == manifest_path.stat().st_size


def test_push_plan_manifest_records_null_when_repo_info_has_no_sha(tmp_path: Path) -> None:
    root = _make_metrics_root(tmp_path)
    plan = build_plan("metrics", root=root)

    push_plan(plan, token=TOKEN, api=RecordingApi(repo_sha=None))

    manifest = json.loads(
        (root / "manifests" / "ml-movie-serving-metrics.json").read_text(encoding="utf-8")
    )
    assert manifest["hf_revision_sha"] is None


def test_push_plan_manifest_uses_null_for_missing_or_unreadable_generated_at(
    tmp_path: Path,
) -> None:
    root = _make_metrics_root(tmp_path)
    (root / "artifacts/recommender/recommender_metrics.json").write_text(
        '{"ndcg_at_10": 0.42}\n', encoding="utf-8"
    )
    (root / "artifacts/sentiment/sentiment_metrics.json").write_text("not json\n", encoding="utf-8")
    plan = build_plan("metrics", root=root)

    push_plan(plan, token=TOKEN, api=RecordingApi())

    manifest = json.loads(
        (root / "manifests" / "ml-movie-serving-metrics.json").read_text(encoding="utf-8")
    )
    files = manifest["files"]
    assert files["recommender_metrics.json"]["generated_at"] is None
    assert files["sentiment_metrics.json"]["generated_at"] is None
    assert "gates_recomputed_at" not in files["sentiment_metrics.json"]
    malformed = (root / "artifacts/sentiment/sentiment_metrics.json").read_bytes()
    assert files["sentiment_metrics.json"]["sha256"] == hashlib.sha256(malformed).hexdigest()


def test_push_plan_dataset_writes_no_manifest_and_never_asks_repo_info(tmp_path: Path) -> None:
    root = _make_root(tmp_path, DATASET_UPLOADS)
    plan = build_plan("dataset", root=root)
    api = RecordingApi()

    push_plan(plan, token=TOKEN, api=api)

    assert not (root / "manifests").exists()
    assert api.call_names() == ["create_repo"] + ["upload_file"] * len(DATASET_UPLOADS)
    assert "repo_info" not in api.call_names()
    assert all(
        call["path_in_repo"] != "manifest.json" for name, call in api.calls if name == "upload_file"
    )


def test_push_plan_manifest_upload_failure_reports_the_four_uploaded_json(
    tmp_path: Path,
) -> None:
    root = _make_metrics_root(tmp_path)
    plan = build_plan("metrics", root=root)
    api = FailingUploadApi(succeeding=4)

    with pytest.raises(PushFailed) as excinfo:
        push_plan(plan, token=TOKEN, api=api)

    failure = excinfo.value
    assert failure.uploaded == [
        (upload.repo_path, upload.local_path.stat().st_size) for upload in plan.uploads
    ]
    assert failure.failed_path == "manifest.json"
    message = str(failure)
    assert "manifest.json" in message
    assert "4 files uploaded before the failure" in message
    assert TOKEN not in message
    assert str(root) not in message


def test_run_publish_dry_run_metrics_writes_no_manifest(tmp_path: Path) -> None:
    root = _make_metrics_root(tmp_path)

    result = run_publish("metrics", api=ExplodingApi(), root=root)

    assert result["dry_run"] is True
    assert result["uploaded"] == []
    assert [upload.repo_path for upload in result["plan"].uploads] == [
        repo for _local, repo in METRICS_UPLOADS
    ]
    assert not (root / "manifests" / "ml-movie-serving-metrics.json").exists()
    assert not (root / "manifests").exists()


@pytest.mark.parametrize(
    ("target", "repo_id", "repo_type", "uploads"),
    [
        ("dataset", f"{DEFAULT_NAMESPACE}/ml-movie-catalog-2026", "dataset", DATASET_UPLOADS),
        (
            "sentiment",
            f"{DEFAULT_NAMESPACE}/movie-review-sentiment-onnx-int8",
            "model",
            SENTIMENT_UPLOADS,
        ),
        (
            "recommender",
            f"{DEFAULT_NAMESPACE}/ml-movie-recommender-2026",
            "dataset",
            RECOMMENDER_UPLOADS,
        ),
    ],
)
def test_push_plan_never_asks_for_a_private_public_target(
    tmp_path: Path, target: str, repo_id: str, repo_type: str, uploads: list[tuple[str, str]]
) -> None:
    """The private flag belongs to the metrics target alone: a public create call is unchanged."""
    root = _make_root(tmp_path, uploads)
    api = RecordingApi()

    push_plan(build_plan(target, root=root), token=TOKEN, api=api)

    assert api.calls[0][1] == {"repo_id": repo_id, "repo_type": repo_type, "exist_ok": True}


def test_build_plan_for_metrics_fails_closed_when_one_gate_json_is_missing(tmp_path: Path) -> None:
    root = _make_root(tmp_path, METRICS_UPLOADS[:-1])

    with pytest.raises(ValueError, match=r"cloudflare_parity\.json"):
        build_plan("metrics", root=root)
