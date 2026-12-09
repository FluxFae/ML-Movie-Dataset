"""Offline tests for the Cloudflare Workers AI embedding parity gate.

No test touches the network and no test needs a real token: the HTTP transport and
the local encoder are injected, and the fake transport records every request so the
tests can prove the batching and the "never echo a secret" contract.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_movie_data.rag import cloudflare_parity as parity
from ml_movie_data.rag.cloudflare_parity import (
    ACCOUNT_ID_ENV_VAR,
    CLOUDFLARE_MODEL_ID,
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_OUT_PATH,
    GATE_MEAN_COSINE,
    GATE_MIN_COSINE,
    GATE_MIN_TOP_K_AGREEMENT,
    MAX_BATCH_TEXTS,
    TOKEN_ENV_VAR,
    CloudflareParityError,
    ParityGateError,
    check_thresholds,
    compare_top_k,
    embed_with_workers_ai,
    main,
    parse_cloudflare_vectors,
    render_report,
    resolve_account_id,
    resolve_token,
    run_parity_gate,
    select_sample,
)

DIM = 768
TOKEN = "cf_FAKE_TOKEN_THAT_MUST_NEVER_BE_PRINTED"
ACCOUNT_ID = "0123456789abcdef0123456789abcdef"


def _unit(vector: np.ndarray) -> np.ndarray:
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def _base_vector(text: str, dim: int = DIM) -> np.ndarray:
    """Deterministic pseudo-random vector per text, so every run sees the same data."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    return _unit(rng.standard_normal(dim).astype(np.float32))


def _rotate(vector: np.ndarray, cosine: float, *, seed: int = 0) -> np.ndarray:
    """A vector whose cosine against `vector` is exactly `cosine`."""
    unit = _unit(np.asarray(vector, dtype=np.float64))
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(unit.shape[0])
    orthogonal = noise - noise.dot(unit) * unit
    orthogonal /= np.linalg.norm(orthogonal)
    rotated = cosine * unit + np.sqrt(max(0.0, 1.0 - cosine**2)) * orthogonal
    return rotated.astype(np.float32)


class FakeEncoder:
    """Deterministic stand-in for the local `google/embeddinggemma-2` encoder."""

    name = "hf:google/embeddinggemma-2@fake"

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        return np.stack([_base_vector(text, self.dim) for text in texts])


class ExplodingEncoder:
    """Encoder that fails the test if the local model is used."""

    name = "hf:google/embeddinggemma-2@never-loaded"
    dim = DIM

    def encode(self, texts: list[str]) -> np.ndarray:
        raise AssertionError("the local encoder must not run here")


class FakeTransport:
    """Records each request and answers from a responder; never opens a socket."""

    def __init__(self, responder: Any) -> None:
        self.responder = responder
        self.requests: list[dict[str, Any]] = []

    def __call__(
        self, url: str, *, headers: dict[str, str], payload: dict[str, Any]
    ) -> tuple[int, bytes]:
        self.requests.append({"url": url, "headers": dict(headers), "payload": dict(payload)})
        result = self.responder(payload)
        if isinstance(result, tuple):
            return result
        return 200, json.dumps(result).encode("utf-8")

    def sent_texts(self) -> list[list[str]]:
        return [list(request["payload"]["input"]) for request in self.requests]


class ExplodingTransport:
    """Transport that fails the test if anything is requested."""

    def __call__(
        self, url: str, *, headers: dict[str, str], payload: dict[str, Any]
    ) -> tuple[int, bytes]:
        raise AssertionError("no request may be made here")


def _responder(cosine_for: Any = None) -> Any:
    """Build a Workers AI responder whose vectors have a per-text cosine to the local one."""

    def responder(payload: dict[str, Any]) -> dict[str, Any]:
        rows: list[list[float]] = []
        for index, text in enumerate(payload["input"]):
            target = 0.9999 if cosine_for is None else float(cosine_for(text))
            rows.append([float(value) for value in _rotate(_base_vector(text), target, seed=index)])
        return {"success": True, "result": {"data": rows}}

    return responder


def _corpus(documents: int = 8) -> tuple[pd.DataFrame, np.ndarray]:
    chunks = pd.DataFrame(
        [
            {
                "tmdb_id": 100 + index,
                "chunk_ordinal": 0,
                "chunk_count": 1,
                "origin": "plot",
                "title": f"Movie {index} ({2000 + index})",
                "year": 2000 + index,
                "plot_source": "cmu",
                "plot_license": "CC-BY-SA-3.0",
                "text": f"Unique plot text number {index} about a completely different story.",
            }
            for index in range(documents)
        ]
    )
    from ml_movie_data.rag.embedder import build_document_text

    texts = [
        build_document_text(str(row["text"]), row.get("title")) for row in chunks.to_dict("records")
    ]
    return chunks, np.stack([_base_vector(text) for text in texts])


def _write_artifacts(tmp_path: Path, *, queries: int = 4, documents: int = 8) -> Path:
    from ml_movie_data.rag.embedder import build_query_text

    chunks, embeddings = _corpus(documents)
    chunks.to_parquet(tmp_path / "rag_chunks.parquet", index=False)
    np.save(tmp_path / "rag_embeddings.npy", embeddings)
    rows = []
    for index in range(queries):
        query = f"query number {index} about a film"
        prompted = build_query_text(query)
        rows.append(
            {
                "query": query,
                "relevant_tmdb_ids": np.array([100 + index % documents]),
                "prompted_query": prompted,
                "query_vector": [float(value) for value in _base_vector(prompted)],
            }
        )
    pd.DataFrame(rows).to_parquet(tmp_path / "rag_eval_cases.parquet", index=False)
    return tmp_path


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the repository dotenv files and any real credentials out of every test."""
    monkeypatch.setattr(parity, "load_environment", lambda *args, **kwargs: [])
    monkeypatch.delenv(ACCOUNT_ID_ENV_VAR, raising=False)
    monkeypatch.delenv(TOKEN_ENV_VAR, raising=False)


# --- credentials ----------------------------------------------------------


def test_missing_account_id_raises_naming_the_variable(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(TOKEN_ENV_VAR, TOKEN)

    with pytest.raises(ValueError, match=ACCOUNT_ID_ENV_VAR):
        resolve_account_id()

    captured = capsys.readouterr()
    assert TOKEN not in captured.out
    assert TOKEN not in captured.err


def test_missing_token_raises_naming_the_variable(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ACCOUNT_ID_ENV_VAR, ACCOUNT_ID)

    with pytest.raises(ValueError, match=TOKEN_ENV_VAR):
        resolve_token()

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_credentials_come_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ACCOUNT_ID_ENV_VAR, ACCOUNT_ID)
    monkeypatch.setenv(TOKEN_ENV_VAR, TOKEN)

    assert resolve_account_id() == ACCOUNT_ID
    assert resolve_token() == TOKEN


# --- response parsing -----------------------------------------------------


def test_success_false_response_is_a_hard_failure_without_the_payload() -> None:
    body = json.dumps({"success": False, "errors": [{"code": 7000}], "result": {}}).encode()

    with pytest.raises(CloudflareParityError, match="success") as excinfo:
        parse_cloudflare_vectors(body, expected_rows=1, dim=DIM)

    assert "7000" not in str(excinfo.value)


def test_missing_data_block_is_a_hard_failure() -> None:
    body = json.dumps({"success": True, "result": {}}).encode()

    with pytest.raises(CloudflareParityError, match="result.data"):
        parse_cloudflare_vectors(body, expected_rows=1, dim=DIM)


def test_a_767_dimension_row_is_a_hard_failure() -> None:
    body = json.dumps({"success": True, "result": {"data": [[0.5] * 767]}}).encode()

    with pytest.raises(CloudflareParityError, match="767"):
        parse_cloudflare_vectors(body, expected_rows=1, dim=DIM)


def test_row_count_mismatch_is_a_hard_failure() -> None:
    body = json.dumps({"success": True, "result": {"data": [[0.5] * DIM]}}).encode()

    with pytest.raises(CloudflareParityError, match="returned 1 vectors for 2 texts"):
        parse_cloudflare_vectors(body, expected_rows=2, dim=DIM)


def test_a_non_json_body_is_a_hard_failure() -> None:
    with pytest.raises(CloudflareParityError, match="JSON"):
        parse_cloudflare_vectors(b"<html>oops</html>", expected_rows=1, dim=DIM)


# --- batching -------------------------------------------------------------


def test_batching_never_sends_more_than_100_texts_per_request() -> None:
    transport = FakeTransport(_responder())

    vectors = embed_with_workers_ai(
        [f"text number {index}" for index in range(250)],
        account_id=ACCOUNT_ID,
        token=TOKEN,
        transport=transport,
    )

    assert vectors.shape == (250, DIM)
    assert [len(batch) for batch in transport.sent_texts()] == [100, 100, 50]
    assert all(len(batch) <= MAX_BATCH_TEXTS for batch in transport.sent_texts())
    assert transport.requests[0]["url"] == (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{ACCOUNT_ID}/ai/run/@cf/google/embeddinggemma-2"
    )
    assert transport.requests[0]["headers"]["Authorization"] == f"Bearer {TOKEN}"


def test_an_http_failure_names_the_status_and_never_the_token(
    capsys: pytest.CaptureFixture[str],
) -> None:
    transport = FakeTransport(lambda payload: (401, b'{"success":false}'))

    with pytest.raises(CloudflareParityError, match="401") as excinfo:
        embed_with_workers_ai(
            ["only text"], account_id=ACCOUNT_ID, token=TOKEN, transport=transport
        )

    assert TOKEN not in str(excinfo.value)
    captured = capsys.readouterr()
    assert TOKEN not in captured.out
    assert TOKEN not in captured.err


# --- thresholds -----------------------------------------------------------


def test_check_thresholds_names_the_mean_cosine_failure() -> None:
    result = check_thresholds(GATE_MEAN_COSINE - 0.01, 0.99, 1.0)

    assert result["passed"] is False
    assert result["failed_thresholds"] == ["mean_cosine"]


def test_check_thresholds_names_the_min_cosine_failure() -> None:
    result = check_thresholds(0.999, GATE_MIN_COSINE - 0.01, 1.0)

    assert result["passed"] is False
    assert result["failed_thresholds"] == ["min_cosine"]


def test_check_thresholds_names_the_agreement_failure() -> None:
    result = check_thresholds(0.999, 0.99, GATE_MIN_TOP_K_AGREEMENT - 0.01)

    assert result["passed"] is False
    assert result["failed_thresholds"] == ["top_k_agreement"]


def test_check_thresholds_passes_at_the_exact_thresholds() -> None:
    result = check_thresholds(GATE_MEAN_COSINE, GATE_MIN_COSINE, GATE_MIN_TOP_K_AGREEMENT)

    assert result["passed"] is True
    assert result["failed_thresholds"] == []


# --- top-k agreement ------------------------------------------------------


def test_top_k_agreement_counts_four_of_five_as_passing() -> None:
    comparison = compare_top_k([1, 2, 3, 4, 5], [1, 2, 3, 4, 9])

    assert comparison["matches"] == 4
    assert comparison["passed"] is True


def test_top_k_agreement_counts_three_of_five_as_failing() -> None:
    comparison = compare_top_k([1, 2, 3, 4, 5], [1, 2, 3, 9, 8])

    assert comparison["matches"] == 3
    assert comparison["passed"] is False


# --- sample selection -----------------------------------------------------


def test_sample_selection_is_deterministic_and_uses_the_model_prompts(tmp_path: Path) -> None:
    from ml_movie_data.rag.embedder import PROMPT_QUERY

    artifacts = _write_artifacts(tmp_path)

    first = select_sample(artifacts, sample_size=3)
    second = select_sample(artifacts, sample_size=3)

    assert first.query_texts == second.query_texts
    assert first.document_texts == second.document_texts
    assert first.document_indices == second.document_indices
    assert len(first.query_texts) == 3
    assert len(first.document_texts) == 3
    assert all(text.startswith(PROMPT_QUERY) for text in first.query_texts)
    assert all(text.startswith("title: ") for text in first.document_texts)
    # The sample is a seeded permutation of the exported cases, not its head order.
    assert set(first.query_texts) <= {
        f"task: search result | query: query number {index} about a film" for index in range(4)
    }
    assert first.query_texts != tuple(
        f"task: search result | query: query number {index} about a film" for index in range(3)
    )


def test_default_paths_are_absolute_and_inside_the_repository() -> None:
    assert DEFAULT_ARTIFACTS_DIR.is_absolute()
    assert DEFAULT_ARTIFACTS_DIR.parts[-2:] == ("artifacts", "rag")
    assert DEFAULT_OUT_PATH == DEFAULT_ARTIFACTS_DIR / "cloudflare_parity.json"


# --- the gate end to end --------------------------------------------------


def test_a_mean_cosine_below_the_threshold_fails_and_names_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    artifacts = _write_artifacts(tmp_path)
    out = tmp_path / "cloudflare_parity.json"
    transport = FakeTransport(_responder(lambda text: 0.98))

    with pytest.raises(ParityGateError, match="mean_cosine") as excinfo:
        run_parity_gate(
            artifacts,
            out=out,
            sample_size=4,
            encoder=FakeEncoder(),
            transport=transport,
            account_id=ACCOUNT_ID,
            token=TOKEN,
        )

    assert excinfo.value.report["failed_thresholds"] == ["mean_cosine"]
    assert out.exists() is False
    assert TOKEN not in json.dumps(excinfo.value.report)
    captured = capsys.readouterr()
    assert TOKEN not in captured.out
    assert TOKEN not in captured.err


def test_a_single_low_cosine_sample_fails_the_min_cosine_threshold(tmp_path: Path) -> None:
    artifacts = _write_artifacts(tmp_path)

    def cosine_for(text: str) -> float:
        # 0.94 keeps the mean above its floor, so only the minimum can fail.
        return 0.94 if "query number 0 " in text else 0.9999

    with pytest.raises(ParityGateError, match="min_cosine") as excinfo:
        run_parity_gate(
            artifacts,
            out=tmp_path / "cloudflare_parity.json",
            sample_size=4,
            encoder=FakeEncoder(),
            transport=FakeTransport(_responder(cosine_for)),
            account_id=ACCOUNT_ID,
            token=TOKEN,
        )

    report = excinfo.value.report
    assert report["failed_thresholds"] == ["min_cosine"]
    assert report["worst_samples"][0]["cosine"] < GATE_MIN_COSINE


def test_a_passing_run_writes_the_artifact_with_the_expected_keys(tmp_path: Path) -> None:
    artifacts = _write_artifacts(tmp_path)
    out = tmp_path / "cloudflare_parity.json"
    transport = FakeTransport(_responder())

    report = run_parity_gate(
        artifacts,
        out=out,
        sample_size=4,
        encoder=FakeEncoder(),
        transport=transport,
        account_id=ACCOUNT_ID,
        token=TOKEN,
    )

    assert report["passed"] is True
    assert report["failed_thresholds"] == []
    assert report["sample"] == {
        "queries": 4,
        "documents": 4,
        "total": 8,
        "seed": report["sample"]["seed"],
    }
    assert report["models"] == {
        "local": "hf:google/embeddinggemma-2@fake",
        "cloudflare": CLOUDFLARE_MODEL_ID,
    }
    assert report["cosine"]["mean"] >= GATE_MEAN_COSINE
    assert report["cosine"]["min"] >= GATE_MIN_COSINE
    assert report["top_k"]["agreement_rate"] == 1.0

    written = json.loads(out.read_text(encoding="utf-8"))
    assert set(written) == {
        "generated_at",
        "models",
        "sample",
        "cosine",
        "top_k",
        "thresholds",
        "failing_samples",
        "worst_samples",
        "failed_thresholds",
        "passed",
    }
    assert written["passed"] is True
    assert written["thresholds"]["mean_cosine"] == GATE_MEAN_COSINE
    assert written["thresholds"]["min_cosine"] == GATE_MIN_COSINE
    assert written["thresholds"]["top_k_agreement"] == GATE_MIN_TOP_K_AGREEMENT
    assert written["failing_samples"] == []
    assert written["top_k"]["agreement_rate"] == 1.0
    assert TOKEN not in out.read_text(encoding="utf-8")
    assert TOKEN not in render_report(report)
    assert [len(batch) for batch in transport.sent_texts()] == [4, 4]


def test_skip_local_reuses_the_stored_vectors_without_loading_the_model(tmp_path: Path) -> None:
    artifacts = _write_artifacts(tmp_path)

    report = run_parity_gate(
        artifacts,
        out=tmp_path / "cloudflare_parity.json",
        sample_size=4,
        skip_local=True,
        encoder=ExplodingEncoder(),
        transport=FakeTransport(_responder()),
        account_id=ACCOUNT_ID,
        token=TOKEN,
    )

    assert report["passed"] is True
    assert report["models"]["local"] == "unknown"


def test_a_success_false_response_fails_the_run_and_writes_nothing(tmp_path: Path) -> None:
    artifacts = _write_artifacts(tmp_path)
    out = tmp_path / "cloudflare_parity.json"

    with pytest.raises(CloudflareParityError, match="success"):
        run_parity_gate(
            artifacts,
            out=out,
            sample_size=4,
            encoder=FakeEncoder(),
            transport=FakeTransport(lambda payload: (200, b'{"success":false,"result":{}}')),
            account_id=ACCOUNT_ID,
            token=TOKEN,
        )

    assert out.exists() is False


def test_the_gate_needs_no_credentials_when_they_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = _write_artifacts(tmp_path)
    transport = FakeTransport(_responder())
    monkeypatch.setenv(ACCOUNT_ID_ENV_VAR, ACCOUNT_ID)

    with pytest.raises(ValueError, match=TOKEN_ENV_VAR):
        run_parity_gate(artifacts, sample_size=4, encoder=FakeEncoder(), transport=transport)

    assert transport.requests == []


# --- CLI ------------------------------------------------------------------


def test_dry_run_selects_the_sample_and_makes_no_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    artifacts = _write_artifacts(tmp_path)

    main(
        ["--artifacts-dir", str(artifacts), "--sample-size", "3", "--dry-run"],
        transport=ExplodingTransport(),
        encoder=ExplodingEncoder(),
    )

    captured = capsys.readouterr()
    plan = " ".join(captured.out.split())
    assert captured.err == ""
    assert "dry run" in captured.out.lower()
    assert "queries: 3" in plan
    assert "documents: 3" in plan
    assert TOKEN not in captured.out


def test_main_fails_without_a_token_and_never_requests_anything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = _write_artifacts(tmp_path)
    out = tmp_path / "cloudflare_parity.json"
    monkeypatch.setenv(ACCOUNT_ID_ENV_VAR, ACCOUNT_ID)

    with pytest.raises(SystemExit) as excinfo:
        main(
            ["--artifacts-dir", str(artifacts), "--sample-size", "2", "--out", str(out)],
            transport=ExplodingTransport(),
            encoder=FakeEncoder(),
        )
    assert excinfo.value.code == 1

    captured = capsys.readouterr()
    assert TOKEN not in captured.out
    assert TOKEN not in captured.err
    assert out.exists() is False


def test_main_reports_the_passing_gate_and_the_artifact_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = _write_artifacts(tmp_path)
    out = tmp_path / "cloudflare_parity.json"
    monkeypatch.setenv(ACCOUNT_ID_ENV_VAR, ACCOUNT_ID)
    monkeypatch.setenv(TOKEN_ENV_VAR, TOKEN)

    main(
        [
            "--artifacts-dir",
            str(artifacts),
            "--sample-size",
            "4",
            "--out",
            str(out),
            "--skip-local",
        ],
        transport=FakeTransport(_responder()),
        encoder=ExplodingEncoder(),
    )

    captured = capsys.readouterr()
    assert out.is_file()
    assert "passed" in captured.out
    assert "agreement" in captured.out
    assert str(out) in captured.out
    assert TOKEN not in captured.out
    assert TOKEN not in captured.err


def test_main_exits_non_zero_and_writes_nothing_when_the_gate_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts = _write_artifacts(tmp_path)
    out = tmp_path / "cloudflare_parity.json"
    monkeypatch.setenv(ACCOUNT_ID_ENV_VAR, ACCOUNT_ID)
    monkeypatch.setenv(TOKEN_ENV_VAR, TOKEN)

    with pytest.raises(SystemExit):
        main(
            [
                "--artifacts-dir",
                str(artifacts),
                "--sample-size",
                "4",
                "--out",
                str(out),
                "--skip-local",
            ],
            transport=FakeTransport(_responder(lambda text: 0.5)),
            encoder=ExplodingEncoder(),
        )

    captured = capsys.readouterr()
    assert "failed" in captured.out
    assert "mean_cosine" in captured.out
    assert out.exists() is False
    assert TOKEN not in captured.out


def test_main_reports_a_missing_credential_without_a_traceback(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.setattr(parity, "load_environment", lambda *a, **k: [])
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert "CLOUDFLARE_ACCOUNT_ID" in captured.err
    assert "Traceback" not in captured.err


def test_parse_rejects_a_nan_component_instead_of_passing_the_gate() -> None:
    body = json.dumps({"success": True, "result": {"data": [[float("nan")] * DIM]}}).encode()
    with pytest.raises(CloudflareParityError, match="NaN or infinite"):
        parse_cloudflare_vectors(body, expected_rows=1, dim=DIM)


def test_check_thresholds_fails_closed_on_a_non_finite_metric() -> None:
    result = check_thresholds(float("nan"), 1.0, 1.0)
    assert result["passed"] is False
    assert "non_finite_metric" in result["failed_thresholds"]


def test_select_sample_applies_the_seed_to_the_exported_cases(tmp_path: Path) -> None:
    artifacts = _write_artifacts(tmp_path)
    first = select_sample(artifacts, sample_size=2, seed=1)
    again = select_sample(artifacts, sample_size=2, seed=1)
    other = select_sample(artifacts, sample_size=2, seed=99)
    assert first.query_texts == again.query_texts
    assert (first.query_texts, first.relevant_tmdb_ids) != (
        other.query_texts,
        other.relevant_tmdb_ids,
    )


def test_resolve_token_reads_a_custom_variable_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(TOKEN_ENV_VAR, raising=False)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN_PROJECT", TOKEN)
    assert resolve_token(name="CLOUDFLARE_API_TOKEN_PROJECT") == TOKEN
    with pytest.raises(ValueError, match=TOKEN_ENV_VAR):
        resolve_token()
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN_PROJECT", raising=False)
    with pytest.raises(ValueError, match="CLOUDFLARE_API_TOKEN_PROJECT"):
        resolve_token(name="CLOUDFLARE_API_TOKEN_PROJECT")


def test_http_failure_reports_the_cloudflare_error_and_never_the_token() -> None:
    body = json.dumps(
        {
            "success": False,
            "errors": [{"code": 10000, "message": "Authentication error"}],
            "messages": [],
            "result": None,
        }
    ).encode()

    def failing_transport(url: str, *, headers: dict[str, str], payload: object):
        return 401, body

    with pytest.raises(CloudflareParityError) as excinfo:
        embed_with_workers_ai(
            ["one text"], account_id=ACCOUNT_ID, token=TOKEN, transport=failing_transport
        )
    message = str(excinfo.value)
    assert "HTTP 401" in message
    assert "10000 Authentication error" in message
    assert "Workers AI: Read" in message
    assert TOKEN not in message


def test_http_failure_without_an_error_envelope_still_names_the_status() -> None:
    def failing_transport(url: str, *, headers: dict[str, str], payload: object):
        return 500, b"<html>upstream</html>"

    with pytest.raises(CloudflareParityError, match="HTTP 500"):
        embed_with_workers_ai(
            ["one text"], account_id=ACCOUNT_ID, token=TOKEN, transport=failing_transport
        )


def _openai_body(vectors: list[list[float]]) -> bytes:
    return json.dumps(
        {
            "success": True,
            "result": {
                "object": "list",
                "model": CLOUDFLARE_MODEL_ID,
                "data": [
                    {"object": "embedding", "index": index, "embedding": vector}
                    for index, vector in enumerate(vectors)
                ],
                "usage": {"prompt_tokens": 8, "total_tokens": 8},
            },
        }
    ).encode()


def test_parse_accepts_the_openai_embedding_shape() -> None:
    body = _openai_body([[0.5] * DIM, [0.25] * DIM])
    matrix = parse_cloudflare_vectors(body, expected_rows=2, dim=DIM)
    assert matrix.shape == (2, DIM)
    assert matrix[0][0] == pytest.approx(0.5)


def test_parse_rejects_embeddings_returned_out_of_order() -> None:
    body = json.dumps(
        {
            "success": True,
            "result": {
                "data": [
                    {"object": "embedding", "index": 1, "embedding": [0.5] * DIM},
                    {"object": "embedding", "index": 0, "embedding": [0.25] * DIM},
                ]
            },
        }
    ).encode()
    with pytest.raises(CloudflareParityError, match="out of order"):
        parse_cloudflare_vectors(body, expected_rows=2, dim=DIM)


def test_parse_rejects_a_row_without_an_index() -> None:
    body = json.dumps(
        {
            "success": True,
            "result": {
                "data": [
                    {"object": "embedding", "index": 0, "embedding": [0.5] * DIM},
                    {"object": "embedding", "embedding": [0.25] * DIM},
                ]
            },
        }
    ).encode()
    with pytest.raises(CloudflareParityError, match="index"):
        parse_cloudflare_vectors(body, expected_rows=2, dim=DIM)


def test_parse_rejects_a_non_integer_index_as_a_parity_error() -> None:
    body = json.dumps(
        {
            "success": True,
            "result": {
                "data": [
                    {"object": "embedding", "index": "zero", "embedding": [0.5] * DIM},
                ]
            },
        }
    ).encode()
    with pytest.raises(CloudflareParityError, match="index"):
        parse_cloudflare_vectors(body, expected_rows=1, dim=DIM)


def test_embed_sends_the_input_key_this_model_expects() -> None:
    seen: list[object] = []

    def transport(url: str, *, headers: dict[str, str], payload: object):
        seen.append(payload)
        texts = payload["input"]
        return 200, _openai_body([[0.1] * DIM for _ in texts])

    matrix = embed_with_workers_ai(
        ["a", "b"], account_id=ACCOUNT_ID, token=TOKEN, transport=transport
    )
    assert seen == [{"input": ["a", "b"]}]
    assert matrix.shape == (2, DIM)
