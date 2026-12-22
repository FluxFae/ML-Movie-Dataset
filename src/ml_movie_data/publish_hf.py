"""Publish the exported artifacts to the Hugging Face Hub, dry-run by default.

A publish is two steps that a reviewer can inspect separately. Planning is pure:
it maps one target (``dataset``, ``sentiment``, ``recommender`` or ``metrics``)
onto the ordered ``(local_path, repo_path)`` upload list plus the target
repository id, and
it refuses before any network call when a required local file is missing or when a
path is one of the things that must never leave this machine: a dotenv file,
``.git``, ``.venv``, the raw ``data/`` datasets or the Wikipedia plot growth cache.
The ``metrics`` target is the one exception to "no figures on the Hub": the four
gate JSONs go to the **private** ``ml-movie-serving-metrics`` dataset, and nothing
from that target may ever be shipped to a public repository.
A path that resolves outside the checkout is refused too, because a symlink or a
``..`` segment could otherwise ship a file nothing in this repository reviews.
Pushing takes that plan, requires ``HF_TOKEN`` in the environment and uploads each
file through an injected ``HfApi``. The token is never printed, logged, stored or
included in a summary: neither the dry-run plan nor the push report contains it.
When a push fails partway -- while creating the repository, while reading a file that
vanished mid-flight, or while uploading -- ``PushFailed`` reports which repository
paths already reached the Hub, and the CLI prints that accounting as a single
``error: ...`` line on stderr before exiting non-zero, so a half-published
repository is visible to an operator who captured only stderr. A failure that
uploaded nothing says so instead of claiming a partial publish.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NAMESPACE = "FluxFae"
NAMESPACE_ENV_VAR = "HF_NAMESPACE"
TOKEN_ENV_VAR = "HF_TOKEN"
GROWTH_CACHE = Path("artifacts") / "catalog" / "wikipedia_plot_cache.jsonl"
REFUSED_NAMES = (".git", ".venv")
DOTENV_PREFIX = ".env"
RAW_DATA_DIR = "data"
MANIFEST_ARTIFACT = "ml-movie-serving-metrics"
MANIFEST_REPO_PATH = "manifest.json"
MANIFEST_RELATIVE_PATH = Path("manifests") / f"{MANIFEST_ARTIFACT}.json"
METRICS_PIPELINE_MODULES: dict[str, str] = {
    "recommender_metrics.json": "ml_movie_data.recommender.train_recommender",
    "sentiment_metrics.json": "ml_movie_data.sentiment.train_sentiment",
    "rag_metrics.json": "ml_movie_data.rag.build_rag_index",
    "cloudflare_parity.json": "ml_movie_data.rag.cloudflare_parity",
}


@dataclass(frozen=True)
class Target:
    """One publishable destination: its Hub repository and its ordered upload list."""

    repo_type: str
    repo_name: str
    files: tuple[tuple[str, str], ...]
    private: bool = False


TARGETS: dict[str, Target] = {
    "dataset": Target(
        repo_type="dataset",
        repo_name="ml-movie-catalog-2026",
        files=(
            ("artifacts/catalog/master_catalog.parquet", "data/master_catalog.parquet"),
            (
                "artifacts/catalog/master_catalog_enriched.parquet",
                "data/master_catalog_enriched.parquet",
            ),
            ("artifacts/catalog/catalog_join_report.json", "data/catalog_join_report.json"),
            (
                "artifacts/catalog/wikipedia_enrichment_report.json",
                "data/wikipedia_enrichment_report.json",
            ),
            ("docs/DATASET_CARD.md", "README.md"),
        ),
    ),
    "sentiment": Target(
        repo_type="model",
        repo_name="movie-review-sentiment-onnx-int8",
        files=(
            ("artifacts/sentiment/onnx_int8/model_int8.onnx", "model_int8.onnx"),
            ("artifacts/sentiment/onnx_int8/config.json", "config.json"),
            ("artifacts/sentiment/onnx_int8/tokenizer.json", "tokenizer.json"),
            ("artifacts/sentiment/onnx_int8/tokenizer_config.json", "tokenizer_config.json"),
            ("docs/MODEL_CARD.md", "README.md"),
        ),
    ),
    "recommender": Target(
        repo_type="dataset",
        repo_name="ml-movie-recommender-2026",
        files=(
            (
                "artifacts/recommender/movie_latent_vectors.parquet",
                "data/movie_latent_vectors.parquet",
            ),
            (
                "artifacts/recommender/movie_item_recommendations.parquet",
                "data/movie_item_recommendations.parquet",
            ),
            ("docs/DATASET_CARD_RECOMMENDER.md", "README.md"),
        ),
    ),
    "metrics": Target(
        repo_type="dataset",
        repo_name="ml-movie-serving-metrics",
        private=True,
        files=(
            ("artifacts/recommender/recommender_metrics.json", "recommender_metrics.json"),
            ("artifacts/sentiment/sentiment_metrics.json", "sentiment_metrics.json"),
            ("artifacts/rag/rag_metrics.json", "rag_metrics.json"),
            ("artifacts/rag/cloudflare_parity.json", "cloudflare_parity.json"),
        ),
    ),
}


@dataclass(frozen=True)
class Upload:
    """One local file and the path it takes inside the Hub repository."""

    local_path: Path
    repo_path: str


@dataclass(frozen=True)
class UploadPlan:
    """The complete, ordered upload set for one target."""

    target: str
    repo_id: str
    repo_type: str
    uploads: tuple[Upload, ...]
    private: bool = False
    root: Path | None = None


def _file_count(count: int) -> str:
    """Render ``count`` with a matching plural, so a report reads as prose."""
    return f"{count} file" if count == 1 else f"{count} files"


def _uploaded_summary(uploaded: list[tuple[str, int]]) -> str:
    """Render the uploaded repository paths and sizes; never a local path or token."""
    if not uploaded:
        return "nothing"
    return ", ".join(f"{repo_path} ({size} bytes)" for repo_path, size in uploaded)


class PushFailed(RuntimeError):
    """A push that stopped partway, carrying the exact Hub state it left behind.

    ``uploaded`` holds ``(repo_path, size_bytes)`` for every file that reached the
    Hub, in plan order, and ``failed_path`` is the repository path that failed to
    upload (or the repository id when the repository itself could not be created).
    ``action`` names the step that failed. The message names only repository paths,
    so it never leaks the token or a local absolute path, and it claims a partial
    publish only when at least one file reached the Hub.
    """

    def __init__(
        self, uploaded: list[tuple[str, int]], failed_path: str, *, action: str = "uploading"
    ) -> None:
        self.uploaded = list(uploaded)
        self.failed_path = failed_path
        self.action = action
        hub_state = "the Hub is partially published" if self.uploaded else "the Hub is unchanged"
        super().__init__(
            f"push failed while {action} {failed_path}: "
            f"{_file_count(len(self.uploaded))} uploaded before the failure "
            f"(already on the Hub: {_uploaded_summary(self.uploaded)}); "
            f"{hub_state}"
        )


def _refusal_reason(path: Path, root: Path) -> str | None:
    """Return why ``path`` must never be published, or ``None`` when it may be."""
    resolved = Path(path).resolve()
    for part in resolved.parts:
        if part in REFUSED_NAMES:
            return f"it is inside {part} (repository metadata or a virtualenv)"
        if part.startswith(DOTENV_PREFIX):
            return "it is a dotenv file, which can hold credentials"
    try:
        relative = resolved.relative_to(Path(root).resolve())
    except ValueError:
        # A symlink or a ``..`` segment can resolve past the checkout; uploading it
        # would ship whatever it points at, so an escaping path fails closed.
        return "it resolves outside the checkout (such a path cannot be reviewed here)"
    if RAW_DATA_DIR in relative.parts:
        return f"it is inside {RAW_DATA_DIR}/ (the raw datasets never leave this machine)"
    if relative == GROWTH_CACHE:
        return f"it is the {GROWTH_CACHE.as_posix()} growth cache"
    return None


def ensure_publishable(path: Path, *, root: Path = REPO_ROOT) -> None:
    """Fail closed when a path must not be uploaded, before any network call."""
    reason = _refusal_reason(path, root)
    if reason is not None:
        raise ValueError(f"refusing to publish {Path(path)!s}: {reason}")


def resolve_namespace(explicit: str | None = None) -> str:
    """Return the Hub namespace that owns the repositories."""
    namespace = (explicit or os.environ.get(NAMESPACE_ENV_VAR, "")).strip()
    return namespace or DEFAULT_NAMESPACE


def resolve_token(explicit: str | None = None) -> str:
    """Return the Hub token from the argument or ``HF_TOKEN``; never echo it."""
    token = (explicit or os.environ.get(TOKEN_ENV_VAR, "")).strip()
    if not token:
        raise ValueError(
            f"no Hugging Face token: set {TOKEN_ENV_VAR} in the environment "
            "(a token is never read from the repository)"
        )
    return token


def default_api(token: str) -> Any:
    """Build the real ``HfApi`` lazily so a dry run imports and needs nothing."""
    from huggingface_hub import HfApi

    return HfApi(token=token)


def build_plan(
    target: str, *, root: Path | None = None, namespace: str | None = None
) -> UploadPlan:
    """Return the upload plan for ``target``, refusing missing or forbidden files."""
    spec = TARGETS.get(target)
    if spec is None:
        raise ValueError(f"unknown target {target!r}; choose one of {', '.join(TARGETS)}")
    base = Path(root) if root is not None else REPO_ROOT
    uploads: list[Upload] = []
    missing: list[str] = []
    for local_relative, repo_path in spec.files:
        local_path = base / local_relative
        ensure_publishable(local_path, root=base)
        if not local_path.is_file():
            missing.append(local_relative)
            continue
        uploads.append(Upload(local_path=local_path, repo_path=repo_path))
    if missing:
        raise ValueError(
            f"refusing to publish {target!r}: missing required file(s): {', '.join(missing)}"
        )
    return UploadPlan(
        target=target,
        repo_id=f"{resolve_namespace(namespace)}/{spec.repo_name}",
        repo_type=spec.repo_type,
        uploads=tuple(uploads),
        private=spec.private,
        root=base,
    )


def _json_object(data: bytes | None) -> dict[str, Any] | None:
    """Parse a top-level JSON object, returning ``None`` when it is unreadable."""
    if data is None:
        return None
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _manifest_file_entry(upload: Upload) -> dict[str, Any]:
    """Describe one local JSON file for the publish manifest."""
    try:
        data: bytes | None = upload.local_path.read_bytes()
    except OSError:
        data = None
    if data is None:
        entry: dict[str, Any] = {"size_bytes": None, "sha256": None}
    else:
        entry = {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    payload = _json_object(data)
    generated_at = payload.get("generated_at") if payload is not None else None
    entry["generated_at"] = generated_at if isinstance(generated_at, str) else None
    if payload is not None:
        gates_recomputed_at = payload.get("gates_recomputed_at")
        if isinstance(gates_recomputed_at, str):
            entry["gates_recomputed_at"] = gates_recomputed_at
    entry["pipeline_module"] = METRICS_PIPELINE_MODULES.get(upload.repo_path)
    return entry


def _data_git_commit() -> str | None:
    """Return this checkout's HEAD sha, or ``None`` when git cannot answer."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    commit = completed.stdout.strip()
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        return None
    return commit


def build_manifest(
    plan: UploadPlan,
    *,
    hf_revision_sha: str | None,
    data_git_commit: str | None,
    published_at: str | None = None,
) -> dict[str, Any]:
    """Build the publish manifest record from the local files of a metrics plan."""
    timestamp = published_at if published_at is not None else datetime.now(UTC).isoformat()
    return {
        "schema_version": 1,
        "artifact": MANIFEST_ARTIFACT,
        "hf_repo": plan.repo_id,
        "hf_revision_sha": hf_revision_sha,
        "data_git_commit": data_git_commit,
        "published_at": timestamp,
        "files": {upload.repo_path: _manifest_file_entry(upload) for upload in plan.uploads},
    }


def write_manifest(root: Path, manifest: dict[str, Any]) -> Path:
    """Write the manifest as UTF-8 with LF newlines under ``root``."""
    manifest_path = Path(root) / MANIFEST_RELATIVE_PATH
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest_path


def _published_revision_sha(client: Any, plan: UploadPlan) -> str | None:
    """Read the Hub revision sha after the metrics uploads; ``None`` when absent."""
    try:
        info = client.repo_info(repo_id=plan.repo_id, repo_type=plan.repo_type)
    except Exception:
        return None
    sha = getattr(info, "sha", None)
    return sha if isinstance(sha, str) else None


def push_plan(
    plan: UploadPlan, *, token: str | None = None, api: Any = None
) -> list[tuple[str, int]]:
    """Upload every planned file after creating the repository; return ``(path, bytes)``.

    A provider failure stops the push and raises ``PushFailed`` carrying every file
    already uploaded, in plan order, so the caller can state the Hub's state; a
    repository that cannot be created fails the same way with nothing uploaded.
    """
    resolved = resolve_token(token)
    client = api if api is not None else default_api(resolved)
    create_kwargs: dict[str, Any] = {
        "repo_id": plan.repo_id,
        "repo_type": plan.repo_type,
        "exist_ok": True,
    }
    if plan.private:
        # Only a repository that does not exist yet is created from this call, and it
        # must be born private: the metrics target holds internal gate figures.
        create_kwargs["private"] = True
    try:
        client.create_repo(**create_kwargs)
    except Exception as error:
        raise PushFailed([], plan.repo_id, action="creating repository") from error
    uploaded: list[tuple[str, int]] = []
    for upload in plan.uploads:
        try:
            size = upload.local_path.stat().st_size
        except OSError as error:
            # The file vanished after planning, so it never reached the Hub; the
            # accounting still names it instead of surfacing a raw traceback.
            raise PushFailed(uploaded, upload.repo_path) from error
        try:
            client.upload_file(
                path_or_fileobj=str(upload.local_path),
                path_in_repo=upload.repo_path,
                repo_id=plan.repo_id,
                repo_type=plan.repo_type,
            )
        except Exception as error:
            raise PushFailed(uploaded, upload.repo_path) from error
        uploaded.append((upload.repo_path, size))
    if plan.target == "metrics":
        manifest = build_manifest(
            plan,
            hf_revision_sha=_published_revision_sha(client, plan),
            data_git_commit=_data_git_commit(),
        )
        root = plan.root if plan.root is not None else REPO_ROOT
        manifest_path = write_manifest(root, manifest)
        manifest_size = manifest_path.stat().st_size
        try:
            client.upload_file(
                path_or_fileobj=str(manifest_path),
                path_in_repo=MANIFEST_REPO_PATH,
                repo_id=plan.repo_id,
                repo_type=plan.repo_type,
            )
        except Exception as error:
            raise PushFailed(uploaded, MANIFEST_REPO_PATH) from error
        uploaded.append((MANIFEST_REPO_PATH, manifest_size))
    return uploaded


def run_publish(
    target: str,
    *,
    push: bool = False,
    token: str | None = None,
    api: Any = None,
    root: Path | None = None,
    namespace: str | None = None,
) -> dict[str, Any]:
    """Plan one target and, only when asked, push it."""
    plan = build_plan(target, root=root, namespace=namespace)
    if not push:
        return {"dry_run": True, "plan": plan, "uploaded": []}
    return {"dry_run": False, "plan": plan, "uploaded": push_plan(plan, token=token, api=api)}


def render_plan(plan: UploadPlan, *, dry_run: bool = True) -> str:
    """Render the plan and its mode; the text never contains a token."""
    mode = (
        "dry run (nothing is uploaded, no token is needed)"
        if dry_run
        else "push (every file below is uploaded)"
    )
    lines = [
        "Hugging Face publish",
        f"  target:      {plan.target}",
        f"  repository:  {plan.repo_id} ({plan.repo_type})",
        f"  mode:        {mode}",
        "  plan:",
    ]
    lines.extend(
        f"    {upload.local_path.as_posix()} -> {upload.repo_path}" for upload in plan.uploads
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None, *, api: Any = None, root: Path | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Publish the exported artifacts to the Hugging Face Hub (dry run by default)"
    )
    parser.add_argument("target", choices=list(TARGETS), help="What to publish")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the upload plan and upload nothing (default)",
    )
    mode.add_argument(
        "--push",
        action="store_true",
        help=f"Upload every planned file; requires ${TOKEN_ENV_VAR}",
    )
    parser.add_argument(
        "--namespace",
        default=None,
        help=f"Hub namespace (default: ${NAMESPACE_ENV_VAR} or {DEFAULT_NAMESPACE})",
    )
    args = parser.parse_args(argv)

    try:
        result = run_publish(
            args.target, push=args.push, api=api, root=root, namespace=args.namespace
        )
    except PushFailed as failure:
        # A human has to know the Hub state without re-querying it, and an operator
        # capturing stderr alone must see it too, so the accounting is one error line
        # there; the message holds no local path and no token.
        print(f"error: {failure}", file=sys.stderr)
        raise SystemExit(1) from None
    except SystemExit:
        raise
    except Exception as exc:  # CLI boundary: one clean line, never a traceback
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(render_plan(result["plan"], dry_run=result["dry_run"]))
    if not result["dry_run"]:
        print("Uploaded:")
        for repo_path, size in result["uploaded"]:
            print(f"  {result['plan'].repo_id}/{repo_path} ({size} bytes)")


if __name__ == "__main__":
    main()
