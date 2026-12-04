"""Build the Plot RAG index: chunk, embed, export artifacts, run CT-AI gates."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_movie_data.rag.chunking import (
    DEFAULT_CHUNK_OVERLAP_CHARS,
    DEFAULT_CHUNK_TARGET_CHARS,
    DEFAULT_TOP_N,
    build_chunks,
    corpus_content_hash,
)
from ml_movie_data.rag.embedder import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MODEL_ID,
    DEFAULT_PRECISION,
    SUPPORTED_PRECISIONS,
    EmbeddingGemmaEncoder,
    TextEncoder,
    build_document_text,
    build_query_text,
    embed_texts,
)
from ml_movie_data.rag.neon_loader import build_generation_record
from ml_movie_data.rag.retrieval_eval import (
    DEFAULT_K_VALUES,
    DEFAULT_MIN_MRR,
    DEFAULT_MIN_RECALL_AT_10,
    RagIndex,
    attach_query_vectors,
    build_self_retrieval_cases,
    check_chunk_transparency_gate,
    check_embedding_stability_gate,
    check_retrieval_quality_gate,
    evaluate_retrieval,
    render_gate_report,
)

DEFAULT_GENERATION = "mmd-v1"
DEFAULT_ALIAS = "mmd-prod"
DEFAULT_EVAL_CASES = 200
DEFAULT_SEED = 20261204
STABILITY_SAMPLE = 8

CHUNKS_FILENAME = "rag_chunks.parquet"
EMBEDDINGS_FILENAME = "rag_embeddings.npy"
CASES_FILENAME = "rag_eval_cases.parquet"
METRICS_FILENAME = "rag_metrics.json"


def _document_texts(chunks_df: pd.DataFrame) -> list[str]:
    return [
        build_document_text(str(row["text"]), row.get("title"))
        for row in chunks_df.to_dict("records")
    ]


def _case_hits(index: RagIndex, cases: list[dict[str, Any]], max_k: int) -> list[dict[str, Any]]:
    return [
        {"query": case["query"], "hits": index.search(np.asarray(case["query_vector"]), k=max_k)}
        for case in cases
    ]


def run_rag_pipeline(
    catalog_df: pd.DataFrame,
    *,
    encoder: TextEncoder,
    top_n: int = DEFAULT_TOP_N,
    target_chars: int = DEFAULT_CHUNK_TARGET_CHARS,
    overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
    eval_cases: int = DEFAULT_EVAL_CASES,
    batch_size: int = DEFAULT_BATCH_SIZE,
    generation: str = DEFAULT_GENERATION,
    alias: str = DEFAULT_ALIAS,
    seed: int = DEFAULT_SEED,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
    min_recall: float = DEFAULT_MIN_RECALL_AT_10,
    min_mrr: float = DEFAULT_MIN_MRR,
    collect_cases: list[dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Chunk the corpus, embed it, and evaluate retrieval with fail-closed gates."""
    chunks = build_chunks(
        catalog_df, top_n=top_n, target_chars=target_chars, overlap_chars=overlap_chars
    )
    embeddings = embed_texts(encoder, _document_texts(chunks), batch_size=batch_size)
    index = RagIndex(chunks_df=chunks, embeddings=embeddings)

    cases = build_self_retrieval_cases(chunks, count=eval_cases, seed=seed)
    cases = attach_query_vectors(cases, encoder, batch_size=batch_size)
    if collect_cases is not None:
        collect_cases.extend(cases)

    report = evaluate_retrieval(index, cases, k_values=k_values)
    max_k = max(k_values)
    transparency = check_chunk_transparency_gate([], _case_hits(index, cases, max_k))
    stability = check_embedding_stability_gate(
        encoder,
        [build_query_text("retrieval stability probe")]
        + _document_texts(chunks)[: max(STABILITY_SAMPLE - 1, 1)],
        batch_size=batch_size,
    )
    quality = check_retrieval_quality_gate(report, min_recall=min_recall, min_mrr=min_mrr)

    gates = {
        "retrieval_quality_gate": quality,
        "chunk_transparency_gate": transparency,
        "embedding_stability_gate": stability,
    }
    gates_passed = all(gate["passed"] for gate in gates.values())
    gates["gates_passed"] = gates_passed

    content_hash = corpus_content_hash(chunks)
    record = build_generation_record(
        chunks,
        generation=generation,
        embedder_name=encoder.name,
        embedder_dim=encoder.dim,
        content_hash=content_hash,
        chunk_target_chars=target_chars,
        chunk_overlap_chars=overlap_chars,
        top_n=top_n,
    )
    chunk_lengths = chunks["text"].str.len()
    metrics: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "index": {
            "generation": generation,
            "alias": alias,
            "embedder_name": encoder.name,
            "embedder_dim": int(encoder.dim),
            "distance_metric": record["distance_metric"],
            "document_count": record["document_count"],
            "chunk_count": record["chunk_count"],
            "content_hash": content_hash,
            "origin_counts": record["origin_counts"],
            "chunk_target_chars": target_chars,
            "chunk_overlap_chars": overlap_chars,
            "top_n": top_n,
        },
        "corpus": {
            "plots_indexed": record["document_count"],
            "chunk_chars": {
                "min": int(chunk_lengths.min()),
                "mean": round(float(chunk_lengths.mean()), 2),
                "max": int(chunk_lengths.max()),
            },
            "chunks_per_plot_mean": round(record["chunk_count"] / record["document_count"], 3),
        },
        "eval": {
            "self_retrieval": report,
            "min_recall": min_recall,
            "min_mrr": min_mrr,
            "seed": seed,
        },
        "ct_ai_gates": gates,
    }
    return chunks, embeddings, metrics


def export_artifacts(
    out_dir: Path,
    chunks: pd.DataFrame,
    embeddings: np.ndarray,
    cases: list[dict[str, Any]],
    metrics: dict[str, Any],
) -> dict[str, Path]:
    """Write chunk, embedding, eval-case, and metrics artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "chunks": out_dir / CHUNKS_FILENAME,
        "embeddings": out_dir / EMBEDDINGS_FILENAME,
        "cases": out_dir / CASES_FILENAME,
        "metrics": out_dir / METRICS_FILENAME,
    }
    chunks.to_parquet(paths["chunks"], index=False)
    np.save(paths["embeddings"], embeddings)
    case_frame = pd.DataFrame(
        [
            {
                "query": case["query"],
                "relevant_tmdb_ids": sorted(case["relevant_tmdb_ids"]),
                "prompted_query": case.get("prompted_query"),
                "query_vector": [float(value) for value in case["query_vector"]],
            }
            for case in cases
        ]
    )
    case_frame.to_parquet(paths["cases"], index=False)
    paths["metrics"].write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return paths


def recompute_gates(
    out_dir: Path,
    *,
    min_recall: float = DEFAULT_MIN_RECALL_AT_10,
    min_mrr: float = DEFAULT_MIN_MRR,
) -> dict[str, Any]:
    """Re-run every gate from exported artifacts, without loading the model."""
    metrics = json.loads((out_dir / METRICS_FILENAME).read_text(encoding="utf-8"))
    chunks = pd.read_parquet(out_dir / CHUNKS_FILENAME)
    embeddings = np.load(out_dir / EMBEDDINGS_FILENAME)
    case_frame = pd.read_parquet(out_dir / CASES_FILENAME)
    cases: list[dict[str, Any]] = [
        {
            "query": row["query"],
            "relevant_tmdb_ids": set(row["relevant_tmdb_ids"]),
            "query_vector": np.asarray(row["query_vector"], dtype=np.float32),
        }
        for row in case_frame.to_dict("records")
    ]
    index = RagIndex(chunks_df=chunks, embeddings=embeddings)
    k_values = tuple(metrics["eval"]["self_retrieval"]["k_values"])
    report = evaluate_retrieval(index, cases, k_values=k_values)
    transparency = check_chunk_transparency_gate([], _case_hits(index, cases, max(k_values)))
    quality = check_retrieval_quality_gate(report, min_recall=min_recall, min_mrr=min_mrr)
    gates = {
        "retrieval_quality_gate": quality,
        "chunk_transparency_gate": transparency,
        "gates_passed": bool(quality["passed"] and transparency["passed"]),
    }
    return {"report": report, "ct_ai_gates": gates}


def main() -> None:
    """CLI entry point for the Plot RAG index."""
    parser = argparse.ArgumentParser(
        description="Build the Plot RAG index, evaluate retrieval, and export Neon artifacts."
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("artifacts/catalog/master_catalog_enriched.parquet"),
        help="Path to the enriched master catalog parquet",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/rag"),
        help="Output directory for chunks, embeddings, eval cases, and metrics JSON",
    )
    parser.add_argument(
        "--top-n", type=int, default=DEFAULT_TOP_N, help="Corpus size by rating count"
    )
    parser.add_argument("--chunk-target-chars", type=int, default=DEFAULT_CHUNK_TARGET_CHARS)
    parser.add_argument("--chunk-overlap-chars", type=int, default=DEFAULT_CHUNK_OVERLAP_CHARS)
    parser.add_argument("--eval-cases", type=int, default=DEFAULT_EVAL_CASES)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--generation", default=DEFAULT_GENERATION)
    parser.add_argument("--alias", default=DEFAULT_ALIAS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--device", default=None, help="torch device, e.g. cuda or cpu")
    parser.add_argument(
        "--precision",
        default=DEFAULT_PRECISION,
        choices=sorted(SUPPORTED_PRECISIONS),
        help="Encoder precision; fp32 keeps vectors independent of batch composition",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=DEFAULT_MIN_RECALL_AT_10,
        help="Minimum recall@10 for the retrieval quality gate",
    )
    parser.add_argument(
        "--min-mrr", type=float, default=DEFAULT_MIN_MRR, help="Minimum MRR for the same gate"
    )
    parser.add_argument(
        "--gates-only",
        action="store_true",
        help="Recompute every gate from exported artifacts without loading the model",
    )
    args = parser.parse_args()

    if args.gates_only:
        recomputed = recompute_gates(args.out_dir, min_recall=args.min_recall, min_mrr=args.min_mrr)
        print(render_gate_report({"gates": recomputed["ct_ai_gates"], **recomputed["report"]}))
        if not recomputed["ct_ai_gates"]["gates_passed"]:
            raise SystemExit("RAG gates failed")
        return

    catalog_df = pd.read_parquet(args.catalog)
    encoder = EmbeddingGemmaEncoder(
        model_id=args.model_id, device=args.device, precision=args.precision
    )
    cases: list[dict[str, Any]] = []
    chunks, embeddings, metrics = run_rag_pipeline(
        catalog_df,
        encoder=encoder,
        top_n=args.top_n,
        target_chars=args.chunk_target_chars,
        overlap_chars=args.chunk_overlap_chars,
        eval_cases=args.eval_cases,
        batch_size=args.batch_size,
        generation=args.generation,
        alias=args.alias,
        seed=args.seed,
        min_recall=args.min_recall,
        min_mrr=args.min_mrr,
        collect_cases=cases,
    )
    paths = export_artifacts(args.out_dir, chunks, embeddings, cases, metrics)
    metrics_json = json.dumps(metrics, indent=2, ensure_ascii=False)
    print(metrics_json)
    print(f"Saved chunks ({len(chunks)}): {paths['chunks']}")
    print(f"Saved embeddings ({embeddings.shape}): {paths['embeddings']}")
    print(f"Saved eval cases ({len(cases)}): {paths['cases']}")
    print(f"Saved metrics: {paths['metrics']}")
    if not metrics["ct_ai_gates"]["gates_passed"]:
        print(render_gate_report(metrics["eval"]["self_retrieval"]))
        raise SystemExit("RAG gates failed")


if __name__ == "__main__":
    main()
