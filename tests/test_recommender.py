"""Offline tests and ISTQB CT-AI v2 gates for the MovieLens Recommender pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_movie_data.recommender.train_recommender import (
    compute_ranking_metrics,
    main,
    run_recommender_pipeline,
    temporal_per_user_split,
)


def test_temporal_per_user_split_prevents_leakage() -> None:
    rows = []
    # User 1: 10 ratings in chronological order (with a tie at index 7-8)
    for idx in range(10):
        ts = 1000 + (70 if idx in {7, 8} else idx * 10)
        rows.append(
            {
                "userId": 1,
                "movielens_id": 100 + idx,
                "tmdb_id": 1000 + idx,
                "rating": 4.5,
                "timestamp": ts,
            }
        )
    # User 2: only 4 ratings -> below min_user_ratings=10, excluded
    for idx in range(4):
        rows.append(
            {
                "userId": 2,
                "movielens_id": 200 + idx,
                "tmdb_id": 2000 + idx,
                "rating": 5.0,
                "timestamp": 2000 + idx,
            }
        )

    df = pd.DataFrame(rows)
    train_df, test_df, report = temporal_per_user_split(df, test_ratio=0.2, min_user_ratings=10)

    assert report["eligible_users"] == 1
    assert report["train_ratings"] == 8
    assert report["test_ratings"] == 2
    assert report["per_user_max_train_le_min_test"] is True
    assert report["user_item_overlap_count"] == 0
    assert set(train_df["userId"]) == {1}
    assert set(test_df["userId"]) == {1}
    assert train_df["timestamp"].max() <= test_df["timestamp"].min()


def test_ranking_metrics_mathematical_exactness() -> None:
    # User 0: predicts [10, 20, 30], ground truth {20, 40} -> hit at rank 2
    # P@3 = 1/3, R@3 = 1/2, DCG = 1/log2(3), IDCG = 1/log2(2) + 1/log2(3)
    preds = {0: [10, 20, 30], 1: [5, 6, 7]}
    truth = {0: {20, 40}, 1: {99}}

    metrics = compute_ranking_metrics(preds, truth, ks=(3,), total_items=10)
    k3 = metrics["by_k"]["3"]

    expected_dcg_u0 = 1.0 / math.log2(3)
    expected_idcg_u0 = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    expected_ndcg = ((expected_dcg_u0 / expected_idcg_u0) + 0.0) / 2.0

    assert metrics["evaluated_users"] == 2
    assert k3["precision_at_k"] == pytest.approx((1 / 3 + 0.0) / 2, abs=1e-6)
    assert k3["recall_at_k"] == pytest.approx((1 / 2 + 0.0) / 2, abs=1e-6)
    assert k3["ndcg_at_k"] == pytest.approx(expected_ndcg, abs=1e-6)
    assert k3["tp"] == 1
    assert k3["fp"] == 5
    assert k3["fn"] == 2
    assert k3["micro_precision"] == pytest.approx(1 / 6, abs=1e-6)
    assert k3["micro_recall"] == pytest.approx(1 / 3, abs=1e-6)
    assert k3["catalog_coverage"] == pytest.approx(6 / 10, abs=1e-6)


def _build_clustered_synthetic_dataset(tmp_path: Path) -> tuple[pd.DataFrame, Path]:
    """Create 3 distinct taste clusters (45 movies, 90 users) where CF beats popularity."""
    n_clusters = 3
    items_per_cluster = 15
    users_per_cluster = 30
    total_items = n_clusters * items_per_cluster

    catalog_df = pd.DataFrame(
        {
            "movielens_id": list(range(1, total_items + 1)),
            "tmdb_id": [10_000 + i for i in range(1, total_items + 1)],
        }
    )

    ratings_rows: list[str] = ["userId,movieId,rating,timestamp"]
    rng = np.random.default_rng(42)

    for cluster_id in range(n_clusters):
        cluster_items = list(
            range(cluster_id * items_per_cluster + 1, (cluster_id + 1) * items_per_cluster + 1)
        )
        # Add mild cross-cluster noise so SVD has realistic structure while preserving clusters
        for u_offset in range(users_per_cluster):
            user_id = cluster_id * users_per_cluster + u_offset + 1
            chosen = rng.permutation(cluster_items).tolist()
            for t_idx, movie_id in enumerate(chosen[:12]):
                rating = 5.0 if t_idx % 2 == 0 else 4.5
                ratings_rows.append(f"{user_id},{movie_id},{rating},{1_700_000_000 + t_idx * 100}")

    ratings_path = tmp_path / "synthetic_ratings.csv"
    ratings_path.write_text("\n".join(ratings_rows), encoding="utf-8")
    return catalog_df, ratings_path


def test_recommender_beats_popularity_baseline_and_passes_ctai_gates(tmp_path: Path) -> None:
    catalog_df, ratings_path = _build_clustered_synthetic_dataset(tmp_path)

    vectors_df, item_recs_df, metrics = run_recommender_pipeline(
        catalog_df,
        ratings_path,
        n_factors=6,
        min_positive_rating=4.0,
        min_user_ratings=10,
        min_item_interactions=5,
        min_train_positives=5,
        test_ratio=0.2,
        max_eval_users=0,
        top_k_export=10,
        random_state=42,
    )

    gates = metrics["ct_ai_gates"]
    assert gates["temporal_leakage_gate"]["passed"] is True
    assert gates["temporal_leakage_gate"]["user_item_overlap_count"] == 0
    assert gates["temporal_leakage_gate"]["seen_item_leakage_count"] == 0
    assert gates["baseline_beat_gate"]["passed"] is True

    # Latent vectors quality checks
    assert len(vectors_df) == 45
    assert vectors_df["tmdb_id"].is_unique
    norms = np.linalg.norm(np.vstack(vectors_df["latent_vector"].to_numpy()), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # Item-to-item export quality checks
    assert not item_recs_df.empty
    assert (item_recs_df["source_tmdb_id"] != item_recs_df["recommended_tmdb_id"]).all()
    assert (
        (item_recs_df["similarity_score"] >= -1.0001) & (item_recs_df["similarity_score"] <= 1.0001)
    ).all()
    for _, group in item_recs_df.groupby("source_tmdb_id"):
        assert list(group["rank"]) == list(range(1, 11))
        scores = group["similarity_score"].to_numpy()
        assert np.all(scores[:-1] >= scores[1:])


def test_cli_writes_neon_artifacts_and_metrics_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog_df, ratings_path = _build_clustered_synthetic_dataset(tmp_path)
    catalog_path = tmp_path / "catalog.parquet"
    out_dir = tmp_path / "out"
    catalog_df.to_parquet(catalog_path, index=False)

    monkeypatch.setattr(
        "sys.argv",
        [
            "train_recommender",
            "--catalog",
            str(catalog_path),
            "--ratings",
            str(ratings_path),
            "--out-dir",
            str(out_dir),
            "--n-factors",
            "6",
            "--min-item-interactions",
            "5",
            "--max-eval-users",
            "0",
            "--top-k-export",
            "5",
        ],
    )
    main()

    vectors_path = out_dir / "movie_latent_vectors.parquet"
    recs_path = out_dir / "movie_item_recommendations.parquet"
    metrics_path = out_dir / "recommender_metrics.json"
    assert vectors_path.exists()
    assert recs_path.exists()
    assert metrics_path.exists()

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert payload["ct_ai_gates"]["temporal_leakage_gate"]["passed"] is True
    assert payload["ct_ai_gates"]["baseline_beat_gate"]["passed"] is True
    assert set(payload["models"]["collaborative_filtering_svd"]["by_k"].keys()) == {
        "3",
        "5",
        "10",
        "20",
    }
