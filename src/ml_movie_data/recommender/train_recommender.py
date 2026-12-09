"""Train and evaluate temporal-split MovieLens Recommender with CT-AI v2 gates."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.utils.extmath import randomized_svd

EVAL_KS: tuple[int, ...] = (3, 5, 10, 20)
DEFAULT_MIN_POSITIVE_RATING = 4.0
DEFAULT_MIN_USER_RATINGS = 10
DEFAULT_MIN_ITEM_INTERACTIONS = 50
DEFAULT_MIN_TRAIN_POSITIVES = 5
DEFAULT_TEST_RATIO = 0.2
DEFAULT_N_FACTORS = 64
DEFAULT_MAX_EVAL_USERS = 10_000
DEFAULT_TOP_K_EXPORT = 20
DEFAULT_RANDOM_STATE = 42


@dataclass(frozen=True)
class PreparedInteractions:
    """Training matrix, index maps, and holdout sets derived strictly from train/test."""

    train_matrix: csr_matrix
    kept_user_ids: np.ndarray
    idx_to_tmdb: np.ndarray
    idx_to_movielens: np.ndarray
    item_train_counts: np.ndarray
    train_seen_by_user: dict[int, set[int]]
    test_pos_by_user: dict[int, set[int]]
    eval_user_indices: list[int]


def load_linked_ratings(ratings_path: Path, catalog_df: pd.DataFrame) -> pd.DataFrame:
    """Load MovieLens ratings mapped to canonical tmdb_id and deduplicated per (user, movie)."""
    ml_to_tmdb = (
        catalog_df[["movielens_id", "tmdb_id"]]
        .drop_duplicates(subset=["movielens_id"])
        .set_index("movielens_id")["tmdb_id"]
    )
    ratings = pd.read_csv(
        ratings_path,
        usecols=["userId", "movieId", "rating", "timestamp"],
        dtype={
            "userId": "int32",
            "movieId": "int32",
            "rating": "float32",
            "timestamp": "int64",
        },
    )
    valid_mask = ratings["movieId"].isin(ml_to_tmdb.index)
    linked = ratings.loc[valid_mask].copy()
    linked = linked.rename(columns={"movieId": "movielens_id"})
    linked["tmdb_id"] = linked["movielens_id"].map(ml_to_tmdb).astype("int64")

    if linked.duplicated(subset=["userId", "tmdb_id"]).any():
        linked = linked.sort_values("timestamp", kind="mergesort").drop_duplicates(
            subset=["userId", "tmdb_id"],
            keep="last",
        )

    return linked.reset_index(drop=True)


def temporal_per_user_split(
    ratings_df: pd.DataFrame,
    *,
    test_ratio: float = DEFAULT_TEST_RATIO,
    min_user_ratings: int = DEFAULT_MIN_USER_RATINGS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split each user's ratings chronologically into past (train) and future (test)."""
    if ratings_df.empty:
        empty = ratings_df.copy()
        return (
            empty,
            empty,
            {
                "eligible_users": 0,
                "train_ratings": 0,
                "test_ratings": 0,
                "per_user_max_train_le_min_test": True,
                "user_item_overlap_count": 0,
            },
        )

    user_counts = ratings_df["userId"].value_counts()
    eligible_users = user_counts[user_counts >= min_user_ratings].index
    filtered = ratings_df[ratings_df["userId"].isin(eligible_users)].copy()

    if filtered.empty:
        empty = filtered.copy()
        return (
            empty,
            empty,
            {
                "eligible_users": 0,
                "train_ratings": 0,
                "test_ratings": 0,
                "per_user_max_train_le_min_test": True,
                "user_item_overlap_count": 0,
            },
        )

    filtered = filtered.sort_values(
        by=["userId", "timestamp", "movielens_id"],
        ascending=[True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    user_ids = filtered["userId"].to_numpy()
    is_new_user = np.empty(len(user_ids), dtype=bool)
    is_new_user[0] = True
    is_new_user[1:] = user_ids[1:] != user_ids[:-1]

    group_starts = np.flatnonzero(is_new_user)
    group_ends = np.append(group_starts[1:], len(user_ids))
    group_sizes = group_ends - group_starts

    test_counts = np.maximum(1, np.rint(group_sizes * test_ratio).astype(np.int64))
    test_counts = np.minimum(test_counts, group_sizes - 1)
    cut_offsets = group_sizes - test_counts

    pos_in_group = np.arange(len(user_ids), dtype=np.int64) - np.repeat(group_starts, group_sizes)
    is_test = pos_in_group >= np.repeat(cut_offsets, group_sizes)

    train_df = filtered.loc[~is_test].reset_index(drop=True)
    test_df = filtered.loc[is_test].reset_index(drop=True)

    max_train_ts = train_df.groupby("userId", sort=False)["timestamp"].max()
    min_test_ts = test_df.groupby("userId", sort=False)["timestamp"].min()
    aligned = max_train_ts.index.equals(min_test_ts.index)
    temporal_ok = bool(aligned and (max_train_ts <= min_test_ts).all())

    train_keys = (train_df["userId"].to_numpy(dtype=np.int64) << 32) | (
        train_df["tmdb_id"].to_numpy(dtype=np.int64) & 0xFFFFFFFF
    )
    test_keys = (test_df["userId"].to_numpy(dtype=np.int64) << 32) | (
        test_df["tmdb_id"].to_numpy(dtype=np.int64) & 0xFFFFFFFF
    )
    overlap_count = int(np.intersect1d(train_keys, test_keys).size)

    leakage_report = {
        "eligible_users": int(len(group_sizes)),
        "train_ratings": int(len(train_df)),
        "test_ratings": int(len(test_df)),
        "per_user_max_train_le_min_test": temporal_ok,
        "user_item_overlap_count": overlap_count,
    }
    return train_df, test_df, leakage_report


def prepare_interaction_matrices(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    *,
    min_positive_rating: float = DEFAULT_MIN_POSITIVE_RATING,
    min_item_interactions: int = DEFAULT_MIN_ITEM_INTERACTIONS,
    min_train_positives: int = DEFAULT_MIN_TRAIN_POSITIVES,
) -> PreparedInteractions:
    """Build sparse positive training matrix and leak-free evaluation sets."""
    train_pos = train_df[train_df["rating"] >= min_positive_rating].copy()

    # Item eligibility is computed strictly on train_pos (never test).
    item_counts = train_pos["tmdb_id"].value_counts()
    kept_tmdb_ids = np.sort(
        item_counts[item_counts >= min_item_interactions].index.to_numpy(dtype=np.int64)
    )
    train_pos = train_pos[train_pos["tmdb_id"].isin(kept_tmdb_ids)]

    user_counts = train_pos["userId"].value_counts()
    kept_user_ids = np.sort(
        user_counts[user_counts >= min_train_positives].index.to_numpy(dtype=np.int64)
    )
    train_pos = train_pos[train_pos["userId"].isin(kept_user_ids)]

    u_idx = np.searchsorted(kept_user_ids, train_pos["userId"].to_numpy(dtype=np.int64))
    i_idx = np.searchsorted(kept_tmdb_ids, train_pos["tmdb_id"].to_numpy(dtype=np.int64))
    weights = (train_pos["rating"].to_numpy(dtype=np.float32) - min_positive_rating) + 1.0

    train_matrix = csr_matrix(
        (weights, (u_idx, i_idx)),
        shape=(len(kept_user_ids), len(kept_tmdb_ids)),
        dtype=np.float32,
    )
    item_train_counts = np.asarray(train_matrix.getnnz(axis=0), dtype=np.int32)

    tmdb_to_ml = (
        catalog_df[["tmdb_id", "movielens_id"]]
        .drop_duplicates(subset=["tmdb_id"])
        .set_index("tmdb_id")["movielens_id"]
    )
    idx_to_movielens = np.array(
        [int(tmdb_to_ml.loc[tid]) for tid in kept_tmdb_ids],
        dtype=np.int64,
    )

    # All train interactions (positive or negative) must be masked from recommendations.
    train_seen_df = train_df[
        train_df["userId"].isin(kept_user_ids) & train_df["tmdb_id"].isin(kept_tmdb_ids)
    ]
    seen_u = np.searchsorted(kept_user_ids, train_seen_df["userId"].to_numpy(dtype=np.int64))
    seen_i = np.searchsorted(kept_tmdb_ids, train_seen_df["tmdb_id"].to_numpy(dtype=np.int64))
    train_seen_by_user: dict[int, set[int]] = {}
    for user_index, item_index in zip(seen_u.tolist(), seen_i.tolist(), strict=True):
        train_seen_by_user.setdefault(user_index, set()).add(item_index)

    test_pos_df = test_df[
        (test_df["rating"] >= min_positive_rating)
        & test_df["userId"].isin(kept_user_ids)
        & test_df["tmdb_id"].isin(kept_tmdb_ids)
    ]
    test_u = np.searchsorted(kept_user_ids, test_pos_df["userId"].to_numpy(dtype=np.int64))
    test_i = np.searchsorted(kept_tmdb_ids, test_pos_df["tmdb_id"].to_numpy(dtype=np.int64))
    test_pos_by_user: dict[int, set[int]] = {}
    for user_index, item_index in zip(test_u.tolist(), test_i.tolist(), strict=True):
        if item_index in train_seen_by_user.get(user_index, ()):
            continue
        test_pos_by_user.setdefault(user_index, set()).add(item_index)

    eval_user_indices = sorted(
        user_index for user_index, items in test_pos_by_user.items() if items
    )

    return PreparedInteractions(
        train_matrix=train_matrix,
        kept_user_ids=kept_user_ids,
        idx_to_tmdb=kept_tmdb_ids,
        idx_to_movielens=idx_to_movielens,
        item_train_counts=item_train_counts,
        train_seen_by_user=train_seen_by_user,
        test_pos_by_user=test_pos_by_user,
        eval_user_indices=eval_user_indices,
    )


def fit_pure_svd(
    train_matrix: csr_matrix,
    *,
    n_factors: int = DEFAULT_N_FACTORS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit PureSVD collaborative filtering model returning user/item latent factors."""
    min_dim = min(train_matrix.shape)
    if min_dim < 2:
        raise ValueError("train_matrix must have at least 2 users and 2 items")
    effective_factors = min(n_factors, min_dim - 1)

    u_mat, s_vec, vt_mat = randomized_svd(
        train_matrix,
        n_components=effective_factors,
        n_iter=7,
        random_state=random_state,
    )
    user_factors_scaled = (u_mat * s_vec).astype(np.float32)
    item_factors = vt_mat.T.astype(np.float32)

    norms = np.linalg.norm(item_factors, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    item_factors_norm = (item_factors / safe_norms).astype(np.float32)
    return user_factors_scaled, item_factors, item_factors_norm


def compute_ranking_metrics(
    predictions_by_user: dict[int, list[int]],
    ground_truth_by_user: dict[int, set[int]],
    *,
    ks: tuple[int, ...] = EVAL_KS,
    total_items: int,
) -> dict[str, Any]:
    """Compute Precision@K, Recall@K, NDCG@K, TP/FP/FN, and catalog coverage."""
    eval_users = sorted(predictions_by_user.keys())
    num_users = len(eval_users)
    if num_users == 0:
        raise ValueError("Cannot compute ranking metrics with 0 evaluation users")

    by_k: dict[str, dict[str, float | int]] = {}
    for k in ks:
        precision_sum = 0.0
        recall_sum = 0.0
        ndcg_sum = 0.0
        tp_total = 0
        fp_total = 0
        fn_total = 0
        recommended_items: set[int] = set()

        for user_idx in eval_users:
            preds = predictions_by_user[user_idx][:k]
            truth = ground_truth_by_user[user_idx]
            recommended_items.update(preds)

            hits = 0
            dcg = 0.0
            for rank_zero_based, item_idx in enumerate(preds):
                if item_idx in truth:
                    hits += 1
                    dcg += 1.0 / math.log2(rank_zero_based + 2)

            ideal_hits = min(k, len(truth))
            idcg = sum(1.0 / math.log2(r + 2) for r in range(ideal_hits))

            precision_sum += hits / k
            recall_sum += hits / len(truth)
            ndcg_sum += (dcg / idcg) if idcg > 0 else 0.0

            tp_total += hits
            fp_total += len(preds) - hits
            fn_total += len(truth) - hits

        denom_prec = tp_total + fp_total
        denom_rec = tp_total + fn_total
        by_k[str(k)] = {
            "precision_at_k": round(precision_sum / num_users, 6),
            "recall_at_k": round(recall_sum / num_users, 6),
            "ndcg_at_k": round(ndcg_sum / num_users, 6),
            "tp": int(tp_total),
            "fp": int(fp_total),
            "fn": int(fn_total),
            "micro_precision": round(tp_total / denom_prec, 6) if denom_prec else 0.0,
            "micro_recall": round(tp_total / denom_rec, 6) if denom_rec else 0.0,
            "catalog_coverage": round(len(recommended_items) / total_items, 6)
            if total_items > 0
            else 0.0,
        }

    return {"evaluated_users": num_users, "by_k": by_k}


def _top_k_from_scores(scores_row: np.ndarray, top_k: int) -> list[int]:
    if top_k >= scores_row.size:
        order = np.argsort(-scores_row)
        return [int(idx) for idx in order if np.isfinite(scores_row[idx])]
    candidate_idx = np.argpartition(scores_row, -top_k)[-top_k:]
    sorted_local = candidate_idx[np.argsort(-scores_row[candidate_idx])]
    return [int(idx) for idx in sorted_local if np.isfinite(scores_row[idx])]


def evaluate_models(
    prepared: PreparedInteractions,
    user_factors_scaled: np.ndarray,
    item_factors: np.ndarray,
    leakage_report: dict[str, Any],
    *,
    ks: tuple[int, ...] = EVAL_KS,
    max_eval_users: int = DEFAULT_MAX_EVAL_USERS,
    random_state: int = DEFAULT_RANDOM_STATE,
    batch_size: int = 500,
) -> dict[str, Any]:
    """Evaluate Popularity Baseline vs PureSVD CF and verify CT-AI quality gates."""
    max_k = max(ks)
    total_items = int(len(prepared.idx_to_tmdb))
    eval_candidates = prepared.eval_user_indices
    if not eval_candidates:
        raise ValueError("No evaluation users with positive holdout items found")

    if max_eval_users > 0 and len(eval_candidates) > max_eval_users:
        rng = np.random.default_rng(random_state)
        chosen = rng.choice(eval_candidates, size=max_eval_users, replace=False)
        eval_users = sorted(int(u) for u in chosen.tolist())
    else:
        eval_users = list(eval_candidates)

    pop_order = np.argsort(-prepared.item_train_counts, kind="mergesort").tolist()
    pop_preds: dict[int, list[int]] = {}
    cf_preds: dict[int, list[int]] = {}
    seen_leakage_count = 0

    for user_idx in eval_users:
        seen = prepared.train_seen_by_user.get(user_idx, set())
        recs: list[int] = []
        for item_idx in pop_order:
            if item_idx not in seen:
                recs.append(int(item_idx))
                if len(recs) == max_k:
                    break
        pop_preds[user_idx] = recs

    item_factors_t = item_factors.T
    for start in range(0, len(eval_users), batch_size):
        batch_users = eval_users[start : start + batch_size]
        scores_batch = user_factors_scaled[batch_users] @ item_factors_t
        for row_idx, user_idx in enumerate(batch_users):
            scores_row = scores_batch[row_idx].copy()
            seen = prepared.train_seen_by_user.get(user_idx, set())
            if seen:
                scores_row[list(seen)] = -np.inf
            recs = _top_k_from_scores(scores_row, max_k)
            if seen.intersection(recs):
                seen_leakage_count += len(seen.intersection(recs))
            cf_preds[user_idx] = recs

    pop_metrics = compute_ranking_metrics(
        pop_preds,
        prepared.test_pos_by_user,
        ks=ks,
        total_items=total_items,
    )
    cf_metrics = compute_ranking_metrics(
        cf_preds,
        prepared.test_pos_by_user,
        ks=ks,
        total_items=total_items,
    )

    lift_by_k: dict[str, dict[str, float]] = {}
    for k in ks:
        k_key = str(k)
        pop_k = pop_metrics["by_k"][k_key]
        cf_k = cf_metrics["by_k"][k_key]
        lift_by_k[k_key] = {
            metric_name: round(
                ((float(cf_k[metric_name]) - float(pop_k[metric_name])) / float(pop_k[metric_name]))
                * 100.0,
                2,
            )
            if float(pop_k[metric_name]) > 0
            else 0.0
            for metric_name in ("precision_at_k", "recall_at_k", "ndcg_at_k")
        }

    temporal_gate_passed = bool(
        leakage_report["per_user_max_train_le_min_test"]
        and leakage_report["user_item_overlap_count"] == 0
        and seen_leakage_count == 0
    )

    cf_10 = cf_metrics["by_k"]["10"]
    pop_10 = pop_metrics["by_k"]["10"]
    baseline_gate_passed = bool(
        cf_10["ndcg_at_k"] > pop_10["ndcg_at_k"]
        and cf_10["precision_at_k"] > pop_10["precision_at_k"]
        and cf_10["recall_at_k"] > pop_10["recall_at_k"]
    )

    return {
        "models": {
            "popularity_baseline": pop_metrics,
            "collaborative_filtering_svd": cf_metrics,
        },
        "relative_lift_pct_by_k": lift_by_k,
        "ct_ai_gates": {
            "temporal_leakage_gate": {
                "passed": temporal_gate_passed,
                **leakage_report,
                "seen_item_leakage_count": seen_leakage_count,
            },
            "baseline_beat_gate": {
                "passed": baseline_gate_passed,
                "reference_k": 10,
                "cf_ndcg_at_10": cf_10["ndcg_at_k"],
                "baseline_ndcg_at_10": pop_10["ndcg_at_k"],
                "cf_precision_at_10": cf_10["precision_at_k"],
                "baseline_precision_at_10": pop_10["precision_at_k"],
                "cf_recall_at_10": cf_10["recall_at_k"],
                "baseline_recall_at_10": pop_10["recall_at_k"],
            },
        },
    }


def export_item_latent_vectors(
    item_factors_norm: np.ndarray,
    idx_to_tmdb: np.ndarray,
    idx_to_movielens: np.ndarray,
    item_train_counts: np.ndarray,
) -> pd.DataFrame:
    """Export normalized item latent vectors for Neon pgvector ingestion and user fold-in."""
    return pd.DataFrame(
        {
            "tmdb_id": idx_to_tmdb.astype("int64"),
            "movielens_id": idx_to_movielens.astype("int64"),
            "train_positive_count": item_train_counts.astype("int32"),
            "latent_vector": [vec.tolist() for vec in item_factors_norm.astype(np.float32)],
        }
    )


def export_item_recommendations(
    item_factors_norm: np.ndarray,
    idx_to_tmdb: np.ndarray,
    *,
    top_k: int = DEFAULT_TOP_K_EXPORT,
    batch_size: int = 1000,
) -> pd.DataFrame:
    """Compute batched cosine Top-K item-to-item recommendations for 0-user serving."""
    n_items = len(idx_to_tmdb)
    effective_k = min(top_k, max(0, n_items - 1))
    if effective_k == 0:
        return pd.DataFrame(
            columns=["source_tmdb_id", "recommended_tmdb_id", "rank", "similarity_score"]
        )

    source_ids: list[int] = []
    rec_ids: list[int] = []
    ranks: list[int] = []
    scores: list[float] = []

    item_factors_t = item_factors_norm.T
    for start in range(0, n_items, batch_size):
        end = min(start + batch_size, n_items)
        sim_block = item_factors_norm[start:end] @ item_factors_t
        for offset in range(end - start):
            row_idx = start + offset
            sim_row = sim_block[offset]
            sim_row[row_idx] = -np.inf
            top_indices = _top_k_from_scores(sim_row, effective_k)
            src_tmdb = int(idx_to_tmdb[row_idx])
            for rank_idx, neighbor_idx in enumerate(top_indices, start=1):
                source_ids.append(src_tmdb)
                rec_ids.append(int(idx_to_tmdb[neighbor_idx]))
                ranks.append(rank_idx)
                scores.append(round(float(sim_row[neighbor_idx]), 6))

    return pd.DataFrame(
        {
            "source_tmdb_id": pd.Series(source_ids, dtype="int64"),
            "recommended_tmdb_id": pd.Series(rec_ids, dtype="int64"),
            "rank": pd.Series(ranks, dtype="int32"),
            "similarity_score": pd.Series(scores, dtype="float32"),
        }
    )


def run_recommender_pipeline(
    catalog_df: pd.DataFrame,
    ratings_path: Path,
    *,
    n_factors: int = DEFAULT_N_FACTORS,
    min_positive_rating: float = DEFAULT_MIN_POSITIVE_RATING,
    min_user_ratings: int = DEFAULT_MIN_USER_RATINGS,
    min_item_interactions: int = DEFAULT_MIN_ITEM_INTERACTIONS,
    min_train_positives: int = DEFAULT_MIN_TRAIN_POSITIVES,
    test_ratio: float = DEFAULT_TEST_RATIO,
    max_eval_users: int = DEFAULT_MAX_EVAL_USERS,
    top_k_export: int = DEFAULT_TOP_K_EXPORT,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run full recommender training, temporal evaluation, CT-AI gating, and exports."""
    linked_df = load_linked_ratings(ratings_path, catalog_df)
    train_df, test_df, leakage_report = temporal_per_user_split(
        linked_df,
        test_ratio=test_ratio,
        min_user_ratings=min_user_ratings,
    )
    prepared = prepare_interaction_matrices(
        train_df,
        test_df,
        catalog_df,
        min_positive_rating=min_positive_rating,
        min_item_interactions=min_item_interactions,
        min_train_positives=min_train_positives,
    )
    user_factors_scaled, item_factors, item_factors_norm = fit_pure_svd(
        prepared.train_matrix,
        n_factors=n_factors,
        random_state=random_state,
    )
    eval_report = evaluate_models(
        prepared,
        user_factors_scaled,
        item_factors,
        leakage_report,
        max_eval_users=max_eval_users,
        random_state=random_state,
    )

    vectors_df = export_item_latent_vectors(
        item_factors_norm,
        prepared.idx_to_tmdb,
        prepared.idx_to_movielens,
        prepared.item_train_counts,
    )
    item_recs_df = export_item_recommendations(
        item_factors_norm,
        prepared.idx_to_tmdb,
        top_k=top_k_export,
    )

    metrics_payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model": {
            "name": "PureSVD",
            "similarity": "Collaborative Latent Vector",
            "n_factors": int(item_factors.shape[1]),
            "random_state": random_state,
        },
        "data_summary": {
            "linked_ratings_total": int(len(linked_df)),
            "train_users": int(prepared.train_matrix.shape[0]),
            "train_items": int(prepared.train_matrix.shape[1]),
            "train_positive_interactions": int(prepared.train_matrix.nnz),
            "eval_eligible_users": int(len(prepared.eval_user_indices)),
            "min_positive_rating": min_positive_rating,
            "min_user_ratings": min_user_ratings,
            "min_item_interactions": min_item_interactions,
            "min_train_positives": min_train_positives,
            "test_ratio": test_ratio,
        },
        **eval_report,
    }
    return vectors_df, item_recs_df, metrics_payload


def main() -> None:
    """CLI entry point for the MovieLens Recommender pipeline."""
    parser = argparse.ArgumentParser(
        description="Train temporal-split MovieLens Recommender and export Neon artifacts."
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("artifacts/catalog/master_catalog_enriched.parquet"),
        help="Path to master catalog parquet",
    )
    parser.add_argument(
        "--ratings",
        type=Path,
        default=Path("data/ml-latest/ratings.csv"),
        help="Path to MovieLens ratings.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/recommender"),
        help="Output directory for latent vectors, item recommendations, and metrics JSON",
    )
    parser.add_argument("--n-factors", type=int, default=DEFAULT_N_FACTORS)
    parser.add_argument("--min-positive-rating", type=float, default=DEFAULT_MIN_POSITIVE_RATING)
    parser.add_argument("--min-user-ratings", type=int, default=DEFAULT_MIN_USER_RATINGS)
    parser.add_argument("--min-item-interactions", type=int, default=DEFAULT_MIN_ITEM_INTERACTIONS)
    parser.add_argument("--min-train-positives", type=int, default=DEFAULT_MIN_TRAIN_POSITIVES)
    parser.add_argument("--test-ratio", type=float, default=DEFAULT_TEST_RATIO)
    parser.add_argument("--max-eval-users", type=int, default=DEFAULT_MAX_EVAL_USERS)
    parser.add_argument("--top-k-export", type=int, default=DEFAULT_TOP_K_EXPORT)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    catalog_df = pd.read_parquet(args.catalog)
    vectors_df, item_recs_df, metrics_payload = run_recommender_pipeline(
        catalog_df,
        args.ratings,
        n_factors=args.n_factors,
        min_positive_rating=args.min_positive_rating,
        min_user_ratings=args.min_user_ratings,
        min_item_interactions=args.min_item_interactions,
        min_train_positives=args.min_train_positives,
        test_ratio=args.test_ratio,
        max_eval_users=args.max_eval_users,
        top_k_export=args.top_k_export,
        random_state=args.random_state,
    )

    vectors_path = args.out_dir / "movie_latent_vectors.parquet"
    recs_path = args.out_dir / "movie_item_recommendations.parquet"
    metrics_path = args.out_dir / "recommender_metrics.json"

    vectors_df.to_parquet(vectors_path, index=False)
    item_recs_df.to_parquet(recs_path, index=False)
    metrics_json = json.dumps(metrics_payload, indent=2, ensure_ascii=False)
    metrics_path.write_text(metrics_json, encoding="utf-8")

    print(metrics_json)
    print(f"Saved latent vectors ({len(vectors_df)} items): {vectors_path}")
    print(f"Saved item recommendations ({len(item_recs_df)} rows): {recs_path}")


if __name__ == "__main__":
    main()
