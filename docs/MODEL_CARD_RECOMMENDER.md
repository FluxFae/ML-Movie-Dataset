# Model Card — MovieLens Recommender (PureSVD Collaborative Filtering → Neon-ready exports)

Item-to-item movie recommendation for the portfolio web app: a temporal per-user holdout, a
popularity baseline that must be beaten, and PureSVD latent item vectors exported for a
0-user serving path. Quality gates are ISTQB CT-AI v2 leakage and baseline checks, not just
ranking numbers.

- **Model artifacts**: `artifacts/recommender/movie_latent_vectors.parquet` and `artifacts/recommender/movie_item_recommendations.parquet` (not tracked in git; rebuilt by the pipeline)
- **Pipeline**: `src/ml_movie_data/recommender/train_recommender.py`
- **Neon schema**: `src/ml_movie_data/recommender/neon_schema.sql` (DDL only, no loader in this repository)
- **Metrics source**: `artifacts/recommender/recommender_metrics.json` (regenerated per run)
- **Provenance**: every number in this card comes from that JSON or from the T4 run log (`L7`) of `odd/tasks/ml-movie-data-platform.md`. Nothing is estimated. Where the two sources differ in scope or framing, the JSON governs and the difference is stated where it matters.

## Model details

| Field | Value |
| --- | --- |
| Algorithm | PureSVD collaborative filtering — truncated SVD over the implicit positive-interaction matrix |
| Latent factors | 64 |
| Similarity | Cosine between L2-normalised item factors, surfaced as `Collaborative Latent Vector` similarity |
| Relevance definition | Rating `>= 4.0` is a positive interaction; its matrix weight grows with the distance above that threshold |
| Item eligibility | At least 50 positive training interactions (`--min-item-interactions 50`) |
| User eligibility | At least 10 ratings to enter the split, at least 5 positive training interactions, at least one positive holdout item |
| Split | Temporal per-user holdout, most recent 20% of each user's ratings (`test_ratio = 0.2`) |
| Training matrix | 251,232 users × 8,971 items, 13,282,638 positive interactions |
| Linked ratings | 33,789,460 `ml-latest` ratings joined to a catalog `tmdb_id` |
| Evaluation population | 10,000 users sampled without replacement from 242,727 holdout-eligible users |
| Random seed | `random_state = 42` (SVD and evaluation-user sampling) |
| Run timestamp | `2026-12-04T11:07:01Z` (`generated_at`) |

`min-item-interactions 50` is a deliberate head-only cut: 8,971 items survive it, and every
metric below is measured on those items only.

## Training data

- **Source**: MovieLens `ml-latest` ratings (GroupLens Research), left-joined to the Master
  Catalog (`master_catalog_enriched.parquet`) so each `movielens_id` maps to a canonical
  `tmdb_id`. Ratings without a catalog link are dropped before anything else; 33,789,460
  linked ratings remain.
- **Licence**: MovieLens is distributed by GroupLens Research for non-commercial research and
  education use under the MovieLens usage licence. This repository does not redistribute the
  ratings, and the derived artifacts contain no user identifier — `userId` exists only inside
  the training process. See `docs/DATASET_CARD.md` for the catalog layer and its CC-BY-SA
  plot licences.
- **TMDB boundary**: TMDB contributes only the `tmdb_id` join key (Spec `S1`). No TMDB text,
  imagery, or metadata is used as a feature, and no TMDB call happens anywhere in this pipeline.

### Why a temporal per-user split

Each user's ratings are sorted by `timestamp` and the most recent 20% (rounded, at least one
rating, never the whole history) is held out. The reason is leakage: a random split lets the
model learn from interactions that happen *after* the ones it is scored on, which inflates
offline quality and never reproduces in production, where the only available signal is the
past. The recommender is asked "what should this user watch next", so it must be scored on the
future of a user it was trained on the past of.

The split stage keeps 279,577 users with at least 10 ratings, giving 26,847,741 train and
6,707,887 test ratings. The positive-only and minimum-interaction filters are then applied to
`train` only, and the holdout is filtered against the same item set, which leaves the 251,232 ×
8,971 matrix above.

## Features

- **Input features**: the only signal is implicit positive feedback — which user rated which
  item `>= 4.0`, and how high above the threshold. There are no content features: genres,
  release year, title, plot summaries, and TMDB metadata are all unused. The model cannot
  explain a recommendation in terms of a genre or a plot similarity; its only explanation is
  "users who liked this also liked that".
- **Learned features**: 64 latent factors per user (scaled by singular values) and 64 per item
  (L2-normalised). Item vectors are the exported artifact; user vectors exist only during
  training and evaluation and are never written out.
- **Join keys carried alongside the vectors**: `tmdb_id`, `movielens_id`, and
  `train_positive_count` (how many positive training interactions the item has).

## Evaluation — 10,000 sampled users, temporal holdout

Both models are scored on the identical holdout sets, so their `TP + FN` totals are the same at
every K. `Precision@K` and `Recall@K` are per-user means (macro); `TP/FP/FN` are aggregate counts
over the 10,000 evaluated users. `Precision@K` equals the micro precision by construction
(fixed K per user); recall is reported both ways, because the macro figure and the micro figure
answer different questions. Catalog coverage is the JSON field `catalog_coverage`, quoted as the
raw fraction with its percentage in parentheses.

### PureSVD collaborative filtering (the model)

| K | Precision@K | Recall@K (macro) | Micro recall | NDCG@K | TP | FP | FN | Catalog coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 0.1202 | 0.043362 | 0.028602 | 0.128063 | 3,606 | 26,394 | 122,470 | 0.062423 (6.24%) |
| 5 | 0.10862 | 0.064189 | 0.043077 | 0.124901 | 5,431 | 44,569 | 120,645 | 0.073793 (7.38%) |
| 10 | 0.09195 | 0.103885 | 0.072932 | 0.127254 | 9,195 | 90,805 | 116,881 | 0.092074 (9.21%) |
| 20 | 0.07564 | 0.166091 | 0.119991 | 0.140908 | 15,128 | 184,872 | 110,948 | 0.121168 (12.12%) |

### Popularity baseline (items with the most positive training interactions first, train-seen items masked)

| K | Precision@K | Recall@K (macro) | Micro recall | NDCG@K | TP | FP | FN | Catalog coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 0.0641 | 0.021521 | 0.015253 | 0.068078 | 1,923 | 28,077 | 124,153 | 0.00836 (0.84%) |
| 5 | 0.05928 | 0.033234 | 0.02351 | 0.067329 | 2,964 | 47,036 | 123,112 | 0.011593 (1.16%) |
| 10 | 0.05113 | 0.056318 | 0.040555 | 0.069434 | 5,113 | 94,887 | 120,963 | 0.016498 (1.65%) |
| 20 | 0.043645 | 0.091867 | 0.069236 | 0.077639 | 8,729 | 191,271 | 117,347 | 0.023743 (2.37%) |

Catalog coverage is the share of the 8,971 evaluated items that appear in any user's Top-K, so
the PureSVD model reaches `0.092074` of the catalogue at K=10 against `0.016498` for popularity:
it is not merely re-ranking the same head.

### Relative lift of PureSVD over popularity

| K | Precision | Recall | NDCG |
| --- | --- | --- | --- |
| 3 | +87.52% | +101.49% | +88.11% |
| 5 | +83.23% | +93.14% | +85.51% |
| 10 | +79.84% | +84.46% | +83.27% |
| 20 | +73.31% | +80.8% | +81.49% |

## Export artifacts and the serving path

| Artifact | Rows | Columns |
| --- | --- | --- |
| `movie_latent_vectors.parquet` | 8,971 | `tmdb_id`, `movielens_id`, `train_positive_count`, `latent_vector` (64 floats) |
| `movie_item_recommendations.parquet` | 179,420 | `source_tmdb_id`, `recommended_tmdb_id`, `rank`, `similarity_score` |

179,420 rows over 8,971 source items is 20 item-to-item neighbours per item, written by the
pipeline's `--top-k-export 20` default. Similarity is cosine between L2-normalised vectors in
the 64-dimensional latent space, so the score is bounded and comparable across source items.

The Neon side is defined by `src/ml_movie_data/recommender/neon_schema.sql`:

| Table | Purpose | Columns |
| --- | --- | --- |
| `movie_latent_vectors` | pgvector store, HNSW cosine index | `tmdb_id` (PK), `movielens_id` (unique), `train_positive_count`, `embedding VECTOR(64)`, `updated_at` |
| `movie_item_recommendations` | Precomputed 0-user item pages | `source_tmdb_id`, `recommended_tmdb_id`, `rank`, `similarity_score`, `model_version`, PK `(source_tmdb_id, rank)` |
| `recommender_metrics_snapshots` | One row per gated run | `run_id` (PK), `model_name`, `dataset_name`, `metrics_json` (JSONB), `gates_passed`, `created_at` |

**What is implemented, precisely.** The shipped model is a **0-user item-to-item** recommender.
Given a movie the visitor is already looking at, it returns that movie's 20 nearest latent
neighbours from `movie_item_recommendations` (or the same search through the HNSW index on
`movie_latent_vectors`). No user vector, session, or login is needed, which is what makes it work
for an anonymous visitor on a TMDB-backed page.

**What is planned, not implemented.** Real-time **user fold-in** is the documented cold-start
path: take the items a user has rated, sum their normalised item factors, and score the
catalogue against that pseudo-user vector. The export is shaped for it (normalised item factors
plus `train_positive_count`) and `neon_schema.sql` names it in its header comment, but no
fold-in function, endpoint, or online scoring code exists in this repository yet. The card does
not claim per-user personalisation today.

**What is not shipped.** There is no loader for these three tables. Unlike the RAG pipeline,
which has `load_rag_index.py` with alias promotion and a live gate, the recommender schema is
DDL only, and the two Parquet exports are the only populated form of the model. Note also that
`movie_item_recommendations.model_version` is not produced by the trainer export, so any future
loader must supply it.

## CT-AI v2 quality gates

Both gates are computed inside the pipeline and persisted in `recommender_metrics.json` under
`ct_ai_gates`. Both passed on this run. There is no `--gates-only` mode for this pipeline: the
gates are re-derived by re-running the pipeline.

### 1. Temporal leakage gate — zero tolerance

Fails unless all three hold: every user's latest training timestamp is `<=` that user's earliest
test timestamp, no `(user, item)` pair appears in both train and test, and no recommendation
made to an evaluated user is an item that user already interacted with in training (which is
also why the seen items are masked to `-inf` before ranking).

| Check | Field | Observed | Verdict |
| --- | --- | --- | --- |
| Chronology honoured per user | `per_user_max_train_le_min_test` | `true` | PASS |
| Train/test `(user, item)` overlap | `user_item_overlap_count` | 0 | PASS |
| Recommended-but-already-seen leakage | `seen_item_leakage_count` | 0 | PASS |
| Users entering the split | `eligible_users` | 279,577 | — |
| Train / test ratings after the split | `train_ratings` / `test_ratings` | 26,847,741 / 6,707,887 | — |

### 2. Baseline beat gate — the model must actually beat popularity

Fails unless PureSVD is strictly better than the popularity baseline on NDCG, precision, and
recall at the reference K=10. Ties do not pass: a model that only matches "show the most-rated
thing" has learned nothing worth serving.

| Metric at K=10 | Popularity | PureSVD | Verdict |
| --- | --- | --- | --- |
| NDCG@10 | 0.069434 | **0.127254** (+83.27%) | PASS |
| Precision@10 | 0.05113 | **0.09195** (+79.84%) | PASS |
| Recall@10 | 0.056318 | **0.103885** (+84.46%) | PASS |
| TP@10 | 5,113 | **9,195** | — |
| Catalog coverage@10 | 0.016498 | **0.092074** | — |

The gate's pass criterion is evaluated at K=10 only. The per-K lift table above shows the model
ahead at K=3, 5, and 20 as well, but that is reported evidence, not a gated assertion.

## Known limitations

- **No per-user personalisation in the shipped path.** The export is item-to-item; two visitors
  looking at the same movie get the same recommendations. Personalisation depends on the
  fold-in path, which is planned and not implemented.
- **Head-only catalogue.** Items with fewer than 50 positive training interactions are dropped,
  so 8,971 items are served and the long tail is unrepresentable; a new or niche film has no
  vector and no item page. Even inside that head, coverage is `0.092074` at K=10 and `0.121168`
  at K=20, so most of the catalogue is still never recommended to anyone.
- **The evaluation population is narrow.** A user must have at least 10 ratings, at least 5
  positive training interactions, and at least one positive holdout item to be scored. 242,727
  users qualified and 10,000 were sampled without replacement, so every metric carries sampling
  error and no confidence interval was computed. Casual users — the majority of a public movie
  site — are not represented at all.
- **Offline metrics are not online outcomes.** No A/B test, click-through, or watch-through
  measurement exists. NDCG over a temporal holdout says the model ranks held-out likes higher
  than popularity does; it does not say users will click.
- **`>= 4.0` collapses the star rating into binary relevance**, and PureSVD is trained on
  positives only. Explicit dislike is never modelled; dislikes only affect a user through the
  seen-item mask. A low-star rating counts as "has seen it", nothing more.
- **Recall is macro-averaged** (per-user mean), which is the flattering view: the micro recall at
  K=10 is 0.072932 against the macro 0.103885, because users with many holdout positives
  contribute proportionally more to the aggregate. Both are shown so the claim stays honest.
- **One hyperparameter point, no sweep.** 64 factors is a fixed choice and no factor-count or
  weighting ablation is recorded; the numbers above do not establish that 64 is optimal.
- **Snapshot staleness.** The model is trained on one `ml-latest` snapshot and this card describes
  the run at `2026-12-04T11:07:01Z`. There is no incremental update and no drift monitoring in
  the pipeline.
- **The DDL and the export disagree on one column.** `movie_item_recommendations.model_version`
  is required by the schema and absent from the Parquet export, so a load step must invent or
  inherit it. This is a real gap, recorded rather than papered over.
- **The run log and the JSON agree on every measured figure; their framing differs in one place.**
  `L7` states that the baseline gate passed "across K=3,5,10,20", while the gate as implemented
  asserts only at the reference K=10. The JSON confirms positive lift at all four K
  (`relative_lift_pct_by_k`), so the run-log sentence is not wrong about the evidence, but this
  card states the gate as it is coded: a strict K=10 comparison, with the per-K table as
  reported (ungated) evidence.

## Intended use

- Item-to-item "more like this" recommendations on TMDB-backed movie pages, driven by latent
  similarity learned from MovieLens behaviour.
- Demonstrating a reproducible recommender loop with a temporal holdout, a real baseline, and
  CT-AI gates that can fail.

## Out of scope

- Personalised ranking of a logged-in user's home feed. The fold-in path that would enable it is
  not implemented.
- Any decision about a person: hiring, credit, moderation, or content takedowns.
- Predicting a rating value for one user and one movie. The model produces rankings from binary
  positives, not calibrated scores.
- Serving brand-new items or a newly released film: no interaction data means no vector.

## Ethical considerations and attribution

- **Training data**: MovieLens `ml-latest`, GroupLens Research, non-commercial research and
  education use. Review the MovieLens usage licence before any commercial deployment; this
  repository redistributes no ratings.
- **No user identifiers leave the pipeline.** The exports contain `tmdb_id`, `movielens_id`,
  interaction counts, latent numbers, and similarity scores — no `userId`, no timestamp, no
  rating row. `recommender_metrics_snapshots` stores aggregate metrics only.
- **Popularity feedback loops.** MovieLens ratings come from a self-selected population, and any
  collaborative model amplifies what that population already watched. The baseline beat gate and
  the coverage column exist partly to keep that magnification visible: at K=10 the model covers
  `0.092074` of the 8,971 served items against `0.016498` for popularity — better than raw
  popularity, and still narrow.
- **No TMDB content is used for training.** Only the `tmdb_id` foreign key crosses the boundary,
  so no TMDB licence term is implicated by the model, and the presentation layer stays
  replaceable.
- **Latent factors are not human-interpretable.** They can leak aggregate demographic preference
  patterns even without user identifiers. Do not publish per-item factor values as if they were
  neutral genre tags.

## Reproduction

```bash
# Prerequisite: the Master Catalog, built as documented in docs/DATASET_CARD.md
# (artifacts/catalog/master_catalog_enriched.parquet)

# Full pipeline: temporal split, PureSVD + popularity baseline, both CT-AI gates, exports
uv sync --extra dev --extra recommender
uv run python -m ml_movie_data.recommender.train_recommender \
  --catalog artifacts/catalog/master_catalog_enriched.parquet \
  --ratings data/ml-latest/ratings.csv \
  --out-dir artifacts/recommender \
  --n-factors 64 \
  --min-item-interactions 50 \
  --max-eval-users 10000 \
  --top-k-export 20

# Tests (split exactness, leakage, ranking-metric arithmetic, baseline gate, CLI artifacts)
uv run pytest tests/test_recommender.py -q
```

Sync **every** extra you use: `uv sync` prunes extras it was not asked for. The run prints the
full metrics JSON and writes the two Parquet exports next to it.
