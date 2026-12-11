---
license: cc-by-nc-4.0
pretty_name: MovieLens Recommender — PureSVD Latent Factors and Item Neighbours
tags:
  - recommender-system
  - collaborative-filtering
  - matrix-factorization
  - puresvd
  - implicit-feedback
  - movie-recommendation
  - movielens
  - parquet
configs:
  - config_name: latent_vectors
    data_files:
      - split: train
        path: data/movie_latent_vectors.parquet
  - config_name: item_recommendations
    data_files:
      - split: train
        path: data/movie_item_recommendations.parquet
---

# Dataset Card — MovieLens Recommender (PureSVD latent factors, 64 dimensions)

Two tables exported from a PureSVD collaborative-filtering model trained on MovieLens: the
64-dimensional latent factor of each item, and the 20 nearest neighbours precomputed for every
item. No ratings matrix and no user vector is needed at query time, and the export carries no
user identifiers.

The model behind them was trained with a temporal per-user holdout and scored against a
popularity baseline it had to beat; every figure below is measured on that holdout.

- **Configs**: `latent_vectors` (8,971 items × 64 latent factors) and `item_recommendations`
  (179,420 precomputed neighbours)
- **Licence**: CC-BY-NC-4.0 — see [Provenance, licensing and attribution](#provenance-licensing-and-attribution)
- **Pipeline**: `src/ml_movie_data/recommender/train_recommender.py`
- **Every figure below** comes from that pipeline's metrics output
  (`recommender_metrics.json`, inside the source repository). Nothing is estimated.

## Loading

```python
from datasets import load_dataset

vectors = load_dataset("FluxFae/ml-movie-recommender-2026", "latent_vectors", split="train")
neighbours = load_dataset(
    "FluxFae/ml-movie-recommender-2026", "item_recommendations", split="train"
)

vectors[0]["latent_vector"][:5]  # 64 floats, L2-normalised
```

Both files are plain Parquet, so `pyarrow` or `pandas` read them directly with no other
dependency and no build step.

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
  the training process. The catalog layer these exports join to is published separately as
  `FluxFae/ml-movie-catalog-2026` (CC-BY-SA-4.0).
- **TMDB boundary**: TMDB contributes only the `tmdb_id` join key, which comes from the
  MovieLens `links` file. No TMDB text, imagery, or metadata is used as a feature, and no TMDB
  call happens anywhere in this pipeline.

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

## Artifacts and reference schema

| Artifact | Rows | Columns |
| --- | --- | --- |
| `data/movie_latent_vectors.parquet` | 8,971 | `tmdb_id`, `movielens_id`, `train_positive_count`, `latent_vector` (64 floats) |
| `data/movie_item_recommendations.parquet` | 179,420 | `source_tmdb_id`, `recommended_tmdb_id`, `rank`, `similarity_score` |

179,420 rows over 8,971 source items is 20 item-to-item neighbours per item, written by the
pipeline's `--top-k-export 20` default. Similarity is cosine between L2-normalised vectors in
the 64-dimensional latent space, so the score is bounded and comparable across source items.

Two serving paths are equivalent, and the export supports both:

1. **Direct lookup.** `movie_item_recommendations` answers "the 20 nearest neighbours of this
   item" with one indexed `SELECT`. No vector extension required.
2. **Vector search.** Load `movie_latent_vectors` into PostgreSQL with `pgvector` and query it
   with cosine distance. This is also the path that accepts a composed query vector later.

A reference `pgvector` schema for the second option:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE movie_latent_vectors (
    tmdb_id              INTEGER PRIMARY KEY,
    movielens_id         INTEGER UNIQUE NOT NULL,
    train_positive_count INTEGER NOT NULL,
    embedding            VECTOR(64) NOT NULL,
    updated_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX ON movie_latent_vectors USING hnsw (embedding vector_cosine_ops);

CREATE TABLE movie_item_recommendations (
    source_tmdb_id      INTEGER NOT NULL,
    recommended_tmdb_id INTEGER NOT NULL,
    rank                INTEGER NOT NULL,
    similarity_score    DOUBLE PRECISION NOT NULL,
    model_version       TEXT NOT NULL,
    PRIMARY KEY (source_tmdb_id, rank)
);
```

**What this artifact is.** A **0-user item-to-item** recommender. Given an item, it returns that
item's 20 nearest latent neighbours — no user vector, session, or login involved, which is what
makes it usable for an anonymous visitor.

**What is planned, not implemented.** **User fold-in** is the natural extension: sum the
normalised item factors of the items a user interacted with, and score the catalogue against
that pseudo-user vector. The export is shaped for it (L2-normalised item factors plus
`train_positive_count`), but no fold-in function, endpoint, or online scoring code ships with
this artifact. Nothing here claims per-user personalisation.

**What is not shipped.** There is no loader: the two Parquet exports are the only populated form
of the model. Note that `movie_item_recommendations.model_version` is not produced by the
trainer export, so a loader must supply it.

## Quality gates

Both gates are computed inside the pipeline and persisted in its metrics output. Both passed on
this run. There is no `--gates-only` mode for this pipeline, so the gates are re-derived by
re-running it.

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

## Intended use

- Item-to-item "more like this" recommendations served straight from the precomputed tables, with
  no ratings matrix and no per-user history.
- Bootstrapping a ranking signal where no user history exists yet: look up the neighbours of the
  item the visitor is already viewing.
- Training or evaluating your own recommender: the 64-dimensional item factors are usable as
  features, and the holdout numbers above give you a baseline to compare against.

## Out of scope

- Personalised ranking of a logged-in user's home feed. The fold-in path that would enable it is
  not implemented.
- Any decision about a person: hiring, credit, moderation, or content takedowns.
- Predicting a rating value for one user and one movie. The model produces rankings from binary
  positives, not calibrated scores.
- Serving brand-new items or a newly released film: no interaction data means no vector.

## Provenance, licensing and attribution

- **Licence of this artifact: CC-BY-NC-4.0.** It covers the two exported Parquet tables, this
  dataset card, and the pipeline output that produced them. Use them, share them, adapt them,
  with attribution — but not commercially, because that is the boundary the source data already
  carries.
- **Training data: MovieLens `ml-latest`** (F. Maxwell Harper and Joseph A. Konstan, *The
  MovieLens Datasets: History and Context*, ACM TiiS 5(4), 2015), distributed by GroupLens
  Research for **non-commercial research and education** use. No ratings are redistributed
  here. The latent factors are a factorization of that ratings matrix, which is why this
  artifact inherits the non-commercial restriction instead of being relicensed around it.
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
  patterns even without user identifiers. Do not present per-item factor values as if they were
  neutral genre tags.
- **Two published datasets, two licences.** The catalog these tables join to is published
  separately as `FluxFae/ml-movie-catalog-2026` (CC-BY-SA-4.0, with MovieLens-derived columns
  flagged non-commercial). This export is CC-BY-NC-4.0 because it is a factorization of the
  MovieLens ratings matrix, not because of the catalog. No plot text, genre, title or release
  date is used as a feature here.

## Reproduction

```bash
# Prerequisite: the enriched catalog, published as data/master_catalog_enriched.parquet in
# FluxFae/ml-movie-catalog-2026, plus the MovieLens ml-latest ratings.csv from GroupLens

# Full pipeline: temporal split, PureSVD + popularity baseline, both quality gates, exports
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
