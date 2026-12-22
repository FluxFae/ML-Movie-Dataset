# ML Movie Data — pipeline and operations

MLOps training and dataset-curation pipeline that builds the open **ML Movie Catalog**, trains the sentiment and recommender models, and publishes the pgvector-backed Plot RAG index consumed by the [ML Movie Recommender](https://github.com/FluxFae/ML-Movie-Recommender) application.

## Architecture & Principles

- **Legal Training Boundary**: All models and RAG indices are trained strictly on open datasets (`ml-latest`, `ml_belief_2024_data_release_2`, `aclImdb`, `MovieSummaries`, and CC-BY-SA Wikipedia plot summaries). TMDB is used exclusively in the presentation layer via canonical `tmdb_id`.
- **Three ML/SLM/RAG Modules**:
  1. **Recommender**: Temporal per-user holdout + Collaborative Filtering latent factors exported for Neon (`Precision@K`, `Recall@K`, `NDCG@K`, TP/FP/FN).
  2. **Sentiment Analysis**: Fine-tuned binary classifier on `aclImdb` exported to ONNX INT8 (plus an Unsloth QLoRA benchmark) with full 25k test confusion matrix.
  3. **Plot RAG**: `google/embeddinggemma-2` embeddings stored in Neon `pgvector`, queried via Cloudflare Workers AI (`@cf/google/embeddinggemma-2`) and Gemma 4 API.
- **Automated quality gates**: Automated schema & temporal leakage checks, baseline superiority gates, metamorphic/adversarial sentiment tests, RAG retrieval metrics, and Data/Model Cards.

## Catalog Pipeline & Dataset Card

See [docs/DATASET_CARD.md](DATASET_CARD.md) for the full Hugging Face Data Card, schema, observed coverage metrics, CC-BY-SA attribution, and data-quality invariants.

```bash
# Build base Master Catalog
.venv/Scripts/python.exe -m ml_movie_data.catalog.build_catalog \
  --ml-movies data/ml-latest/movies.csv \
  --ml-links data/ml-latest/links.csv \
  --belief-movies data/ml_belief_2024_data_release_2/movies.csv \
  --cmu-metadata data/MovieSummaries/movie.metadata.tsv \
  --cmu-plots data/MovieSummaries/plot_summaries.txt \
  --out-dir artifacts/catalog

# Enrich Top 3,000 modern movies (2013+) via Wikipedia CC-BY-SA-4.0
.venv/Scripts/python.exe -m ml_movie_data.catalog.enrich_wikipedia \
  --catalog artifacts/catalog/master_catalog.parquet \
  --ratings data/ml-latest/ratings.csv \
  --cache artifacts/catalog/wikipedia_plot_cache.jsonl \
  --out-dir artifacts/catalog \
  --top-n 3000
```

## Recommender Pipeline & Neon Exports

Train and evaluate the temporal-split PureSVD Collaborative Filtering model against the Popularity Baseline (`Precision@K`, `Recall@K`, `NDCG@K`, `TP/FP/FN` for `K=3,5,10,20`), enforce anti-leakage and baseline-beat gates, and export Neon-ready tables (see [neon_schema.sql](../src/ml_movie_data/recommender/neon_schema.sql)). The measured results, gates, limitations and the cold-start story are documented in the [recommender dataset card](DATASET_CARD_RECOMMENDER.md).

```bash
uv sync --extra dev --extra recommender
.venv/Scripts/python.exe -m ml_movie_data.recommender.train_recommender \
  --catalog artifacts/catalog/master_catalog_enriched.parquet \
  --ratings data/ml-latest/ratings.csv \
  --out-dir artifacts/recommender \
  --n-factors 64 \
  --min-item-interactions 50 \
  --max-eval-users 10000 \
  --top-k-export 20
```

### Loading the recommendations into Neon

The loader reads `artifacts/recommender/movie_item_recommendations.parquet` (the precomputed item-to-item neighbours the site reads on every movie page), validates the invariants the serving table depends on before it touches the database, writes the rows into `movie_item_recommendations` in batches with `model_version` stamped on each one, and verifies the row count inside the same transaction before it commits: a bad load rolls back and leaves the previous content untouched. `--model-version` defaults to `mmd-rec-v1`; `--replace` deletes the existing rows in that same transaction before inserting. The connection string follows the same rule as the RAG loader: `DATABASE_URL` from the environment or `--dsn`, never echoed back, with `.env.local` (then `.env`) loaded the same way (`--env-file` picks the file explicitly).

```bash
# .env.local (gitignored): the Neon project's direct connection string
# DATABASE_URL=postgresql://neondb_owner:...@ep-xxxx.eu-central-1.aws.neon.tech/neondb?sslmode=require

uv sync --extra dev --extra rag --extra recommender
.venv/Scripts/python.exe -m ml_movie_data.recommender.load_recommender_index

# validate the export and print the load plan, no connection opened
.venv/Scripts/python.exe -m ml_movie_data.recommender.load_recommender_index --dry-run

# re-load from scratch (deletes the current rows first, in the same transaction)
.venv/Scripts/python.exe -m ml_movie_data.recommender.load_recommender_index --replace
```

## Plot RAG Pipeline & pgvector Index

Chunk the Top-N plots by rating count, embed them with `google/embeddinggemma-2` (mean pooling, L2-normalised, model-card retrieval prompts), export the artifacts, and enforce the RAG gates (retrieval quality, chunk transparency, embedding stability). The Neon schema is [rag_schema.sql](../src/ml_movie_data/rag/rag_schema.sql): generations are written under a fresh name and promoted by alias.

```bash
uv sync --extra dev --extra rag
.venv/Scripts/python.exe -m ml_movie_data.rag.build_rag_index \
  --catalog artifacts/catalog/master_catalog_enriched.parquet \
  --out-dir artifacts/rag \
  --top-n 5000

# Re-run every gate from the exported artifacts, no GPU or model needed
.venv/Scripts/python.exe -m ml_movie_data.rag.build_rag_index \
  --out-dir artifacts/rag \
  --gates-only
```

### Loading the index into Neon

The loader applies the pgvector schema, writes the generation under its own name, promotes the alias, and proves the alias answers with a live cosine query against `rag_chunk_vector` before the promotion is committed: a generation that fails the gate is never promoted and the command exits non-zero. The connection string comes from `DATABASE_URL`; the command loads `.env.local` (then `.env`) from the working directory or the repository root and never prints the value. The first file to define a variable wins, so a value a later file cannot override is announced by name (never by value) instead of being dropped silently, and loaded paths print relative to the checkout. A rejected connection string is never echoed back, not even in part. Artifacts resolve from the repository, so the command works from any directory.

```bash
# .env.local (gitignored): the Neon project's direct connection string
# DATABASE_URL=postgresql://neondb_owner:...@ep-xxxx.eu-central-1.aws.neon.tech/neondb?sslmode=require

uv sync --extra dev --extra rag --extra recommender --extra sentiment
.venv/Scripts/python.exe -m ml_movie_data.rag.load_rag_index

# schema only, no artifacts needed
.venv/Scripts/python.exe -m ml_movie_data.rag.load_rag_index --schema-only

# re-run the same generation on purpose (deletes it first)
.venv/Scripts/python.exe -m ml_movie_data.rag.load_rag_index --replace
```

Sync **every** extra you use: `uv sync` prunes the extras it was not asked for, and the `rag` extra alone would drop the recommender and sentiment dependencies and replace the CUDA torch build with the CPU wheel.

### Cloudflare parity (S5)

`ml_movie_data.rag.cloudflare_parity` re-runs the parity gate between the local model and Workers AI: it embeds a seeded 400-text sample (200 self-retrieval queries plus 200 document chunks) both locally with `google/embeddinggemma-2` at fp32 and through `@cf/google/embeddinggemma-2`, then compares vector distance and top-5 retrieval agreement.

```bash
# sample selection only: no request, no credentials needed
.venv/Scripts/python.exe -m ml_movie_data.rag.cloudflare_parity --dry-run

# the gate: needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN (Workers AI: Read)
.venv/Scripts/python.exe -m ml_movie_data.rag.cloudflare_parity
```

Thresholds: mean cosine ≥ 0.99, minimum cosine ≥ 0.95, and top-5 agreement ≥ 90% (at least 4 of the 5 returned `tmdb_id`s must match). `artifacts/rag/cloudflare_parity.json` is written only when every threshold passes; a failing run exits non-zero and writes nothing. Credentials are read from the local dotenv files and never printed, and the token variable name is selectable with `--token-env NAME` (or `CLOUDFLARE_TOKEN_ENV`) when the project keeps several Cloudflare tokens.

The model speaks the OpenAI embeddings contract: the request key is `input` and each result row carries `index` + `embedding`.

Measured on 2026-12-09 (seed `20261204`, 200 queries + 200 documents): mean cosine **0.999975**, minimum **0.999856**, top-5 agreement **1.000000** over 200/200 queries, 0 failing samples.

## Hugging Face Publishing

`ml_movie_data.publish_hf` publishes the catalog, the sentiment ONNX model and the recommender artifacts to the Hub, plus the four internal gate-metrics JSONs to the **private** `FluxFae/ml-movie-serving-metrics` dataset. It is **dry-run by default**: it prints the exact `local -> repo_path` plan, needs no token and performs no network call. Planning refuses to include a dotenv file, `.git`, `.venv`, `data/`, the Wikipedia growth cache, or any path that resolves outside the checkout (a symlinked artifact store included), and fails closed when a required artifact is missing. A `--push` that fails partway reports on **stderr**, as one `error: …` line, exactly which repository paths were already uploaded, and exits non-zero; a repository that cannot be created, a missing token and a refused plan take that same single-line boundary instead of a traceback, and the message never claims a partial publish when nothing reached the Hub. The Hub state is never a guess, and the token is never printed.

The `metrics` target (`recommender_metrics.json`, `sentiment_metrics.json`, `rag_metrics.json`, `cloudflare_parity.json`) is the only publish that ships `*_metrics.json` figures: it goes to the private dataset, which the push requests as `private` so a missing repository can never be created public. The public targets keep their fixed JSON surface — `config.json` and the tokenizer JSONs for sentiment, no metrics file for the recommender — and tests pin that. The four JSONs are versioned in git (the only files under `artifacts/` that are not ignored) and they are the same files published to the private dataset: `recommender_metrics.json` is pinned by MLOps by sha256, so its bytes must not change on a re-publish.

On a `metrics --push`, after the four JSONs are uploaded, `ml_movie_data.publish_hf` also writes `manifests/ml-movie-serving-metrics.json` in this repository and uploads it as `manifest.json` to the private dataset root. That manifest is the publish record the monitoring/MLOps side reads for run date plus publish time: `schema_version` (currently `1`), `artifact` (`ml-movie-serving-metrics`), `hf_repo`, `hf_revision_sha` (the commit sha holding the four JSONs, or `null` when the Hub returns none), `data_git_commit` (this repository's `HEAD`, or `null` when git is unavailable), `published_at` (UTC ISO-8601), and a `files` map keyed by repository file name. Each file entry records `size_bytes`, `sha256`, `generated_at` (from that JSON's top-level string, or `null`), `gates_recomputed_at` when the JSON carries it, and the `pipeline_module` that produced it. Only the `metrics` target writes or uploads a manifest; a dry run writes nothing and the other targets stay unchanged.

```bash
uv sync --extra dev --extra publish

# what would be uploaded, for one target or all of them
.venv/Scripts/python.exe -m ml_movie_data.publish_hf dataset
.venv/Scripts/python.exe -m ml_movie_data.publish_hf sentiment
.venv/Scripts/python.exe -m ml_movie_data.publish_hf recommender
.venv/Scripts/python.exe -m ml_movie_data.publish_hf metrics

# the real upload: needs HF_TOKEN in the environment, never in the repository
$env:HF_TOKEN = "hf_..."
.venv/Scripts/python.exe -m ml_movie_data.publish_hf dataset --push
```

Each target ships its card as the repository README (`docs/DATASET_CARD.md`, `docs/MODEL_CARD.md`, `docs/DATASET_CARD_RECOMMENDER.md`). The namespace defaults to `FluxFae` (the owner the cards cite) and is overridden with `--namespace` or `HF_NAMESPACE`.

## Continuous integration

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on every `push` to `main` and on every `pull_request`, and a newer run for the same ref cancels the one it supersedes:

- **Lint**: `uv run ruff check .` and `uv run ruff format --check .` (`line-length = 100`), after a minimal `uv sync --extra dev`.
- **Test**: `uv run pytest -q` over the whole suite.

CI installs every extra in a **single** `uv sync --extra dev --extra recommender --extra rag --extra sentiment`, because `uv sync --extra X` prunes the extras it was not asked for. It never needs a GPU, a database, or secrets: there is no `DATABASE_URL`, no Postgres service container, and no test opens a network connection or a model download (the RAG tests use fake connections and the sentiment tests use synthesized data). The test job is capped at 20 minutes.

Nothing is trained or exported in CI, so it runs on CPU only: the runner has no GPU, and the `torch` resolved by `uv.lock` executes there on the CPU. The GPU build used on the developer machine (`torch==2.11.0+cu128` from the PyTorch CUDA index) is installed **separately** and is deliberately not pinned in `pyproject.toml`, so it is never part of a CI sync — the CPU path is what CI validates, and the CUDA path stays an explicit local step.

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
```
