# ml-movie-data

MLOps training, dataset curation, and ISTQB CT-AI v2 quality-gate repository for the TMDB movie portfolio application.

## Architecture & Principles

- **Legal Training Boundary**: All models and RAG indices are trained strictly on open datasets (`ml-latest`, `ml_belief_2024_data_release_2`, `aclImdb`, `MovieSummaries`, and CC-BY-SA Wikipedia plot summaries). TMDB is used exclusively in the presentation layer via canonical `tmdb_id`.
- **Three ML/SLM/RAG Modules**:
  1. **Recommender**: Temporal per-user holdout + Collaborative Filtering latent factors exported for Neon (`Precision@K`, `Recall@K`, `NDCG@K`, TP/FP/FN).
  2. **Sentiment Analysis**: Fine-tuned binary classifier on `aclImdb` exported to ONNX INT8 (plus an Unsloth QLoRA benchmark) with full 25k test confusion matrix.
  3. **Plot RAG**: `google/embeddinggemma-2` embeddings stored in Neon `pgvector`, queried via Cloudflare Workers AI (`@cf/google/embeddinggemma-2`) and Gemma 4 API.
- **ISTQB CT-AI v2 Quality Gates**: Automated schema & temporal leakage checks, baseline superiority gates, metamorphic/adversarial sentiment tests, RAG retrieval metrics, and Data/Model Cards.

## Catalog Pipeline & Dataset Card

See [docs/DATASET_CARD.md](docs/DATASET_CARD.md) for the full Hugging Face Data Card, schema, observed coverage metrics, CC-BY-SA attribution, and ISTQB CT-AI v2 data quality invariants.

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

Train and evaluate the temporal-split PureSVD Collaborative Filtering model against the Popularity Baseline (`Precision@K`, `Recall@K`, `NDCG@K`, `TP/FP/FN` for `K=3,5,10,20`), enforce ISTQB CT-AI v2 anti-leakage and baseline-beat gates, and export Neon-ready tables (see [neon_schema.sql](src/ml_movie_data/recommender/neon_schema.sql)):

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

## Plot RAG Pipeline & pgvector Index

Chunk the Top-N plots by rating count, embed them with `google/embeddinggemma-2` (mean pooling, L2-normalised, model-card retrieval prompts), export the artifacts, and enforce the ISTQB CT-AI v2 RAG gates (retrieval quality, chunk transparency, embedding stability). The Neon schema is [rag_schema.sql](src/ml_movie_data/rag/rag_schema.sql): generations are written under a fresh name and promoted by alias.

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

The loader applies the pgvector schema, writes the generation under its own name, promotes the alias, and proves the alias answers with a live cosine query against `rag_chunk_vector` before the promotion is committed: a generation that fails the gate is never promoted and the command exits non-zero. The connection string comes from `DATABASE_URL`; the command loads `.env.local` (then `.env`) from the working directory or the repository root and never prints the value. Artifacts resolve from the repository, so the command works from any directory.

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

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
```
