# ML Movie Catalog

An open, reproducible movie corpus — **85,600 titles** with licensed plot summaries — plus the models and
the vector index behind a plot-aware movie application.

This repository produces three things: a **dataset** anyone can download, a **pgvector plot index**
that answers questions about endings and twists, and two **trained models** (review sentiment, published
to the Hugging Face Hub, and item recommendation, exported for serving). Everything is built by one
reproducible pipeline, and no TMDB content ever reaches training: TMDB is used only as a join key for
presentation.

---

## In the application

<p><!-- TODO: replace each placeholder with a real screenshot in docs/images/ --></p>

> **Screenshot pending** — *Plot RAG chat*: a grounded answer about a film's ending, next to the inspector
> that shows the exact retrieved chunks with their cosine scores.

> **Screenshot pending** — *Review sentiment*: a user critique scored Positive/Negative with confidence, next
> to the 25,000-review confusion matrix.

> **Screenshot pending** — *Recommender evaluation*: Precision@5 / Recall@5 / NDCG@5 with the explainability
> breakdown behind a recommended title.

## What is inside

| Component | What it does | Where it lives | Status |
|---|---|---|---|
| **ML Movie Catalog** | 85,600 movies joined across MovieLens, CMU Movie Summary Corpus and Wikipedia, with per-row licence provenance | [Hugging Face dataset](https://huggingface.co/datasets/FluxFae/ml-movie-catalog-2026) | Published, `1.0.0` |
| **Plot RAG** | 19,209 embedded plot chunks over the 5,000 most-rated films, served from pgvector | Neon Postgres, alias `mmd-prod` | Live |
| **Sentiment** | Binary review classifier exported to ONNX INT8 | [Hugging Face model](https://huggingface.co/FluxFae/movie-review-sentiment-onnx-int8) | Published |
| **Recommender** | PureSVD latent factors with a temporal per-user holdout, exported for serving | [Hugging Face dataset](https://huggingface.co/datasets/FluxFae/ml-movie-recommender-2026) | Published |

## The dataset

The catalog is the largest thing you can use today without running anything.

- **85,600 movies**, one row per title, joined on canonical `tmdb_id` / `movielens_id` / `imdb_id`.
- **20,298 plot summaries**: 17,473 from the *CMU Movie Summary Corpus* (`CC-BY-SA-3.0`, mostly pre-2013) and
  2,825 modern ones from *English Wikipedia* (`CC-BY-SA-4.0`), each row keeping its own `plot_license`,
  `wikipedia_url`, page and revision ids.
- **Published under `CC-BY-SA-4.0`**, with one honest boundary: the MovieLens-derived columns
  (`movielens_id`, `title`, `year`, `rating_count`, `ml_genres`) come from a corpus licensed for
  **non-commercial** use. The open part is `tmdb_id` + `plot_summary` + `plot_license`.

```bash
pip install datasets
# one config, one split
python -c "from datasets import load_dataset; ds = load_dataset('FluxFae/ml-movie-catalog-2026', split='train'); print(ds)"
```

Full schema, coverage metrics and attribution requirements: [dataset card](docs/DATASET_CARD.md).

## Plot RAG

The retrieval index is what makes the application able to answer *"explain the ending of Inception"* with
the actual plot text instead of a hallucination.

- **Corpus**: the 5,000 most-rated films that have a plot summary → **19,209 chunks** (mean 1,017
  characters, max 1,200, 200-character overlap).
- **Embeddings**: `google/embeddinggemma-2`, 768 dimensions, L2-normalised, using the model card's own
  retrieval prompts. Vectors are computed in fp32 because bf16 made a document's vector depend on its batch
  composition.
- **Storage**: Neon pgvector with generation/alias promotion — a generation that fails its gate is never
  promoted.
- **Measured retrieval quality** over 200 self-retrieval cases: recall@3 **0.790**, recall@5 **0.830**,
  recall@10 **0.865**, MRR **0.7576**.
- **Cross-provider parity**: the same corpus embedded through Cloudflare Workers AI
  (`@cf/google/embeddinggemma-2`) agrees with the local encoder at mean cosine **0.999975**, minimum
  **0.999856**, top-5 agreement **1.000000**.

## Sentiment

A binary classifier for user critiques, trained on `aclImdb` and shipped as ONNX INT8 so it runs on CPU
without a GPU.

- Macro **F1 0.9276** on the 25,000-review test split, against a TF-IDF baseline at **0.9039**.
- Exported with its tokenizer and a `config.json` carrying the `id2label` map, so `transformers` +
  `onnxruntime` load it without guessing which logit is which.
- **Published on the Hugging Face Hub**:
  [`FluxFae/movie-review-sentiment-onnx-int8`](https://huggingface.co/FluxFae/movie-review-sentiment-onnx-int8)
  — MIT, 190 MB INT8, CPU only. Download it and run it with `onnxruntime`, or read the card there.
- Model card: [docs/MODEL_CARD.md](docs/MODEL_CARD.md). The same text is published as the README of the
  Hub repo, so the two stay in sync.
- The application serves it from the separate MLOps service, which bakes `model_int8.onnx` into its own
  container. [`spaces/sentiment`](spaces/sentiment) is a standalone community demo — a FastAPI service
  exposing `/health`, `/metrics`, `/predict` and `/predict/batch` — that packages the same model for
  sharing; it is not part of this project's pipeline or serving path.

## Recommender

A collaborative-filtering baseline that the application actually serves, and the honesty check that comes
with it.

- Temporal per-user holdout over **10,000 evaluated users**, with popularity as the baseline it must beat.
- **NDCG@10 0.127254 vs 0.069434** for popularity (**+83.27%**); **Precision@10 0.09195 vs 0.05113**
  (**+79.84%**).
- Exported as Neon-ready item vectors and similarity tables.
- **Published on the Hugging Face Hub**:
  [`FluxFae/ml-movie-recommender-2026`](https://huggingface.co/datasets/FluxFae/ml-movie-recommender-2026)
  — CC-BY-NC-4.0, two Parquet tables: 8,971 items × 64 latent factors and 179,420 precomputed
  item-to-item neighbours. Both are browsable in the dataset viewer and loadable with
  `load_dataset`.
- Dataset card: [docs/DATASET_CARD_RECOMMENDER.md](docs/DATASET_CARD_RECOMMENDER.md). The same text is
  published as the README of the Hub repo, so the two stay in sync.

## The application

The chat, the critique scoring and the recommendation panels are built in a separate repository:
**[FluxFae/ML-Movie-Recommender](https://github.com/FluxFae/ML-Movie-Recommender)**. This repository owns
the data, the models and the vector index that it consumes.

## Running the pipeline yourself

Every artifact above is reproducible on a laptop: no GPU, no cloud account, no scraping.

```bash
uv sync --extra dev --extra rag --extra sentiment --extra recommender
```

Build order, gates, CLI flags and the measured numbers behind each step are documented in the
**[pipeline and operations guide](docs/PIPELINE.md)**.

## Licence and attribution

Plot summaries are `CC-BY-SA-3.0` (CMU) and `CC-BY-SA-4.0` (Wikipedia); the published catalog is
`CC-BY-SA-4.0`. **MovieLens-derived columns are non-commercial**: if you need a commercial licence, use
`tmdb_id` + `plot_summary` + `plot_license` and leave the MovieLens columns alone.

If you reuse the plot text, keep `plot_license`, `wikipedia_url`, `wikipedia_page_id`,
`wikipedia_rev_id` and `plot_retrieved_at` with it: those columns are the attribution the licence requires.
Citation details are in the [dataset card](docs/DATASET_CARD.md).

The published sentiment model is **MIT**; the dataset is **CC-BY-SA-4.0**. They are separate artifacts with
separate terms — the model licence does not extend to the catalog, and the catalog licence does not cover the
model weights.

## Built with

This repository was built together with **[Gentle Shell](https://github.com/Gentleman-Programming/gentle-shell)**,
an agent harness for disciplined, reviewable engineering work. What it changed is how the work was done, not
what the models are: every feature started from a written specification, landed as small reviewable work
units, and had to pass independent verification before anything was called complete. Every number in the
cards comes from a run the pipeline actually executed — the harness is the reason nothing was reported as
finished before it ran.

If you are building MLOps work of your own and want that same discipline around an agent, the harness is
worth a look.
