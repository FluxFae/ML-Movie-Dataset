---
language:
  - en
license: cc-by-sa-4.0
pretty_name: ML Movie Catalog (MovieLens + CMU + Wikipedia CC-BY-SA)
size_categories:
  - 10K<n<100K
task_categories:
  - text-retrieval
  - feature-extraction
  - tabular-classification
tags:
  - movies
  - movielens
  - wikipedia
  - rag
  - recommender-systems
  - machine-learning
  - education
  - movie-plots
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/master_catalog_enriched.parquet
dataset_info:
  features:
    - { name: movielens_id, dtype: int64 }
    - { name: tmdb_id, dtype: int64 }
    - { name: imdb_id, dtype: int64 }
    - { name: wiki_id, dtype: string }
    - { name: freebase_id, dtype: string }
    - { name: title, dtype: string }
    - { name: cmu_title, dtype: string }
    - { name: norm_title, dtype: string }
    - { name: year, dtype: int64 }
    - { name: cmu_year, dtype: int64 }
    - { name: ml_genres, dtype: string }
    - { name: cmu_genres, dtype: string }
    - { name: catalog_source, dtype: string }
    - { name: match_type, dtype: string }
    - { name: has_plot_summary, dtype: bool }
    - { name: plot_source, dtype: string }
    - { name: plot_license, dtype: string }
    - { name: plot_summary, dtype: string }
    - { name: rating_count, dtype: int64 }
    - { name: wikipedia_title, dtype: string }
    - { name: wikipedia_page_id, dtype: int64 }
    - { name: wikipedia_rev_id, dtype: int64 }
    - { name: wikipedia_url, dtype: string }
    - { name: plot_retrieved_at, dtype: string }
  splits:
    - name: train
      num_examples: 85600
---

# ML Movie Catalog — Master Catalog & CC-BY-SA Plot Summaries

## Quickstart

```python
# 1. Hugging Face Datasets: one config, one split, 85,600 rows
from datasets import load_dataset

ds = load_dataset("FluxFae/ml-movie-catalog-2026", split="train")
ds[0]["title"], ds[0]["year"], ds[0]["plot_source"], ds[0]["plot_license"]

# 2. Plain pandas over the Parquet file (no `datasets` needed)
import pandas as pd

df = pd.read_parquet("hf://datasets/FluxFae/ml-movie-catalog-2026/data/master_catalog_enriched.parquet")
with_plots = df[df["has_plot_summary"]]            # 20,298 rows
modern = df[(df["year"] >= 2013) & df["has_plot_summary"]]   # 2,884 rows
```

Two files are published and only the enriched one is a dataset config:

| File | Rows | What it is |
| :--- | :--- | :--- |
| `data/master_catalog_enriched.parquet` | `85,600` | The catalog **with** Wikipedia enrichment (24 columns). This is the config the viewer loads. |
| `data/master_catalog.parquet` | `85,600` | The base catalog built from MovieLens + Belief 2024 + CMU before enrichment (18 columns). Downloadable, not a config, kept for provenance. |

## 1. Overview & Legal Boundary

This dataset unifies open movie metadata and plot summaries for downstream **Recommender Systems** and **Plot Retrieval-Augmented Generation (RAG)** pipelines within `ml-movie-data`.

### Intended use — didactic first

**This dataset is published as teaching material.** It exists so that a student, a certification candidate or a portfolio project can practise on a real-shaped corpus: 85,600 movies with per-row licence provenance, on a laptop, with no GPU, no credentials and no scraping. The primary intended uses are:

- **Studying machine learning**: the catalog is a real-shaped, imperfect corpus — popularity bias, partial coverage, heterogeneous licences — so every pipeline decision you make on it has a visible consequence instead of a clean textbook answer. Section 5 has practical exercises.
- **Learning the shape of a recommender or RAG pipeline**: join identifiers, build a retrieval corpus, evaluate recall on a query set, and see where an open dataset stops and a production system would start.
- **A worked reference to read alongside code**: the companion repository `ml-movie-data` shows how this catalog is built, validated and gated, so the numbers in this card can be reproduced instead of trusted.

What it is **not** intended for: production recommendation or ranking, any inference about real audience preferences, any commercial use of the MovieLens-derived columns, or any claim about the quality of the films themselves. Treat it as a well-behaved, honestly documented test object — not as a product dataset.

- **Presentation-Only TMDB Boundary**: TMDB data is **never** scraped, stored for training, or indexed into the RAG vector store. This dataset stores only the canonical `tmdb_id` foreign key so the frontend presentation layer can render posters, cast, and metadata dynamically at request time.
- **Open Training & Retrieval Corpus**: All plot summaries come strictly from **CMU Movie Summary Corpus** (`CC-BY-SA-3.0`) and **English Wikipedia** (`CC-BY-SA-4.0`), enabling open redistribution under `CC-BY-SA-4.0` with per-row provenance.
- **MovieLens provenance is NOT free for commercial use**: the catalog fields `movielens_id`, `rating_count`, `title`, `year` and `ml_genres` derive from **MovieLens `ml-latest` / `ml_belief_2024_data_release_2`** (GroupLens Research), whose terms restrict use to **non-commercial** purposes and forbid redistribution of the ratings themselves. This repository redistributes a **derived catalog of identifiers, titles and aggregate rating counts**, never rating events nor user identifiers, and ships no MovieLens file verbatim. If you intend a commercial use, treat the MovieLens-derived columns as non-commercial and rely instead on `tmdb_id` + `plot_summary` + `plot_license`, which are the genuinely open part. `rating_count` is a popularity aggregate used for corpus ranking and is not a recommendation signal by itself.

## 2. Source Datasets & Attribution

| Source | Role | License | Coverage in Catalog |
| :--- | :--- | :--- | :--- |
| **MovieLens `ml-latest`** | Canonical `movieId`, titles, release years, genres, `imdbId`, `tmdbId`, and `rating_count` | GroupLens Research (non-commercial) | 85,600 deduplicated movies (1874–2023) |
| **MovieLens `ml_belief_2024_data_release_2`** | Additional catalog provenance cross-reference | GroupLens Research | Overlap tracked via `catalog_source` (18,602 unlinked titles without `tmdbId` excluded) |
| **CMU Movie Summary Corpus** | Historical plot summaries (primarily pre-2013) | `CC-BY-SA-3.0` | 17,473 matched plot summaries |
| **English Wikipedia (via Wikidata + MediaWiki API)** | Modern plot summaries (`year >= 2013`, Top 3,000 by `rating_count`) | `CC-BY-SA-4.0` | 2,825 enriched plot summaries |

### Per-Row CC-BY-SA-4.0 Attribution

Every Wikipedia-enriched row (`plot_source == "wikipedia"`) preserves full revision-level attribution required by `CC-BY-SA-4.0`:
- `wikipedia_title`: Canonical English Wikipedia article title
- `wikipedia_page_id`: MediaWiki page identifier
- `wikipedia_rev_id`: Exact MediaWiki revision ID retrieved
- `wikipedia_url`: Canonical `https://en.wikipedia.org/wiki/...` URL
- `plot_retrieved_at`: UTC ISO-8601 retrieval timestamp

## 3. Dataset Statistics (Observed Baseline)

Measured on `artifacts/catalog/master_catalog_enriched.parquet` (`catalog_join_report.json` + `wikipedia_enrichment_report.json`):

- **Total movies (`master_catalog_enriched`)**: `85,600` (unique `tmdb_id`, unique `movielens_id`)
- **Total movies with plot summaries**: `20,298` (`23.7%` of full catalog; up from `17,473`)
  - `cmu` (`CC-BY-SA-3.0`): `17,473`
  - `wikipedia` (`CC-BY-SA-4.0`): `2,825`
- **Modern movies (`year >= 2013`)**: `28,506` total
  - Before enrichment: `59` plots (`0.21%`)
  - After Top-3,000 enrichment: `2,884` plots (`10.12%`, `+2,825` modern plots)
- **Top-3,000 Wikipedia enrichment resolution breakdown**:
  - Candidates selected (`year >= 2013`, missing CMU plot, ranked by `rating_count DESC`): `3,000`
  - `found`: `2,825` (`94.17%` hit rate: `2,816` via Wikidata `P345` IMDb ID, `8` via Wikidata `P4947` TMDb ID, `1` via MediaWiki search fallback)
  - `no_plot_section`: `114` (page exists but lacked a valid plot section `>= 120` chars and `>= 25` words)
  - `no_wikipedia_page`: `61`
  - `error`: `0`
- **Wikipedia plot length distribution**: `min = 146` chars, `median = 3,638` chars, `mean = 3,458.3` chars, `max = 19,119` chars

## 4. Schema (`master_catalog_enriched.parquet`)

| Column | Type | Description |
| :--- | :--- | :--- |
| `movielens_id` | `int64` | Canonical MovieLens `movieId` (unique, sorted ascending) |
| `tmdb_id` | `int64` | Canonical TMDB movie ID (unique, non-null) |
| `imdb_id` | `int64` | Numeric IMDb ID (`-1` when missing) |
| `wiki_id` | `string` | CMU/Freebase Wikipedia ID when matched to CMU |
| `freebase_id` | `string` | Freebase MID from CMU metadata |
| `title` | `string` | MovieLens title including `(YYYY)` |
| `cmu_title` | `string` | Matched CMU title (empty if unmatched) |
| `norm_title` | `string` | Normalized lowercase alphanumeric title without leading articles |
| `year` | `int64` | Release year extracted from MovieLens title (`1870..2030`) |
| `cmu_year` | `Int64` | Release year from CMU metadata (nullable) |
| `ml_genres` | `string` | Pipe-separated MovieLens genres |
| `cmu_genres` | `string` | JSON-encoded Freebase genres from CMU |
| `catalog_source` | `string` | `ml-latest`, `ml-latest+belief2024`, or `belief2024` |
| `match_type` | `string` | `exact_year`, `year_plus_minus_1`, or `no_cmu_match` |
| `has_plot_summary` | `bool` | `True` when `plot_summary` is populated |
| `plot_source` | `string` | `cmu`, `wikipedia`, or `none` |
| `plot_license` | `string` | `CC-BY-SA-3.0`, `CC-BY-SA-4.0`, or `none` |
| `plot_summary` | `string` | Cleaned plain-text plot summary |
| `rating_count` | `int64` | Total MovieLens ratings count for the movie |
| `wikipedia_title` | `string` | Resolved English Wikipedia article title |
| `wikipedia_page_id` | `Int64` | English Wikipedia `pageid` (nullable) |
| `wikipedia_rev_id` | `Int64` | English Wikipedia `revid` (nullable) |
| `wikipedia_url` | `string` | Canonical Wikipedia article URL |
| `plot_retrieved_at` | `string` | UTC ISO-8601 timestamp when Wikipedia revision was fetched |

## 5. Data Quality Gates & Known Biases

### Automated Quality Invariants (`pytest`)
- **Entity Uniqueness & Integrity**: `tmdb_id` and `movielens_id` are non-null and strictly unique across all `85,600` rows; `movielens_id` is monotonically increasing.
- **Temporal Bounds**: Every release `year` lies within `[1870, 2030]`.
- **Non-Destructive Precedence**: Existing `cmu` plot summaries are never overwritten during Wikipedia enrichment.
- **Provenance Completeness**: Every `wikipedia` row enforces non-empty `wikipedia_url`, `plot_retrieved_at`, `plot_license == "CC-BY-SA-4.0"`, and positive `wikipedia_page_id` / `wikipedia_rev_id`.
- **Markup Hygiene**: `<ref>` tags, HTML comments, `[[File:...]]`, and standard templates/wikilinks are stripped; plots must satisfy `>= 120` chars and `>= 25` words.

### Practising machine learning with this dataset

This catalog is shaped like a small, honest ML problem: one join across three sources, one text column worth modelling, and real defects you are supposed to notice. It fits on a laptop, needs no GPU and no credentials, and every number below can be reproduced. If you are learning ML, here is what it lets you do hands-on:

- **Entity resolution and join quality**: `match_type` records how each row was joined (`exact_year`, `year_plus_minus_1`, `no_cmu_match`) and `norm_title` shows the normalization that made it possible. Measure how much of your pipeline's quality is decided at the join, before any model exists.
- **A baseline before a model**: `plot_summary` is clean plain text and small enough to build a TF-IDF or BM25 baseline for content-based retrieval in minutes. Only then reach for embeddings, and keep the baseline to prove the embeddings were worth it.
- **Retrieval evaluation done properly**: build a query set, then report recall@k and MRR instead of eyeballing neighbours. Chunking strategy changes those numbers more than the model does.
- **Split discipline and leakage**: the fields `year`, `rating_count` and `plot_retrieved_at` make temporal and popularity leakage easy to introduce and easy to demonstrate. A model that looks good because it saw the future is the most common beginner mistake in this domain.
- **Bias and coverage measurement**: quantify the popularity cut, the English-only bias and the year distribution with a coverage matrix, and decide what your metric is hiding.
- **Working with imperfect, licensed text**: markup residue, `plot_source == "none"` rows, and two different CC-BY-SA licences inside one column — the unglamorous part of every real NLP project.

For a worked reference, the companion repository `ml-movie-data` implements the full path: a recommender evaluated against a popularity baseline, a sentiment model with ONNX export, and a RAG pipeline with retrieval evaluation. Read it next to the data, then re-implement one piece from scratch.

No prior dataset is required: download it, write your first baseline in ten lines of pandas, and the abstractions stop being abstract.

### Known Biases & Limitations
- **Coverage, not absence, of modern plots**: Wikipedia enrichment **was** performed for modern cinema (`year >= 2013`), but only for the **Top 3,000 by `rating_count`**, and `2,825` of those were resolved (`94.17%`). Because the catalog holds `28,506` movies from 2013 onwards, that leaves `2,884` modern movies with a plot (`10.12%`) and `25,622` without one. Those are the long tail, not a failed lookup: expanding the run (`--top-n 0`) reuses the JSONL cache and is rate-limit bound, not blocked.
- **Catalog cutoff at 2023**: `ml-latest/links.csv` stops in 2023, so no movie released after 2023 carries a `tmdb_id` here (`0` rows with `year >= 2024`). Titles from `ml_belief_2024_data_release_2` exist in the metadata cross-reference but lack a `tmdb_id` link.
- **Wikipedia lookup failures are retained, not hidden**: `114` candidates have a page but no usable plot section (`no_plot_section`, threshold `>= 120` chars and `>= 25` words) and `61` have no page at all (`no_wikipedia_page`); both stay in the catalog with `plot_source == "none"`.
- **Popularity Selection Bias (2013+)**: Modern enrichment (`Top 3,000`) prioritizes movies by MovieLens `rating_count DESC`. Long-tail or obscure post-2013 films remain unenriched (`plot_source == "none"`) until expanded incrementally via `--top-n 0` using the JSONL cache.
- **Language Bias**: Plot summaries are strictly English (`en.wikipedia.org` and English CMU summaries).
- **Upstream Markup Edge Cases**: In spot checks across the `2,825` Wikipedia summaries, `5` rows (`0.18%`) retain minor unclosed upstream editor tokens (e.g., unclosed `[[` wikilinks or `{{efn` / `{{multiple image` blocks) from Wikipedia source pages.
- **Unlinked Belief 2024 Titles**: `18,602` movies in `ml_belief_2024_data_release_2` lack a `tmdbId` in `ml-latest/links.csv` and are excluded to preserve the `tmdb_id` presentation contract.

## 6. Reproducibility

```bash
# 1. Build base Master Catalog (MovieLens + Belief 2024 + CMU)
python -m ml_movie_data.catalog.build_catalog \
  --ml-movies data/ml-latest/movies.csv \
  --ml-links data/ml-latest/links.csv \
  --belief-movies data/ml_belief_2024_data_release_2/movies.csv \
  --cmu-metadata data/MovieSummaries/movie.metadata.tsv \
  --cmu-plots data/MovieSummaries/plot_summaries.txt \
  --out-dir artifacts/catalog

# 2. Enrich Top 3,000 modern movies (2013+) via Wikidata + MediaWiki APIs (incremental cache)
python -m ml_movie_data.catalog.enrich_wikipedia \
  --catalog artifacts/catalog/master_catalog.parquet \
  --ratings data/ml-latest/ratings.csv \
  --cache artifacts/catalog/wikipedia_plot_cache.jsonl \
  --out-dir artifacts/catalog \
  --top-n 3000 \
  --delay-seconds 0.3
```

## 7. Citation & Versioning

### Cite this dataset

```bibtex
@dataset{fluxfae_ml_movie_catalog_2026,
  author    = {FluxFae},
  title     = {ML Movie Catalog: MovieLens identifiers joined with CMU and Wikipedia CC-BY-SA plot summaries},
  year      = {2026},
  publisher = {Hugging Face},
  version   = {1.0.0},
  url       = {https://huggingface.co/datasets/FluxFae/ml-movie-catalog-2026},
  note      = {Plot summaries CC-BY-SA-3.0 (CMU) and CC-BY-SA-4.0 (Wikipedia); MovieLens-derived columns are non-commercial}
}
```

If you use the plot summaries in a derivative work, keep `plot_license`, `wikipedia_url` and `plot_retrieved_at` with the text: they are the per-row attribution that CC-BY-SA requires.

### Versioning and changelog

| Version | Date | Change |
| :--- | :--- | :--- |
| `1.0.0` | 2026-12-04 | First release. `85,600` movies; `20,298` plot summaries (`17,473` CMU + `2,825` Wikipedia CC-BY-SA-4.0); Top-3,000 modern enrichment at a `94.17%` hit rate. |

Every published revision keeps the same column contract. A column is renamed, removed or retyped only in a major version, and the changelog above says which one.

### Provenance files

- `data/catalog_join_report.json` — row counts and match breakdown of the MovieLens + Belief 2024 + CMU join.
- `data/wikipedia_enrichment_report.json` — the full Top-3,000 run: resolution methods, failure classes, and plot length distribution. Every number in section 3 comes from these two files, not from memory.
