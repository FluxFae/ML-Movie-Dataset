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
  - istqb-ct-ai
---

# ML Movie Catalog — Master Catalog & CC-BY-SA Plot Summaries

## 1. Overview & Legal Boundary

This dataset unifies open movie metadata and plot summaries for downstream **Recommender Systems** and **Plot Retrieval-Augmented Generation (RAG)** pipelines within `ml-movie-data`.

- **Presentation-Only TMDB Boundary**: TMDB data is **never** scraped, stored for training, or indexed into the RAG vector store. This dataset stores only the canonical `tmdb_id` foreign key so the frontend presentation layer can render posters, cast, and metadata dynamically at request time.
- **Open Training & Retrieval Corpus**: All plot summaries come strictly from **CMU Movie Summary Corpus** (`CC-BY-SA-3.0`) and **English Wikipedia** (`CC-BY-SA-4.0`), enabling open redistribution under `CC-BY-SA-4.0` with per-row provenance.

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

## 5. ISTQB CT-AI v2 Data Quality Gates & Known Biases

### Automated Quality Invariants (`pytest`)
- **Entity Uniqueness & Integrity**: `tmdb_id` and `movielens_id` are non-null and strictly unique across all `85,600` rows; `movielens_id` is monotonically increasing.
- **Temporal Bounds**: Every release `year` lies within `[1870, 2030]`.
- **Non-Destructive Precedence**: Existing `cmu` plot summaries are never overwritten during Wikipedia enrichment.
- **Provenance Completeness**: Every `wikipedia` row enforces non-empty `wikipedia_url`, `plot_retrieved_at`, `plot_license == "CC-BY-SA-4.0"`, and positive `wikipedia_page_id` / `wikipedia_rev_id`.
- **Markup Hygiene**: `<ref>` tags, HTML comments, `[[File:...]]`, and standard templates/wikilinks are stripped; plots must satisfy `>= 120` chars and `>= 25` words.

### Known Biases & Limitations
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
