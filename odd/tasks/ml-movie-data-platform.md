# Feature: ml-movie-data-platform

- **Status**: in_progress
- **Branch**: feat/ml-movie-data-platform
- **Project**: prj-ml-movie-data

## Specs

- **S1**: Portfolio MLOps repository (`prj-ml-movie-data`) built with Python/`uv`, CI/CD GitHub Actions, reproducible pipelines, and Hugging Face dataset/model publishing. TMDB is strictly presentation-layer via `tmdb_id` and is never used for model training or RAG corpus indexing.
- **S2**: Master Catalog unifying `ml-latest` (`movies.csv`, `links.csv`), `ml_belief_2024_data_release_2` (`movies.csv`), and `MovieSummaries` (`movie.metadata.tsv`, `plot_summaries.txt`) on canonical `tmdb_id` / `movielens_id`, extended with Wikipedia CC-BY-SA modern plot enrichment (2013–2026) and a Hugging Face Data Card.
- **S3**: MovieLens Recommender with temporal per-user split, popularity baseline, and Collaborative Filtering latent vectors, exporting Top-K recommendations, `Collaborative Latent Vector` similarity scores, and `recommender_metrics.json` (`Precision@K`, `Recall@K`, `NDCG@K`, TP/FP/FN for `K=3,5,10,20`) for Neon.
- **S4**: ACL-IMDB Sentiment Analysis (50k reviews: 25k train / 25k test) fine-tuned locally on RTX 5070 (`DeBERTa-v3-small` / `DistilRoBERTa` exported to ONNX INT8 for HF Space CPU Free, plus Unsloth QLoRA benchmark), exporting `sentiment_metrics.json` (Precision, Recall, F1, Accuracy, 25k confusion matrix).
- **S5**: Plot RAG pipeline using `google/embeddinggemma-2` (local batch indexing to Neon `pgvector`, 100% parity with `@cf/google/embeddinggemma-2` on Cloudflare Workers AI + Gemma 4 API) with vector retrieval chunk transparency (`tmdb_id`, cosine similarity).
- **S6**: ISTQB CT-AI v2 quality gates across pipelines: data quality & schema validation, temporal leakage prevention, baseline beat gate, metamorphic & adversarial sentiment tests, RAG retrieval/groundedness eval, and Data/Model Cards.

## Tasks

- [x] `T1` | Specs: `S1` | Route: inline (single bootstrap unit) | Commit: `9d6a3d8` — Bootstrap git repo, `.gitignore`, `pyproject.toml` (`uv`), package skeleton, `README.md`, and smoke test.
- [x] `T2` | Specs: `S2`, `S6` | Route: inline (single catalog unit) | Commit: `f10ab0a` — Build and test Master Catalog join pipeline (`ml-latest` + `ml_belief_2024` + `MovieSummaries`) with CT-AI data-quality tests and run on full local datasets.
- [x] `T3` | Specs: `S2`, `S6` | Route: inline | Commit: `5864c13` — Build and test Wikipedia CC-BY-SA modern plot enrichment (2013–2026) with caching, attribution, and Data Card.
- [ ] `T4` | Specs: `S3`, `S6` | Route: inline | Commit: pending — Build and test Recommender pipeline (temporal split, baseline + collaborative filtering, UI metrics JSON, CT-AI leakage & baseline gates).
- [ ] `T5` | Specs: `S4`, `S6` | Route: inline | Commit: pending — Build and test Sentiment pipeline (ACL-IMDB fine-tuning, ONNX INT8 export, Unsloth QLoRA benchmark, CT-AI metamorphic/adversarial tests, HF Space FastAPI app).
- [ ] `T6` | Specs: `S5`, `S6` | Route: inline | Commit: pending — Build and test Plot RAG pipeline (chunking, EmbeddingGemma 2 batch embeddings, Neon `pgvector` schema/loader, retrieval eval harness).
- [ ] `T7` | Specs: `S1`, `S6` | Route: inline | Commit: pending — Add GitHub Actions CI/CD workflow, Model Cards, and Hugging Face Hub publishing scripts.

## Log

- **L1**: "Hola, antes aun de escribir una sola linea de codigo, quiero explicarte el proyecto para que discutamos y tomemos decisiones juntos. Mi proyecto es un sitio web de pelis (API TMDB), esta en un worker de cloudflare ya desplegado. No es otro de tantas replicas de Netflix, es un proyecto de porfolio donde demuestro CI/CD con actions scripts y automatizaciones, que es lo resalta? Demostrar el utilizo de ML , SLM y RAG como MLOps. Un ML como recomendador, un ML como sentimiento y uno SLM con RAG. Aqui encontraras la carpeta data donde he metido todos los dataset que he encontrado tambien la carpeta provisional note_delete_after, donde ves unas capturas del site , un pdf (no se si puedes leerlo) y un file txt con el link de la informacion del pdf como document en mi drive. Quiero que te des una idea de mi vision de proyecto y luego definimos stack, framework, modelos y demas (estudie hace unos meses para la certificacion ISTQB CT-AI ver2.) Quiero demostrar parte de lo aprendido. Tambien muy importante controla que puedes escribir en engram y tienes todo de gentle-ai."
- **L2**: Engram configured independently for `prj-ml-movie-data` via `engram init prj-ml-movie-data` (`.engram/config.json`); never merge or mix with `prj-ml-movie`.
- **L3**: Stack & free-tier hosting decided: Python + `uv` + `pytest` + `ruff`; Neon `pgvector` for RAG vectors & precomputed recommender tables; HF Space CPU Free (FastAPI + ONNX INT8) for sentiment; Cloudflare Workers AI (`@cf/google/embeddinggemma-2`) + Gemma 4 API for RAG query embeddings & generation; local RTX 5070 8GB + Unsloth for training and QLoRA benchmark.
- **L4**: User approved enriching modern plots via Wikipedia CC-BY-SA and starting ODD ("podemos enriquecer tramas modernas, ya teniendo todos los datos, arrancamos.").
- **L5**: T1 (`9d6a3d8`) and T2 (`f10ab0a`) completed & verified (`pytest`: 6 passed, `ruff`: clean). Full catalog build (`artifacts/catalog/catalog_join_report.json`): 85,600 unique `tmdb_id` movies (`exact_year_matches`: 22,790, `year_plus_minus_1_matches`: 1,858, `with_plot_summary_count`: 17,473, `missing_plot_2013_plus_count`: 28,447, `belief2024_without_tmdb_count`: 18,602).
- **L6**: User selected Top-N strategy ("vale vamos por el Top N") for T3. Implemented `enrich_wikipedia.py` using Wikidata SPARQL (`P345`/`P4947`) + MediaWiki Action API + incremental JSONL cache + `docs/DATASET_CARD.md`. T3 (`5864c13`) verified (`pytest`: 12 passed, `ruff`: clean). Top 3,000 modern run (`artifacts/catalog/wikipedia_enrichment_report.json`): `found`: 2,825 (94.17%: 2,816 `wikidata_imdb`, 8 `wikidata_tmdb`, 1 `mediawiki_search`), `no_plot_section`: 114, `no_wikipedia_page`: 61, `error`: 0; total catalog plots rose 17,473 -> 20,298 (`modern_plots`: 59 -> 2,884 / 28,506). Spot check flagged 5/2,825 rows with minor upstream Wikipedia editor unclosed brackets/templates, documented in Data Card.
