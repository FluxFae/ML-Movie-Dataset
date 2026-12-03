# ml-movie-data

MLOps training, dataset curation, and ISTQB CT-AI v2 quality-gate repository for the TMDB movie portfolio application.

## Architecture & Principles

- **Legal Training Boundary**: All models and RAG indices are trained strictly on open datasets (`ml-latest`, `ml_belief_2024_data_release_2`, `aclImdb`, `MovieSummaries`, and CC-BY-SA Wikipedia plot summaries). TMDB is used exclusively in the presentation layer via canonical `tmdb_id`.
- **Three ML/SLM/RAG Modules**:
  1. **Recommender**: Temporal per-user holdout + Collaborative Filtering latent factors exported for Neon (`Precision@K`, `Recall@K`, `NDCG@K`, TP/FP/FN).
  2. **Sentiment Analysis**: Fine-tuned binary classifier on `aclImdb` exported to ONNX INT8 (plus an Unsloth QLoRA benchmark) with full 25k test confusion matrix.
  3. **Plot RAG**: `google/embeddinggemma-2` embeddings stored in Neon `pgvector`, queried via Cloudflare Workers AI (`@cf/google/embeddinggemma-2`) and Gemma 4 API.
- **ISTQB CT-AI v2 Quality Gates**: Automated schema & temporal leakage checks, baseline superiority gates, metamorphic/adversarial sentiment tests, RAG retrieval metrics, and Data/Model Cards.

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
```
