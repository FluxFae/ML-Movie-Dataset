---
license: mit
language:
  - en
library_name: onnx
pipeline_tag: text-classification
base_model: distilroberta-base
tags:
  - onnx
  - onnxruntime
  - int8
  - quantized
  - distilroberta
  - sentiment-analysis
  - movie-reviews
pretty_name: Movie Review Sentiment — DistilRoBERTa ONNX INT8
---

# Model Card — Movie Review Sentiment (DistilRoBERTa → ONNX INT8)

Binary sentiment classification (negative / positive) for movie reviews, fine-tuned on
ACL-IMDB and exported to ONNX INT8 for CPU-only inference on Hugging Face Spaces.
Every number below is measured and reproducible; the pipeline also runs behavioral
robustness checks, not just accuracy.

- **Model artifact**: `artifacts/sentiment/onnx_int8/model_int8.onnx` (not tracked in git; rebuilt by the pipeline)
- **Published repo**: [`FluxFae/movie-review-sentiment-onnx-int8`](https://huggingface.co/FluxFae/movie-review-sentiment-onnx-int8)
- **License**: MIT — see [Provenance, licensing and attribution](#provenance-licensing-and-attribution)
- **Pipeline**: `src/ml_movie_data/sentiment/train_sentiment.py`
- **Serving**: the site that uses this model serves it from its own inference service, which bakes `model_int8.onnx` into its container. `src/ml_movie_data/sentiment/app.py` (FastAPI) + `spaces/sentiment/` is a standalone demo image that packages the same model for community use; it is not the serving path.
- **Metrics source**: `artifacts/sentiment/sentiment_metrics.json` (regenerated per run)

## Model details

| Field | Value |
| --- | --- |
| Base model | `distilroberta-base` (RoBERTa, 6 layers, ~82M params) |
| Task | Binary sequence classification (`negative`=0, `positive`=1) |
| Fine-tuning hardware | NVIDIA GeForce RTX 5070 Laptop GPU, bf16 |
| Epochs | 3 |
| Max sequence length | 256 tokens |
| Batch size | 32 train / 64 eval |
| Learning rate | 2e-5, linear warmup |
| Train / val / test | 22,500 / 2,500 / 25,000 reviews (10% stratified validation split) |
| Training wall time | 294.67 s (~5 min) |
| Best validation F1 | 0.918725 |
| Export | ONNX opset 14 + dynamic INT8 quantization |
| Model size | 313.42 MB (fp32) → 190.34 MB (INT8), −39.27% |
| Primary metric run | `random_state=42`, deterministic sorted file order |

## Evaluation — 25,000 held-out ACL-IMDB test reviews

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| TF-IDF + Logistic Regression (baseline) | 0.903680 | 0.901432 | 0.906480 | 0.903949 |
| DistilRoBERTa fine-tuned (PyTorch) | 0.927120 | 0.918220 | 0.937760 | 0.927887 |
| **DistilRoBERTa ONNX INT8 (served)** | **0.926760** | **0.916856** | **0.938640** | **0.927620** |

ONNX INT8 confusion matrix: TP 11,733 · FP 1,064 · FN 767 · TN 11,436.

The class balance of ACL-IMDB is exactly 50/50, so accuracy is not inflated by imbalance.

## Serving performance (CPU only, the HF Space Free tier)

Measured with the INT8 ONNX model on the 25,000-review test set, single-threaded CPU:

| Metric | Value |
| --- | --- |
| Throughput | 42.9 reviews/s |
| Single review, mean | 19.05 ms |
| Single review, p50 | 21.62 ms |
| Full 25k evaluation | 582.78 s |

The Space's main request path is `/predict` (one review); ~19 ms mean per review leaves
the endpoint interactive on a free CPU instance with no GPU.

## Quality gates

All gates are computed inside the pipeline and persisted in `sentiment_metrics.json`.
`--gates-only` re-runs them against an already exported ONNX model, so CI can re-verify a
released artifact without a GPU.

### 1. Baseline beat gate — requires a real margin

The served model must beat the TF-IDF baseline by **at least +0.01 on F1 and +0.01 on accuracy**.
A rounding-level win (`+0.0001`) does not pass, because it is not evidence that the transformer
learned something the linear model did not.

| Comparison | Required | Observed | Verdict |
| --- | --- | --- | --- |
| F1 margin over TF-IDF | ≥ 0.010000 | **+0.023671** | PASS |
| Accuracy margin over TF-IDF | ≥ 0.010000 | **+0.023080** | PASS |

### 2. Quantization parity gate

INT8 quantization may not cost more than 0.015 absolute on F1 or accuracy relative to the
fine-tuned PyTorch model.

| Metric | Allowed drop | Observed | Verdict |
| --- | --- | --- | --- |
| F1 | 0.015000 | 0.000267 | PASS |
| Accuracy | 0.015000 | 0.000360 | PASS |

### 3. Behavioral gate — metamorphic, directional, adversarial

Rates are measured over generated cases, not a handful of hand-written examples. The
invariance set is derived from real held-out reviews by label-preserving perturbations
(HTML `<br />` injection, alternating casing, punctuation removal, whitespace expansion,
character transposition, appended suffix); each mutation is asserted not to change the
number of negation cues. The directional set is composed from 30 positive adjectives ×
2 negation templates. The adversarial set is 4 curated hard cases plus 40 real test reviews
containing concession/contrast markers (`but`, `despite`, `however`, `although`, `though`,
`unfortunately`) evaluated against their gold label. The gate fails closed: an empty suite
scores 0.0, never a free pass.

| Suite | Cases | Passed | Rate | Threshold | Verdict |
| --- | --- | --- | --- | --- | --- |
| Metamorphic invariance | 300 | 286 | 0.9533 | ≥ 0.85 | PASS |
| Directional negation | 60 | 59 | 0.9833 | ≥ 0.85 | PASS |
| Adversarial | 44 | 38 | 0.8636 | ≥ 0.75 | PASS |
| **Overall** | **404** | **383** | **0.9480** | — | PASS |

## Known limitations

- **Casing sensitivity is the dominant weakness.** 10 of 21 total behavioral failures come from
  the alternating-casing mutation over roughly 50 sampled cases: uppercasing every other word
  can flip the prediction. Real user text rarely looks like that, but it means the model is not
  case-invariant and should not be used where casing carries signal.
- **Concession and contrast are hard.** 6 of 40 generated contrast reviews (e.g. "the acting was
  great, although the script fell apart") are misclassified, while all 4 curated adversarial
  cases pass. The model tends to weight the first strong cue in a mixed review.
- **Truncation at 256 tokens.** ACL-IMDB reviews run up to ~1,000 tokens; the tail of long
  reviews never reaches the model. Short reviews typical of a web application are far shorter,
  so that serving domain is easier than the training domain.
- **Domain shift.** Training data is IMDb long-form reviews from 2002–2011. Short, modern
  user-submitted reviews are often ironic, star-only, or contain no sentiment text at all.
  Treat the output as a signal on the text, not as a rating prediction.
- **A directional template was corrected mid-run.** The original second template
  ("I did not find the movie {adj}.") was unnatural English and produced 3 of 4 directional
  failures; it was replaced with "Honestly, the film was not {adj}." and the suite re-run.
  Directional moved 56/60 → 59/60. The template defect was in the test, not the model, and the
  change is recorded here rather than silently dropped.
- **Sarcasm, mixed languages, and emoji-only reviews are unsupported.** No language detection is
  applied; non-English text is scored as if it were English.

## Intended use

- Sentiment scoring of English movie review text supplied by your application.
- CPU-only INT8 inference: the published artifact runs on commodity hardware with no GPU.

## Out of scope

- Moderation, safety filtering, or any decision about a person.
- Predicting star ratings or user scores from review text.
- Any use where a sentiment flip is an irreversible or high-stakes action.

## Provenance, licensing and attribution

- **License of this artifact: MIT.** It covers the exported ONNX weights, the tokenizer files,
  this model card and the pipeline code that produced them. Use it, modify it, redistribute it,
  ship it in a commercial product — no permission needed.
- **Training data: ACL-IMDB only** (Maas et al., 2011): 50,000 IMDb movie reviews, released for
  **research use**. This repository does not redistribute the corpus. MIT is granted over the
  model artifacts; it cannot relicense the training corpus. If you deploy this model
  commercially, make your own assessment of the ACL-IMDB terms for the data behind the weights.
- **No TMDB content was used to train or evaluate this model.** TMDB appears in the reference
  application only as presentation-layer metadata (movie ids, titles, artwork). No TMDB review
  text, rating, image or any other TMDB-sourced material entered the training set, the
  validation split, the held-out test set, or any quality gate reported above. The `tmdb_id`
  column that links the catalog to the web app comes from the MovieLens `links` file, not from
  a TMDB export.
- **Base model**: `distilroberta-base`, released under **Apache-2.0**. The quantized weights here
  are derived from it, so that Apache-2.0 attribution travels with this artifact even though
  this model itself is offered under MIT.
- **Reviews are user-generated content** containing strong language and opinions. The model
  learns those opinions statistically and reproduces their biases; it does not represent
  the views of the maintainers.
- **No personal data** is included in the exported model beyond what is encoded in the
  public ACL-IMDB corpus.
- **Model, not dataset.** The dataset this project publishes is a separate artifact with its
  own licence: `FluxFae/ml-movie-catalog-2026` (CC-BY-SA-4.0, with MovieLens-derived columns
  flagged non-commercial). Nothing from that catalog was used to train this model.

## Reproduction

```bash
# Full pipeline: TF-IDF baseline, fine-tune, ONNX INT8 export, all quality gates (~20 min on RTX 5070)
uv run python -m ml_movie_data.sentiment.train_sentiment

# Re-run every gate against the exported ONNX model only (no GPU, ~20 s)
uv run python -m ml_movie_data.sentiment.train_sentiment --gates-only

# Tests
uv run pytest tests/test_sentiment.py -q
```
