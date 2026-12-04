"""CPU-optimized ONNX INT8 inference wrapper for movie review sentiment."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from ml_movie_data.sentiment.data import clean_review_text


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class OnnxSentimentPredictor:
    """Thread-safe CPU ONNX Runtime sentiment predictor for HF Space deployment."""

    def __init__(
        self,
        model_dir: Path,
        *,
        model_filename: str = "model_int8.onnx",
        max_length: int = 256,
    ) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / model_filename
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX sentiment model not found: {self.model_path}")

        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def predict_batch(
        self,
        texts: list[str],
        *,
        batch_size: int = 64,
        max_length: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run batched ONNX inference returning label, confidence, and class probabilities."""
        if not texts:
            return []

        effective_max_len = max_length or self.max_length
        cleaned = [clean_review_text(text) for text in texts]
        results: list[dict[str, Any]] = []

        for start in range(0, len(cleaned), batch_size):
            chunk = cleaned[start : start + batch_size]
            encoded = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=effective_max_len,
                return_tensors="np",
            )
            ort_inputs: dict[str, np.ndarray] = {
                "input_ids": encoded["input_ids"].astype(np.int64),
                "attention_mask": encoded["attention_mask"].astype(np.int64),
            }
            if "token_type_ids" in self.input_names and "token_type_ids" in encoded:
                ort_inputs["token_type_ids"] = encoded["token_type_ids"].astype(np.int64)

            logits = self.session.run(None, ort_inputs)[0]
            probs = _softmax(np.asarray(logits, dtype=np.float64))

            for row_probs in probs:
                neg_prob = float(row_probs[0])
                pos_prob = float(row_probs[1])
                label_id = 1 if pos_prob >= neg_prob else 0
                results.append(
                    {
                        "label": "positive" if label_id == 1 else "negative",
                        "label_id": label_id,
                        "confidence": round(max(neg_prob, pos_prob), 6),
                        "probabilities": {
                            "negative": round(neg_prob, 6),
                            "positive": round(pos_prob, 6),
                        },
                    }
                )

        return results

    def predict_one(self, text: str) -> dict[str, Any]:
        """Run single-review inference with wall-clock latency in milliseconds."""
        t0 = time.perf_counter()
        result = self.predict_batch([text], batch_size=1)[0]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {**result, "latency_ms": latency_ms}
