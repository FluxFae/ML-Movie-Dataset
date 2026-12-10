"""Train DistilRoBERTa sentiment classifier on ACL-IMDB, export ONNX INT8, and gate CT-AI."""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from ml_movie_data.sentiment.ctai_eval import (
    ADVERSARIAL_CASES,
    build_adversarial_cases,
    build_directional_pairs,
    build_invariance_pairs,
    compute_classification_metrics,
    run_ctai_behavioral_suite,
)
from ml_movie_data.sentiment.data import load_aclimdb_split, stratified_train_val_split
from ml_movie_data.sentiment.inference import OnnxSentimentPredictor

DEFAULT_MODEL_NAME = "distilroberta-base"
DEFAULT_EPOCHS = 3
DEFAULT_BATCH_SIZE = 32
DEFAULT_EVAL_BATCH_SIZE = 64
DEFAULT_MAX_LENGTH = 256
DEFAULT_LR = 2e-5
DEFAULT_VAL_RATIO = 0.1
DEFAULT_RANDOM_STATE = 42

# The label map is part of the exported contract: a downloaded ONNX is useless until a
# consumer can tell which logit means what. Declared once, used to build the model and
# written into the exported ``config.json``.
ID2LABEL = {0: "NEGATIVE", 1: "POSITIVE"}
LABEL2ID = {"NEGATIVE": 0, "POSITIVE": 1}
EXPORT_ARCHITECTURE = "RobertaForSequenceClassification"
MAX_QUANTIZATION_DROP = 0.015
# A baseline must be beaten by a margin a reviewer would accept as a real difference,
# not by a rounding-level win that a single extra epoch of luck could manufacture.
MIN_BASELINE_F1_MARGIN = 0.01
MIN_BASELINE_ACCURACY_MARGIN = 0.01
# Rates measured over a handful of hand-written cases are anecdotes, not gates.
GENERATED_INVARIANCE_COUNT = 300
GENERATED_DIRECTIONAL_COUNT = 60
GENERATED_ADVERSARIAL_COUNT = 40


def check_baseline_beat_gate(
    onnx_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any],
    *,
    min_margin: float = MIN_BASELINE_F1_MARGIN,
    min_accuracy_margin: float = MIN_BASELINE_ACCURACY_MARGIN,
) -> dict[str, Any]:
    """Require the INT8 transformer to beat TF-IDF by a real margin on both F1 and accuracy."""
    onnx_f1 = float(onnx_metrics["f1"])
    onnx_accuracy = float(onnx_metrics["accuracy"])
    baseline_f1 = float(baseline_metrics["f1"])
    baseline_accuracy = float(baseline_metrics["accuracy"])

    f1_margin = round(onnx_f1 - baseline_f1, 6)
    accuracy_margin = round(onnx_accuracy - baseline_accuracy, 6)

    return {
        "passed": bool(f1_margin >= min_margin and accuracy_margin >= min_accuracy_margin),
        "min_margin": min_margin,
        "min_accuracy_margin": min_accuracy_margin,
        "onnx_int8_f1": onnx_f1,
        "baseline_f1": baseline_f1,
        "f1_margin": f1_margin,
        "onnx_int8_accuracy": onnx_accuracy,
        "baseline_accuracy": baseline_accuracy,
        "accuracy_margin": accuracy_margin,
    }


class _TextLabelDataset(Dataset[tuple[str, int]]):
    def __init__(self, texts: list[str], labels: list[int]) -> None:
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[str, int]:
        return self.texts[idx], self.labels[idx]


def train_and_eval_tfidf_baseline(
    train_texts: list[str],
    train_labels: list[int],
    test_texts: list[str],
    test_labels: list[int],
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """Train TF-IDF + LogisticRegression baseline on ACL-IMDB train and score 25k test."""
    t0 = time.perf_counter()
    vectorizer = TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform(train_texts)
    x_test = vectorizer.transform(test_texts)

    clf = LogisticRegression(max_iter=1000, C=2.0, random_state=random_state)
    clf.fit(x_train, train_labels)
    preds = [int(p) for p in clf.predict(x_test).tolist()]
    elapsed = round(time.perf_counter() - t0, 2)

    metrics = compute_classification_metrics(test_labels, preds)
    return {
        "model_name": "TF-IDF + LogisticRegression",
        "elapsed_seconds": elapsed,
        **metrics,
    }


def _evaluate_pytorch_model(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    labels: list[int],
    device: torch.device,
    *,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> tuple[dict[str, Any], list[int]]:
    model.eval()
    preds: list[int] = []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            encoded = tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            if device.type == "cuda":
                dtype = torch.bfloat16 if use_bf16 else torch.float16
                with torch.amp.autocast("cuda", dtype=dtype):
                    logits = model(**encoded).logits
            else:
                logits = model(**encoded).logits
            batch_preds = torch.argmax(logits, dim=-1).cpu().tolist()
            preds.extend(int(p) for p in batch_preds)

    return compute_classification_metrics(labels, preds), preds


def fine_tune_transformer(
    train_texts: list[str],
    train_labels: list[int],
    val_texts: list[str],
    val_labels: list[int],
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
    learning_rate: float = DEFAULT_LR,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[torch.nn.Module, Any, dict[str, Any]]:
    """Fine-tune transformer classifier on RTX 5070 (or CPU fallback), keeping best val F1."""
    torch.manual_seed(random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_state)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(ID2LABEL), id2label=dict(ID2LABEL), label2id=dict(LABEL2ID)
    )
    model.to(device)

    def _collate(batch: list[tuple[str, int]]) -> dict[str, torch.Tensor]:
        batch_texts = [item[0] for item in batch]
        batch_labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = batch_labels
        return encoded

    train_loader = DataLoader(
        _TextLabelDataset(train_texts, train_labels),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16_scaler = device.type == "cuda" and not use_bf16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)

    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    epoch_history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            batch_on_device = {k: v.to(device) for k, v in batch.items()}
            if device.type == "cuda":
                amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    outputs = model(**batch_on_device)
                    loss = outputs.loss
                if use_fp16_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            else:
                outputs = model(**batch_on_device)
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()
            running_loss += float(loss.detach().cpu())

        val_metrics, _ = _evaluate_pytorch_model(
            model,
            tokenizer,
            val_texts,
            val_labels,
            device,
            batch_size=eval_batch_size,
            max_length=max_length,
        )
        avg_loss = round(running_loss / max(1, len(train_loader)), 4)
        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": avg_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_f1": val_metrics["f1"],
            }
        )
        if val_metrics["f1"] >= best_val_f1:
            best_val_f1 = float(val_metrics["f1"])
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    train_info = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "precision": "bf16" if use_bf16 else ("fp16" if use_fp16_scaler else "fp32"),
        "epochs": epochs,
        "best_val_f1": best_val_f1,
        "train_seconds": round(time.perf_counter() - t0, 2),
        "history": epoch_history,
    }
    return model, tokenizer, train_info


def write_export_config(
    config: Any, onnx_dir: Path, *, architecture: str = EXPORT_ARCHITECTURE
) -> Path:
    """Write the ``config.json`` that makes the exported ONNX self-describing.

    ``transformers`` names a two-label head ``LABEL_0``/``LABEL_1`` unless told otherwise,
    which leaves a downloaded graph ambiguous about which logit is which. The exported
    config therefore always carries ``ID2LABEL``/``LABEL2ID`` and the architecture of the
    graph, never the defaults inherited from the checkpoint.
    """
    config.id2label = dict(ID2LABEL)
    config.label2id = dict(LABEL2ID)
    config.num_labels = len(ID2LABEL)
    config.architectures = [architecture]
    path = Path(onnx_dir) / "config.json"
    config.save_pretrained(str(onnx_dir))
    return path


def export_to_onnx_int8(
    model: torch.nn.Module,
    tokenizer: Any,
    out_dir: Path,
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> dict[str, Any]:
    """Export fine-tuned PyTorch classifier to ONNX FP32 and dynamically quantized INT8."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    onnx_dir = out_dir / "onnx_int8"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = onnx_dir / "model_fp32.onnx"
    int8_path = onnx_dir / "model_int8.onnx"

    cpu_model = model.to("cpu").eval()
    sample = tokenizer(
        "This movie was wonderfully paced and deeply engaging.",
        padding="max_length",
        truncation=True,
        max_length=min(16, max_length),
        return_tensors="pt",
    )

    input_names = ["input_ids", "attention_mask"]
    inputs_tuple: tuple[torch.Tensor, ...] = (sample["input_ids"], sample["attention_mask"])
    dynamic_axes: dict[str, dict[int, str]] = {
        "input_ids": {0: "batch_size", 1: "sequence"},
        "attention_mask": {0: "batch_size", 1: "sequence"},
        "logits": {0: "batch_size"},
    }
    if "token_type_ids" in sample:
        input_names.append("token_type_ids")
        inputs_tuple = (*inputs_tuple, sample["token_type_ids"])
        dynamic_axes["token_type_ids"] = {0: "batch_size", 1: "sequence"}

    export_kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": ["logits"],
        "dynamic_axes": dynamic_axes,
        "opset_version": 14,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(cpu_model, inputs_tuple, str(fp32_path), **export_kwargs)

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
    )
    tokenizer.save_pretrained(str(onnx_dir))
    write_export_config(cpu_model.config, onnx_dir, architecture=type(cpu_model).__name__)

    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    reduction = ((fp32_mb - int8_mb) / fp32_mb) * 100.0 if fp32_mb > 0 else 0.0

    # Remove intermediate FP32 weights after measuring to keep artifact directory lean.
    fp32_path.unlink(missing_ok=True)
    data_sidecar = onnx_dir / "model_fp32.onnx.data"
    if data_sidecar.exists():
        data_sidecar.unlink(missing_ok=True)

    return {
        "onnx_dir": str(onnx_dir),
        "int8_model_path": str(int8_path),
        "fp32_size_mb": round(fp32_mb, 2),
        "int8_size_mb": round(int8_mb, 2),
        "size_reduction_pct": round(reduction, 2),
    }


def _benchmark_onnx_cpu(
    predictor: OnnxSentimentPredictor,
    test_texts: list[str],
    test_labels: list[int],
    *,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
) -> tuple[dict[str, Any], dict[str, float]]:
    t_batch_start = time.perf_counter()
    preds = predictor.predict_batch(test_texts, batch_size=eval_batch_size)
    batch_seconds = time.perf_counter() - t_batch_start
    y_pred = [int(p["label_id"]) for p in preds]
    metrics = compute_classification_metrics(test_labels, y_pred)

    # Single-review latency sample simulating real HF Space HTTP requests
    sample_texts = test_texts[: min(50, len(test_texts))]
    latencies = [float(predictor.predict_one(txt)["latency_ms"]) for txt in sample_texts]
    latency_stats = {
        "cpu_eval_seconds": round(batch_seconds, 2),
        "cpu_reviews_per_sec": round(len(test_texts) / max(1e-6, batch_seconds), 1),
        "single_review_mean_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "single_review_p50_ms": round(float(np.median(latencies)), 2) if latencies else 0.0,
    }
    return metrics, latency_stats


def run_sentiment_pipeline(
    data_dir: Path,
    out_dir: Path,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
    learning_rate: float = DEFAULT_LR,
    val_ratio: float = DEFAULT_VAL_RATIO,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """Run full ACL-IMDB training, ONNX INT8 export, 25k evaluation, and CT-AI gating."""
    out_dir.mkdir(parents=True, exist_ok=True)
    full_train_texts, full_train_labels = load_aclimdb_split(
        data_dir / "train", max_samples=max_train_samples
    )
    test_texts, test_labels = load_aclimdb_split(data_dir / "test", max_samples=max_test_samples)

    train_texts, train_labels, val_texts, val_labels = stratified_train_val_split(
        full_train_texts,
        full_train_labels,
        val_ratio=val_ratio,
        random_state=random_state,
    )

    baseline_metrics = train_and_eval_tfidf_baseline(
        full_train_texts,
        full_train_labels,
        test_texts,
        test_labels,
        random_state=random_state,
    )

    model, tokenizer, train_info = fine_tune_transformer(
        train_texts,
        train_labels,
        val_texts,
        val_labels,
        model_name=model_name,
        epochs=epochs,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        max_length=max_length,
        learning_rate=learning_rate,
        random_state=random_state,
    )

    device = next(model.parameters()).device
    pytorch_test_metrics, _ = _evaluate_pytorch_model(
        model,
        tokenizer,
        test_texts,
        test_labels,
        device,
        batch_size=eval_batch_size,
        max_length=max_length,
    )

    export_info = export_to_onnx_int8(model, tokenizer, out_dir, max_length=max_length)
    predictor = OnnxSentimentPredictor(Path(export_info["onnx_dir"]), max_length=max_length)

    onnx_test_metrics, cpu_latency = _benchmark_onnx_cpu(
        predictor,
        test_texts,
        test_labels,
        eval_batch_size=eval_batch_size,
    )
    behavioral_suite = run_ctai_behavioral_suite(
        lambda batch: predictor.predict_batch(batch, batch_size=32),
        invariance_pairs=build_invariance_pairs(
            test_texts, count=GENERATED_INVARIANCE_COUNT, random_state=random_state
        ),
        directional_pairs=build_directional_pairs(count=GENERATED_DIRECTIONAL_COUNT),
        adversarial_cases=ADVERSARIAL_CASES
        + build_adversarial_cases(
            test_texts,
            test_labels,
            count=GENERATED_ADVERSARIAL_COUNT,
            random_state=random_state,
        ),
        batch_size=eval_batch_size,
    )

    f1_delta = round(abs(float(onnx_test_metrics["f1"]) - float(pytorch_test_metrics["f1"])), 6)
    acc_delta = round(
        abs(float(onnx_test_metrics["accuracy"]) - float(pytorch_test_metrics["accuracy"])), 6
    )

    baseline_beat_gate = check_baseline_beat_gate(onnx_test_metrics, baseline_metrics)
    parity_passed = bool(f1_delta <= MAX_QUANTIZATION_DROP and acc_delta <= MAX_QUANTIZATION_DROP)

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "name": "aclImdb",
            "train_total": len(full_train_texts),
            "train_split": len(train_texts),
            "val_split": len(val_texts),
            "test_total": len(test_texts),
        },
        "training": {
            "base_model": model_name,
            "max_length": max_length,
            **train_info,
        },
        "export": export_info,
        "cpu_latency": cpu_latency,
        "models": {
            "tfidf_baseline": baseline_metrics,
            "pytorch_finetuned": pytorch_test_metrics,
            "onnx_int8": onnx_test_metrics,
        },
        "ct_ai_gates": {
            "baseline_beat_gate": baseline_beat_gate,
            "quantization_parity_gate": {
                "passed": parity_passed,
                "max_allowed_drop": MAX_QUANTIZATION_DROP,
                "f1_abs_delta": f1_delta,
                "accuracy_abs_delta": acc_delta,
            },
            "ctai_behavioral_gate": behavioral_suite,
        },
    }

    metrics_path = out_dir / "sentiment_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def recompute_metric_gates(payload: dict[str, Any]) -> dict[str, Any]:
    """Recompute the quantitative CT-AI gates from an existing metrics payload."""
    models = payload["models"]
    onnx_metrics = models["onnx_int8"]
    pytorch_metrics = models["pytorch_finetuned"]
    baseline_metrics = models["tfidf_baseline"]

    f1_delta = round(abs(float(onnx_metrics["f1"]) - float(pytorch_metrics["f1"])), 6)
    acc_delta = round(abs(float(onnx_metrics["accuracy"]) - float(pytorch_metrics["accuracy"])), 6)

    return {
        "baseline_beat_gate": check_baseline_beat_gate(onnx_metrics, baseline_metrics),
        "quantization_parity_gate": {
            "passed": bool(
                f1_delta <= MAX_QUANTIZATION_DROP and acc_delta <= MAX_QUANTIZATION_DROP
            ),
            "max_allowed_drop": MAX_QUANTIZATION_DROP,
            "f1_abs_delta": f1_delta,
            "accuracy_abs_delta": acc_delta,
        },
    }


def summarize_gates(gates: dict[str, Any]) -> str:
    """Render gate results as an ASCII-safe compact report suitable for any console."""
    lines: list[str] = []
    for gate_name in ("baseline_beat_gate", "quantization_parity_gate"):
        gate = gates.get(gate_name)
        if not isinstance(gate, dict):
            continue
        status = "PASS" if gate.get("passed") else "FAIL"
        lines.append(f"{gate_name}: {status}")

    behavioral = gates.get("ctai_behavioral_gate")
    if isinstance(behavioral, dict):
        status = "PASS" if behavioral.get("passed") else "FAIL"
        lines.append(f"ctai_behavioral_gate: {status}")
        for suite_name in ("invariance", "directional", "adversarial"):
            suite = behavioral.get(suite_name)
            if isinstance(suite, dict):
                lines.append(
                    f"  {suite_name}: {suite.get('passed_count')}/{suite.get('total')} "
                    f"(rate {suite.get('pass_rate')}, threshold {suite.get('threshold')})"
                )
        overall = behavioral.get("overall_passed")
        total = behavioral.get("overall_total")
        if overall is not None and total is not None:
            lines.append(f"  overall: {overall}/{total}")
        failures = behavioral.get("failures") or []
        lines.append(f"  failures: {len(failures)}")

    return "\n".join(lines)


def run_gates_only(
    out_dir: Path,
    data_dir: Path,
    *,
    max_test_samples: int | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
) -> dict[str, Any]:
    """Re-run every CT-AI gate against the exported ONNX model, without retraining."""
    metrics_path = out_dir / "sentiment_metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Missing metrics file: {metrics_path}")

    payload: dict[str, Any] = json.loads(metrics_path.read_text(encoding="utf-8"))
    onnx_dir = Path(payload["export"]["onnx_dir"])
    max_length = int(payload["training"]["max_length"])
    predictor = OnnxSentimentPredictor(onnx_dir, max_length=max_length)

    test_texts, test_labels = load_aclimdb_split(data_dir / "test", max_samples=max_test_samples)

    behavioral_suite = run_ctai_behavioral_suite(
        lambda batch: predictor.predict_batch(batch, batch_size=32),
        invariance_pairs=build_invariance_pairs(
            test_texts, count=GENERATED_INVARIANCE_COUNT, random_state=random_state
        ),
        directional_pairs=build_directional_pairs(count=GENERATED_DIRECTIONAL_COUNT),
        adversarial_cases=ADVERSARIAL_CASES
        + build_adversarial_cases(
            test_texts,
            test_labels,
            count=GENERATED_ADVERSARIAL_COUNT,
            random_state=random_state,
        ),
        batch_size=eval_batch_size,
    )

    payload["ct_ai_gates"] = {
        **recompute_metric_gates(payload),
        "ctai_behavioral_gate": behavioral_suite,
    }
    payload["gates_recomputed_at"] = datetime.now(UTC).isoformat()
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    """CLI entry point for ACL-IMDB sentiment fine-tuning and ONNX INT8 export."""
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilRoBERTa on aclImdb, export ONNX INT8, and run CT-AI gates."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/aclImdb"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/sentiment"))
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument(
        "--gates-only",
        action="store_true",
        help="Skip training: re-run every CT-AI gate against the exported ONNX model in --out-dir.",
    )
    args = parser.parse_args()

    if args.gates_only:
        gates_payload = run_gates_only(
            args.out_dir,
            args.data_dir,
            max_test_samples=args.max_test_samples if args.max_test_samples > 0 else None,
            random_state=args.random_state,
            eval_batch_size=args.eval_batch_size,
        )
        print(summarize_gates(gates_payload["ct_ai_gates"]))
        return

    payload = run_sentiment_pipeline(
        args.data_dir,
        args.out_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        max_length=args.max_length,
        learning_rate=args.lr,
        val_ratio=args.val_ratio,
        max_train_samples=args.max_train_samples if args.max_train_samples > 0 else None,
        max_test_samples=args.max_test_samples if args.max_test_samples > 0 else None,
        random_state=args.random_state,
    )
    print(json.dumps(payload, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
