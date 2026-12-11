"""Offline unit, CT-AI behavioral, and FastAPI service tests for sentiment pipeline."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from ml_movie_data.sentiment.app import create_app
from ml_movie_data.sentiment.ctai_eval import (
    METAMORPHIC_INVARIANCE_PAIRS,
    build_adversarial_cases,
    build_directional_pairs,
    build_invariance_pairs,
    compute_classification_metrics,
    run_ctai_behavioral_suite,
)
from ml_movie_data.sentiment.data import (
    clean_review_text,
    load_aclimdb_split,
    stratified_train_val_split,
)
from ml_movie_data.sentiment.train_sentiment import (
    check_baseline_beat_gate,
    recompute_metric_gates,
    summarize_gates,
    train_and_eval_tfidf_baseline,
    write_export_config,
)


def test_clean_review_text_and_aclimdb_loader(tmp_path: Path) -> None:
    assert (
        clean_review_text("Great film!<br /><br />Loved   every   minute.")
        == "Great film! Loved every minute."
    )
    assert clean_review_text("") == ""

    split_dir = tmp_path / "train"
    (split_dir / "neg").mkdir(parents=True)
    (split_dir / "pos").mkdir(parents=True)

    for idx in range(5):
        (split_dir / "neg" / f"{idx}_1.txt").write_text(
            f"Terrible boring movie #{idx}<br />Awful.", encoding="utf-8"
        )
        (split_dir / "pos" / f"{idx}_10.txt").write_text(
            f"Brilliant masterpiece #{idx}<br />Loved it!", encoding="utf-8"
        )

    texts, labels = load_aclimdb_split(split_dir)
    assert len(texts) == 10
    assert labels == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    assert "<br" not in texts[0]

    x_tr, y_tr, x_val, y_val = stratified_train_val_split(
        texts, labels, val_ratio=0.2, random_state=42
    )
    assert len(x_tr) == 8 and len(x_val) == 2
    assert sum(y_tr) == 4 and sum(y_val) == 1


def test_compute_classification_metrics_confusion_matrix() -> None:
    y_true = [1, 1, 1, 0, 0, 0]
    y_pred = [1, 1, 0, 1, 0, 0]
    # tp=2, fn=1, fp=1, tn=2 -> acc=4/6, prec=2/3, rec=2/3, f1=2/3
    metrics = compute_classification_metrics(y_true, y_pred)
    assert metrics["samples"] == 6
    assert metrics["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert metrics["accuracy"] == pytest.approx(4 / 6, abs=1e-6)
    assert metrics["precision"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["recall"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["f1"] == pytest.approx(2 / 3, abs=1e-6)


def test_tfidf_baseline_on_synthetic_reviews() -> None:
    train_texts = [
        "Brilliant acting, moving story, unforgettable masterpiece.",
        "Loved this movie, wonderful direction and charming comedy.",
        "Extraordinary thriller, superb pacing and deeply engaging.",
        "Genuinely entertaining and worth watching again.",
        "Terrible acting, boring story, complete waste of time.",
        "Hated this movie, awful direction and unwatchable script.",
        "Dull, lifeless dialogue and painful pacing throughout.",
        "Unoriginal, forgettable disaster from start to finish.",
    ] * 4
    train_labels = [1, 1, 1, 1, 0, 0, 0, 0] * 4

    test_texts = [
        "Wonderful acting and deeply moving masterpiece.",
        "Superb direction, genuinely entertaining film.",
        "Awful acting and terrible waste of time.",
        "Painful, dull, and completely unwatchable movie.",
    ]
    test_labels = [1, 1, 0, 0]

    metrics = train_and_eval_tfidf_baseline(train_texts, train_labels, test_texts, test_labels)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["confusion_matrix"]["tp"] == 2
    assert metrics["confusion_matrix"]["tn"] == 2


def _rule_based_predictor(texts: list[str]) -> list[dict[str, Any]]:
    neg_cues = (
        "hated",
        "terrible",
        "boring",
        "not moving",
        "do not recommend",
        "wastes your time",
        "waste of",
        "disaster",
        "awful",
        "tedious",
        "unwatchable",
        "not worth",
        "dull",
        "painfully",
        "stiff",
        "terible",
        "boreing",
        "awfull",
    )
    results: list[dict[str, Any]] = []
    for raw in texts:
        low = clean_review_text(raw).lower()
        is_neg = any(cue in low for cue in neg_cues)
        label_id = 0 if is_neg else 1
        results.append(
            {
                "label": "positive" if label_id == 1 else "negative",
                "label_id": label_id,
                "confidence": 0.95,
                "probabilities": {"negative": 0.95, "positive": 0.05}
                if label_id == 0
                else {"negative": 0.05, "positive": 0.95},
            }
        )
    return results


def test_ctai_behavioral_suite_metamorphic_and_adversarial() -> None:
    report = run_ctai_behavioral_suite(_rule_based_predictor)
    assert report["passed"] is True
    assert report["invariance"]["pass_rate"] == 1.0
    assert report["directional"]["pass_rate"] == 1.0
    assert report["adversarial"]["pass_rate"] == 1.0
    assert report["failures"] == []

    # Inverted predictor must fail directional and adversarial gates
    def broken_predictor(texts: list[str]) -> list[dict[str, Any]]:
        preds = _rule_based_predictor(texts)
        for item in preds:
            item["label_id"] = 1 - int(item["label_id"])
            item["label"] = "positive" if item["label_id"] == 1 else "negative"
        return preds

    broken_report = run_ctai_behavioral_suite(broken_predictor)
    assert broken_report["passed"] is False
    assert broken_report["directional"]["pass_rate"] == 0.0


class _FakePredictor:
    def predict_one(self, text: str) -> dict[str, Any]:
        return {**_rule_based_predictor([text])[0], "latency_ms": 1.5}

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        return _rule_based_predictor(texts)


def test_fastapi_endpoints_predict_batch_health_and_metrics(tmp_path: Path) -> None:
    metrics_file = tmp_path / "sentiment_metrics.json"
    metrics_file.write_text(
        json.dumps({"models": {"onnx_int8": {"f1": 0.92, "accuracy": 0.92}}}),
        encoding="utf-8",
    )
    app = create_app(predictor=_FakePredictor(), metrics_path=metrics_file)

    async def _exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health_res = await client.get("/health")
            assert health_res.status_code == 200
            assert health_res.json()["model_loaded"] is True

            metrics_res = await client.get("/metrics")
            assert metrics_res.status_code == 200
            assert metrics_res.json()["models"]["onnx_int8"]["f1"] == 0.92

            pred_res = await client.post("/predict", json={"text": "Loved this brilliant movie!"})
            assert pred_res.status_code == 200
            assert pred_res.json()["label"] == "positive"
            assert pred_res.json()["latency_ms"] == 1.5

            batch_res = await client.post(
                "/predict/batch",
                json={"texts": ["Loved it!", "Hated it, terrible waste of time."]},
            )
            assert batch_res.status_code == 200
            assert batch_res.json()["count"] == 2
            assert [p["label"] for p in batch_res.json()["predictions"]] == [
                "positive",
                "negative",
            ]

            # Validation boundaries
            empty_res = await client.post("/predict", json={"text": "   "})
            assert empty_res.status_code == 422
            too_many_res = await client.post("/predict/batch", json={"texts": ["ok"] * 33})
            assert too_many_res.status_code == 422

    asyncio.run(_exercise())


def test_build_invariance_pairs_is_deterministic_and_label_preserving() -> None:
    reviews = [
        "An extraordinary achievement with heartfelt performances and stunning pacing.",
        "The story dragged endlessly, and the dialogue felt stiff and lifeless.",
        "A remarkably tense thriller that keeps you guessing until the final frame.",
        "Honestly one of the dullest, most forgettable films I have ever sat through.",
    ]

    first = build_invariance_pairs(reviews, count=8, random_state=42)
    second = build_invariance_pairs(reviews, count=8, random_state=42)

    assert first == second
    assert len(first) == 8
    for name, original, mutated in first:
        assert name
        assert original in reviews
        assert mutated != original
        # Mutation must not introduce sentiment-flipping negation cues of its own
        assert mutated.lower().count("not") == original.lower().count("not")

    different = build_invariance_pairs(reviews, count=8, random_state=7)
    assert [p[2] for p in different] != [p[2] for p in first]


def test_build_invariance_pairs_requires_reviews() -> None:
    with pytest.raises(ValueError):
        build_invariance_pairs([], count=4, random_state=1)


def test_build_directional_pairs_template_scale_and_orientation() -> None:
    generated = build_directional_pairs(count=60)

    assert len(generated) == 60
    names = {name for name, _, _ in generated}
    assert len(names) == 60
    for _name, positive, negative in generated:
        assert positive != negative
        assert " not " in negative.lower()
        assert " not " not in positive.lower()

    truncated = build_directional_pairs(count=7)
    assert len(truncated) == 7
    with pytest.raises(ValueError):
        build_directional_pairs(count=0)


def test_build_adversarial_cases_selects_contrast_markers_with_gold_labels() -> None:
    reviews = [
        "The cinematography looked nice, but the plot was an unbearable waste of time.",
        "A flawless film from beginning to end with no weak spots.",
        "Despite a slow opening, the ending was deeply moving and made me love it.",
        "Simple and pleasant, a lovely little movie.",
        "The acting was great, although the script fell apart in the third act.",
    ]
    labels = [0, 1, 1, 1, 0]

    cases = build_adversarial_cases(reviews, labels, count=10, random_state=42)

    assert len(cases) == 3
    assert [case[2] for case in cases] == [0, 1, 0]
    for name, text, label in cases:
        assert name.startswith("generated_contrast_")
        assert text in reviews
        assert label in (0, 1)

    with pytest.raises(ValueError):
        build_adversarial_cases(reviews, labels[:-1], count=3)


def test_ctai_behavioral_suite_uses_supplied_sets_and_chunks_batches() -> None:
    seen_batch_sizes: list[int] = []

    def tracking_predictor(texts: list[str]) -> list[dict[str, Any]]:
        seen_batch_sizes.append(len(texts))
        return _rule_based_predictor(texts)

    invariance = build_invariance_pairs(
        [
            "An extraordinary achievement with heartfelt performances and stunning pacing.",
            "The story dragged endlessly, and the dialogue felt stiff and lifeless.",
        ],
        count=6,
        random_state=42,
    )

    report = run_ctai_behavioral_suite(
        tracking_predictor,
        invariance_pairs=invariance,
        batch_size=64,
    )

    assert report["invariance"]["total"] == 6
    assert report["invariance"]["passed_count"] == 6
    assert max(seen_batch_sizes) <= 64
    assert sum(seen_batch_sizes) == 6 * 2 + 6 * 2 + 4

    # A supplied directional set with a broken pair must fail the directional gate
    broken_directional = (
        (
            "generated_broken",
            "I hated this movie, it was awful.",
            "I hated this movie, it was awful.",
        ),
    )
    broken_report = run_ctai_behavioral_suite(
        _rule_based_predictor,
        invariance_pairs=METAMORPHIC_INVARIANCE_PAIRS,
        directional_pairs=broken_directional,
    )
    assert broken_report["directional"]["pass_rate"] == 0.0
    assert broken_report["passed"] is False


def test_check_baseline_beat_gate_requires_real_margin() -> None:
    baseline = {"f1": 0.880, "accuracy": 0.885}

    below_margin = check_baseline_beat_gate(
        {"f1": 0.885, "accuracy": 0.890}, baseline, min_margin=0.01
    )
    assert below_margin["passed"] is False
    assert below_margin["min_margin"] == 0.01

    at_margin = check_baseline_beat_gate(
        {"f1": 0.890, "accuracy": 0.895}, baseline, min_margin=0.01
    )
    assert at_margin["passed"] is True

    # Accuracy gaining while F1 stalls is not a pass
    f1_stall = check_baseline_beat_gate({"f1": 0.881, "accuracy": 0.960}, baseline, min_margin=0.01)
    assert f1_stall["passed"] is False


def test_recompute_metric_gates_applies_margin_and_quantization_parity() -> None:
    payload: dict[str, Any] = {
        "models": {
            "tfidf_baseline": {"f1": 0.880, "accuracy": 0.890},
            "pytorch_finetuned": {"f1": 0.940, "accuracy": 0.940},
            "onnx_int8": {"f1": 0.935, "accuracy": 0.938},
        },
        "ct_ai_gates": {},
    }

    gates = recompute_metric_gates(payload)
    assert gates["baseline_beat_gate"]["passed"] is True
    assert gates["baseline_beat_gate"]["f1_margin"] == pytest.approx(0.055, abs=1e-6)
    assert gates["quantization_parity_gate"]["passed"] is True
    assert gates["quantization_parity_gate"]["f1_abs_delta"] == pytest.approx(0.005, abs=1e-6)

    # INT8 that loses more than the allowed drop fails parity but still beats the baseline
    payload["models"]["onnx_int8"] = {"f1": 0.900, "accuracy": 0.900}
    degraded = recompute_metric_gates(payload)
    assert degraded["quantization_parity_gate"]["passed"] is False
    assert degraded["baseline_beat_gate"]["passed"] is True

    # A transformer that only ties the baseline must fail the beat gate
    payload["models"]["onnx_int8"] = {"f1": 0.885, "accuracy": 0.895}
    payload["models"]["pytorch_finetuned"] = {"f1": 0.885, "accuracy": 0.895}
    tied = recompute_metric_gates(payload)
    assert tied["baseline_beat_gate"]["passed"] is False


def test_summarize_gates_is_ascii_safe_for_console_output() -> None:
    # Real ACL-IMDB reviews contain cp1252 characters (e.g. \x96) that crash a Windows console.
    gates: dict[str, Any] = {
        "baseline_beat_gate": {"passed": True, "f1_margin": 0.023671},
        "quantization_parity_gate": {"passed": True, "f1_abs_delta": 0.000267},
        "ctai_behavioral_gate": {
            "passed": False,
            "overall_passed": 380,
            "overall_total": 404,
            "overall_pass_rate": 0.9406,
            "invariance": {"passed_count": 286, "total": 300, "pass_rate": 0.9533},
            "directional": {"passed_count": 56, "total": 60, "pass_rate": 0.9333},
            "adversarial": {"passed_count": 38, "total": 44, "pass_rate": 0.8636},
            "failures": [{"suite": "adversarial", "text": "an en dash \x96 and an accent \xe9"}],
        },
    }

    summary = summarize_gates(gates)

    summary.encode("ascii")  # must not raise
    assert "baseline_beat_gate: PASS" in summary
    assert "ctai_behavioral_gate: FAIL" in summary
    assert "invariance: 286/300" in summary
    assert "failures: 1" in summary


def test_write_export_config_publishes_the_label_map_the_onnx_actually_emits(
    tmp_path: Path,
) -> None:
    """A downloaded ONNX is unreadable without knowing which logit means what.

    ``RobertaConfig(num_labels=2)`` names its outputs ``LABEL_0``/``LABEL_1``, which
    says nothing about this model, so the exported config must carry the real map.
    """
    from transformers import AutoConfig, RobertaConfig

    written = write_export_config(RobertaConfig(num_labels=2), tmp_path)
    payload = json.loads(written.read_text(encoding="utf-8"))

    assert written.name == "config.json"
    assert payload["id2label"] == {"0": "NEGATIVE", "1": "POSITIVE"}
    assert payload["label2id"] == {"NEGATIVE": 0, "POSITIVE": 1}
    assert payload["architectures"] == ["RobertaForSequenceClassification"]
    assert payload["model_type"] == "roberta"

    # What a consumer actually gets: ``num_labels`` is derived from ``id2label`` at load
    # time, so it is asserted through the loader instead of as a key in the file.
    assert AutoConfig.from_pretrained(str(tmp_path)).num_labels == 2


def test_export_writes_the_config_the_publish_plan_requires(tmp_path: Path) -> None:
    """The publish plan demands config.json, so the export path has to produce it.

    A full fine-tune is minutes of GPU time, which is why the label map was only ever
    tested through ``write_export_config`` in isolation. That left the coupling between
    the export and the published artifact unproved: removing the call would keep every
    test green and only break at publish time. A tiny model closes that gap for seconds.
    """
    from tokenizers import Tokenizer as RawTokenizer
    from tokenizers.models import WordLevel
    from transformers import (
        PreTrainedTokenizerFast,
        RobertaConfig,
        RobertaForSequenceClassification,
    )

    from ml_movie_data.sentiment.train_sentiment import export_to_onnx_int8

    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "this": 4,
        "movie": 5,
        "was": 6,
        "wonderfully": 7,
        "paced": 8,
        "and": 9,
        "deeply": 10,
        "engaging": 11,
        ".": 12,
    }
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=RawTokenizer(WordLevel(vocab, unk_token="[UNK]")),
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    config = RobertaConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        num_labels=2,
    )

    model = RobertaForSequenceClassification(config)
    export_to_onnx_int8(model, tokenizer, tmp_path, max_length=16)

    onnx_dir = tmp_path / "onnx_int8"
    assert (onnx_dir / "model_int8.onnx").is_file()
    assert (onnx_dir / "tokenizer.json").is_file()
    assert (onnx_dir / "tokenizer_config.json").is_file()
    # The fp32 intermediate is measured and then removed; shipping it would double the artifact.
    assert not (onnx_dir / "model_fp32.onnx").exists()

    written = json.loads((onnx_dir / "config.json").read_text(encoding="utf-8"))
    assert written["id2label"] == {"0": "NEGATIVE", "1": "POSITIVE"}
    assert written["label2id"] == {"NEGATIVE": 0, "POSITIVE": 1}
    assert written["architectures"] == ["RobertaForSequenceClassification"]

    # What matters is what a consumer reads back, not which keys survived the diff that
    # ``save_pretrained`` writes: ``num_labels`` equals RobertaConfig's default, so it is
    # omitted from the file and derived from ``id2label`` on load.
    reloaded = RobertaConfig.from_pretrained(str(onnx_dir))
    assert reloaded.num_labels == 2
    assert reloaded.id2label == {0: "NEGATIVE", 1: "POSITIVE"}
