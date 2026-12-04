"""ISTQB CT-AI v2 classification metrics, metamorphic invariance, and adversarial tests."""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Sequence
from typing import Any

PredictBatchFn = Callable[[list[str]], list[dict[str, Any]]]

METAMORPHIC_INVARIANCE_PAIRS: tuple[tuple[str, str, str], ...] = (
    (
        "whitespace_norm",
        "An extraordinary cinematic achievement with heartfelt performances and stunning pacing.",
        "  An   extraordinary cinematic   achievement with heartfelt performances and stunning "
        "pacing.  ",
    ),
    (
        "casing_variation",
        "I thoroughly enjoyed every minute of this brilliant comedy.",
        "i THOROUGHLY enjoyed EVERY minute of this brilliant comedy.",
    ),
    (
        "html_br_noise",
        "The story dragged endlessly and the dialogue felt stiff and lifeless.",
        "The story dragged endlessly<br /><br />and the dialogue felt stiff and lifeless.",
    ),
    (
        "entity_swap_positive",
        "Watching Avatar in theaters was an unforgettable, deeply moving experience.",
        "Watching Inception in theaters was an unforgettable, deeply moving experience.",
    ),
    (
        "entity_swap_negative",
        "Even though I liked the director, Matrix Resurrections was dull and painfully unfocused.",
        "Even though I liked the director, Jupiter Ascending was dull and painfully unfocused.",
    ),
    (
        "benign_punctuation",
        "A remarkably tense thriller that keeps you guessing until the final frame.",
        "A remarkably tense thriller that keeps you guessing until the final frame!!",
    ),
)

DIRECTIONAL_NEGATION_PAIRS: tuple[tuple[str, str, str], ...] = (
    (
        "love_vs_hate",
        "I loved this movie, the acting was brilliant and the story was gripping.",
        "I hated this movie, the acting was terrible and the story was boring.",
    ),
    (
        "negation_moving",
        "This film was genuinely moving, original, and completely unforgettable.",
        "This film was not moving at all, completely unoriginal, and totally forgettable.",
    ),
    (
        "negation_recommend",
        "I strongly recommend this film to anyone who appreciates great storytelling.",
        "I do not recommend this film to anyone; it completely wastes your time.",
    ),
    (
        "masterpiece_vs_disaster",
        "A triumphant masterpiece of modern cinema with superb direction.",
        "An unmitigated disaster of modern cinema with awful direction.",
    ),
    (
        "entertaining_vs_unwatchable",
        "Hilarious, charming, and thoroughly entertaining from start to finish.",
        "Tedious, charmless, and nearly unwatchable from start to finish.",
    ),
    (
        "negated_worth_watching",
        "It is definitely worth watching on the big screen.",
        "It is definitely not worth watching at all.",
    ),
)

ADVERSARIAL_CASES: tuple[tuple[str, str, int], ...] = (
    (
        "typos_positive",
        "Absolutly amazng masterpeice, brillant actng and wonderfull soundtrack!",
        1,
    ),
    (
        "typos_negative",
        "Terible boreing movi, complet wast of time and awfull script.",
        0,
    ),
    (
        "backhanded_praise_negative",
        "The cinematography looked nice, but the plot was an unbearable waste of two hours.",
        0,
    ),
    (
        "mixed_concession_positive",
        "Despite a slightly slow opening, the ending was deeply moving and made me love the film.",
        1,
    ),
)

_CONTRAST_MARKER_RE = re.compile(
    r"\b(?:but|despite|however|although|though|even though|unfortunately)\b",
    flags=re.IGNORECASE,
)

# Positive adjectives composed into negation templates: the negative side is the same
# sentence with an explicit negation, so a flip is caused by the cue and nothing else.
DIRECTIONAL_ADJECTIVES: tuple[str, ...] = (
    "brilliant",
    "moving",
    "gripping",
    "superb",
    "charming",
    "hilarious",
    "touching",
    "original",
    "entertaining",
    "remarkable",
    "engaging",
    "beautiful",
    "powerful",
    "delightful",
    "compelling",
    "heartfelt",
    "impressive",
    "unforgettable",
    "satisfying",
    "thrilling",
    "elegant",
    "poignant",
    "inventive",
    "absorbing",
    "enjoyable",
    "memorable",
    "refreshing",
    "triumphant",
    "captivating",
    "excellent",
)

DIRECTIONAL_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("The film was {adj}.", "The film was not {adj}."),
    ("Honestly, the film was {adj}.", "Honestly, the film was not {adj}."),
)


def _mutation_html_br(text: str) -> str:
    return text.replace(" ", " <br /><br /> ", 1)


def _mutation_casing(text: str) -> str:
    words = text.split(" ")
    return " ".join(word.upper() if idx % 2 else word for idx, word in enumerate(words))


def _mutation_punctuation_strip(text: str) -> str:
    return text.replace(",", "").replace(";", "").replace("!", "")


def _mutation_whitespace(text: str) -> str:
    return "   " + text.replace(" ", "   ") + "  "


def _mutation_typo(text: str) -> str:
    words = text.split(" ")
    target_idx = -1
    target_len = 0
    for idx, word in enumerate(words):
        core = word.strip(".,!?;:\"'")
        if core.lower() in {"not", "no", "never", "nor"}:
            continue
        if len(core) > target_len:
            target_idx = idx
            target_len = len(core)
    if target_idx == -1 or target_len < 4:
        return text + " (typo-free)"
    word = words[target_idx]
    chars = list(word)
    chars[0], chars[1] = chars[1], chars[0]
    words[target_idx] = "".join(chars)
    return " ".join(words)


def _mutation_suffix(text: str) -> str:
    return text + " (spoiler-free review)"


# Each mutation preserves sentiment and must never add or remove a negation cue.
INVARIANCE_MUTATIONS: tuple[tuple[str, Callable[[str], str]], ...] = (
    ("html_br", _mutation_html_br),
    ("casing", _mutation_casing),
    ("punctuation_strip", _mutation_punctuation_strip),
    ("whitespace", _mutation_whitespace),
    ("typo", _mutation_typo),
    ("suffix", _mutation_suffix),
)


def build_invariance_pairs(
    reviews: Sequence[str],
    *,
    count: int,
    random_state: int = 42,
) -> tuple[tuple[str, str, str], ...]:
    """Derive label-preserving perturbation pairs from real held-out reviews."""
    candidates = [text for text in reviews if text.strip()]
    if not candidates:
        raise ValueError("build_invariance_pairs requires at least one non-empty review")
    if count <= 0:
        raise ValueError("count must be positive")

    rng = random.Random(random_state)
    pairs: list[tuple[str, str, str]] = []
    for idx in range(count):
        original = candidates[rng.randrange(len(candidates))]
        mutation_name, mutation = INVARIANCE_MUTATIONS[rng.randrange(len(INVARIANCE_MUTATIONS))]
        mutated = mutation(original)
        if mutated == original:
            mutation_name = "whitespace"
            mutated = _mutation_whitespace(original)
        pairs.append((f"generated_{mutation_name}_{idx:03d}", original, mutated))
    return tuple(pairs)


def build_directional_pairs(
    *,
    count: int,
    adjectives: Sequence[str] = DIRECTIONAL_ADJECTIVES,
    templates: Sequence[tuple[str, str]] = DIRECTIONAL_TEMPLATES,
) -> tuple[tuple[str, str, str], ...]:
    """Compose templated negation pairs so the directional gate measures a rate, not a sample."""
    if count <= 0:
        raise ValueError("count must be positive")
    if not adjectives or not templates:
        raise ValueError("adjectives and templates must be non-empty")

    pairs: list[tuple[str, str, str]] = []
    for template_idx, (positive_template, negative_template) in enumerate(templates):
        for adjective in adjectives:
            if len(pairs) >= count:
                return tuple(pairs)
            pairs.append(
                (
                    f"generated_template_{template_idx}_{adjective}",
                    positive_template.format(adj=adjective),
                    negative_template.format(adj=adjective),
                )
            )
    return tuple(pairs)


def build_adversarial_cases(
    reviews: Sequence[str],
    labels: Sequence[int],
    *,
    count: int,
    random_state: int = 42,
) -> tuple[tuple[str, str, int], ...]:
    """Select real reviews with concession/contrast cues, keeping their gold label."""
    if len(reviews) != len(labels):
        raise ValueError("reviews and labels must have equal length")
    if count <= 0:
        raise ValueError("count must be positive")

    candidate_idx = [
        idx
        for idx, text in enumerate(reviews)
        if text.strip() and _CONTRAST_MARKER_RE.search(text)
    ]
    if len(candidate_idx) > count:
        rng = random.Random(random_state)
        candidate_idx = sorted(rng.sample(candidate_idx, count))

    return tuple(
        (f"generated_contrast_{position:03d}", reviews[idx], int(labels[idx]))
        for position, idx in enumerate(candidate_idx)
    )



def compute_classification_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    """Compute binary Accuracy, Precision, Recall, F1, and 2x2 confusion matrix."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must have equal non-zero lengths")

    tp = fp = fn = tn = 0
    for truth, pred in zip(y_true, y_pred, strict=True):
        if truth == 1 and pred == 1:
            tp += 1
        elif truth == 0 and pred == 1:
            fp += 1
        elif truth == 1 and pred == 0:
            fn += 1
        else:
            tn += 1

    total = len(y_true)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "samples": total,
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def run_ctai_behavioral_suite(
    predict_fn: PredictBatchFn,
    *,
    invariance_pairs: Sequence[tuple[str, str, str]] = METAMORPHIC_INVARIANCE_PAIRS,
    directional_pairs: Sequence[tuple[str, str, str]] = DIRECTIONAL_NEGATION_PAIRS,
    adversarial_cases: Sequence[tuple[str, str, int]] = ADVERSARIAL_CASES,
    min_invariance_rate: float = 0.85,
    min_directional_rate: float = 0.85,
    min_adversarial_rate: float = 0.75,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Run ISTQB CT-AI v2 metamorphic invariance, directional flip, and adversarial checks."""
    inv_texts = [t for _, a, b in invariance_pairs for t in (a, b)]
    dir_texts = [t for _, pos, neg in directional_pairs for t in (pos, neg)]
    adv_texts = [t for _, t, _ in adversarial_cases]

    all_texts = inv_texts + dir_texts + adv_texts
    all_preds: list[dict[str, Any]] = []
    for start in range(0, len(all_texts), max(1, batch_size)):
        all_preds.extend(predict_fn(all_texts[start : start + max(1, batch_size)]))
    if len(all_preds) != len(all_texts):
        raise ValueError(
            f"predict_fn returned {len(all_preds)} predictions for {len(all_texts)} inputs"
        )

    inv_preds = all_preds[: len(inv_texts)]
    dir_preds = all_preds[len(inv_texts) : len(inv_texts) + len(dir_texts)]
    adv_preds = all_preds[len(inv_texts) + len(dir_texts) :]

    failures: list[dict[str, Any]] = []

    inv_passed = 0
    for idx, (name, text_a, text_b) in enumerate(invariance_pairs):
        pred_a = int(inv_preds[2 * idx]["label_id"])
        pred_b = int(inv_preds[2 * idx + 1]["label_id"])
        if pred_a == pred_b:
            inv_passed += 1
        else:
            failures.append(
                {
                    "suite": "invariance",
                    "case": name,
                    "pred_a": pred_a,
                    "pred_b": pred_b,
                    "text_a": text_a,
                    "text_b": text_b,
                }
            )

    dir_passed = 0
    for idx, (name, pos_text, neg_text) in enumerate(directional_pairs):
        pred_pos = int(dir_preds[2 * idx]["label_id"])
        pred_neg = int(dir_preds[2 * idx + 1]["label_id"])
        if pred_pos == 1 and pred_neg == 0:
            dir_passed += 1
        else:
            failures.append(
                {
                    "suite": "directional",
                    "case": name,
                    "expected": [1, 0],
                    "actual": [pred_pos, pred_neg],
                    "pos_text": pos_text,
                    "neg_text": neg_text,
                }
            )

    adv_passed = 0
    for idx, (name, text, expected_label) in enumerate(adversarial_cases):
        actual_label = int(adv_preds[idx]["label_id"])
        if actual_label == expected_label:
            adv_passed += 1
        else:
            failures.append(
                {
                    "suite": "adversarial",
                    "case": name,
                    "expected": expected_label,
                    "actual": actual_label,
                    "text": text,
                }
            )

    inv_total = len(invariance_pairs)
    dir_total = len(directional_pairs)
    adv_total = len(adversarial_cases)

    # Gate arithmetic fails closed: an empty suite is not evidence of passing behaviour.
    inv_rate = inv_passed / inv_total if inv_total else 0.0
    dir_rate = dir_passed / dir_total if dir_total else 0.0
    adv_rate = adv_passed / adv_total if adv_total else 0.0

    overall_passed = inv_passed + dir_passed + adv_passed
    overall_total = inv_total + dir_total + adv_total
    passed = bool(
        inv_rate >= min_invariance_rate
        and dir_rate >= min_directional_rate
        and adv_rate >= min_adversarial_rate
    )

    return {
        "passed": passed,
        "overall_passed": overall_passed,
        "overall_total": overall_total,
        "overall_pass_rate": round(overall_passed / overall_total, 4)
        if overall_total
        else 0.0,
        "invariance": {
            "passed_count": inv_passed,
            "total": inv_total,
            "pass_rate": round(inv_rate, 4),
            "threshold": min_invariance_rate,
        },
        "directional": {
            "passed_count": dir_passed,
            "total": dir_total,
            "pass_rate": round(dir_rate, 4),
            "threshold": min_directional_rate,
        },
        "adversarial": {
            "passed_count": adv_passed,
            "total": adv_total,
            "pass_rate": round(adv_rate, 4),
            "threshold": min_adversarial_rate,
        },
        "failures": failures,
    }
