"""Dataset loading and preprocessing utilities for ACL-IMDB sentiment analysis."""

from __future__ import annotations

import re
from pathlib import Path

from sklearn.model_selection import train_test_split

_HTML_BR_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_review_text(text: str) -> str:
    """Normalize ACL-IMDB HTML line breaks and whitespace without altering sentiment cues."""
    if not text:
        return ""
    cleaned = _HTML_BR_RE.sub(" ", text)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def load_aclimdb_split(
    split_dir: Path,
    *,
    max_samples: int | None = None,
) -> tuple[list[str], list[int]]:
    """Load sorted negative (0) and positive (1) reviews from an ACL-IMDB split directory."""
    neg_dir = split_dir / "neg"
    pos_dir = split_dir / "pos"
    if not neg_dir.is_dir() or not pos_dir.is_dir():
        raise FileNotFoundError(f"Expected 'neg' and 'pos' directories inside {split_dir}")

    neg_files = sorted(neg_dir.glob("*.txt"))
    pos_files = sorted(pos_dir.glob("*.txt"))

    if max_samples is not None and max_samples > 0:
        per_class = max(1, max_samples // 2)
        neg_files = neg_files[:per_class]
        pos_files = pos_files[: max_samples - len(neg_files)]

    texts: list[str] = []
    labels: list[int] = []

    for path in neg_files:
        texts.append(clean_review_text(path.read_text(encoding="utf-8", errors="replace")))
        labels.append(0)
    for path in pos_files:
        texts.append(clean_review_text(path.read_text(encoding="utf-8", errors="replace")))
        labels.append(1)

    return texts, labels


def stratified_train_val_split(
    texts: list[str],
    labels: list[int],
    *,
    val_ratio: float = 0.1,
    random_state: int = 42,
) -> tuple[list[str], list[int], list[str], list[int]]:
    """Split training reviews into stratified train and validation subsets."""
    x_train, x_val, y_train, y_val = train_test_split(
        texts,
        labels,
        test_size=val_ratio,
        stratify=labels,
        random_state=random_state,
    )
    return list(x_train), list(y_train), list(x_val), list(y_val)
