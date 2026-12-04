"""Text embedding for the Plot RAG pipeline.

The index is built with ``google/embeddinggemma-2``: mean pooling over the text
tower, L2-normalised, cosine similarity. Prompts are taken verbatim from the
model card (``config_sentence_transformers.json``) so the document and query
sides stay on the conventions the model was trained with.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

DEFAULT_MODEL_ID = "google/embeddinggemma-2"
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_LENGTH = 512
DEFAULT_EMBEDDING_DIM = 768
DEFAULT_PRECISION = "fp32"
SUPPORTED_PRECISIONS = ("fp32", "bf16")
_DTYPE_NAMES = {"fp32": "float32", "bf16": "bfloat16"}

PROMPT_QUERY = "task: search result | query: "
PROMPT_DOCUMENT_TEMPLATE = "title: {title} | text: {text}"
PROMPT_DOCUMENT_DEFAULT_TITLE = "none"


class TextEncoder(Protocol):
    """Anything that can turn texts into a ``(n, dim)`` matrix."""

    name: str
    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - protocol
        ...


def resolve_dtype_name(precision: str = DEFAULT_PRECISION, device: str | None = None) -> str:
    """Torch dtype name for `precision`; CPU always runs float32.

    The index is built with float32 by default on purpose: bfloat16 makes a
    document's vector depend on the batch composition it was encoded in, which
    broke the embedding-stability gate (0.999807 against the 0.9999 floor).
    """
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(f"precision must be one of {SUPPORTED_PRECISIONS}, got {precision!r}")
    if precision == "bf16" and (device or "").startswith("cpu"):
        return "float32"
    return _DTYPE_NAMES[precision]


def build_query_text(query: str) -> str:
    """Apply the model card retrieval-query prompt."""
    return f"{PROMPT_QUERY}{query.strip()}"


def build_document_text(text: str, title: str | None) -> str:
    """Apply the model card retrieval-document prompt, with an optional title."""
    resolved = (title or "").strip() or PROMPT_DOCUMENT_DEFAULT_TITLE
    return PROMPT_DOCUMENT_TEMPLATE.format(title=resolved, text=text)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation; zero rows stay zero instead of turning into NaN."""
    array = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (array / norms).astype(np.float32)


def embed_texts(
    encoder: TextEncoder,
    texts: Sequence[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    normalize: bool = True,
) -> np.ndarray:
    """Embed `texts` in order, validating row counts and dimensions per batch."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    dim = int(encoder.dim)
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)

    batches: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        produced = np.asarray(encoder.encode(batch), dtype=np.float32)
        if produced.ndim != 2:
            raise ValueError(f"encoder returned a {produced.ndim}-d array, expected 2-d")
        if produced.shape[0] != len(batch):
            raise ValueError(
                f"encoder returned row count {produced.shape[0]} for {len(batch)} texts"
            )
        if produced.shape[1] != dim:
            raise ValueError(
                f"encoder dimension {produced.shape[1]} does not match the declared dimension {dim}"
            )
        batches.append(produced)

    matrix = np.concatenate(batches, axis=0) if batches else np.zeros((0, dim), dtype=np.float32)
    return l2_normalize(matrix) if normalize else matrix.astype(np.float32)


def embedder_fingerprint(model_id: str, revision: str | None) -> str:
    """Stable embedder identity recorded in the index generation row."""
    return f"hf:{model_id}@{revision or 'unknown'}"


def resolve_revision(model_id: str = DEFAULT_MODEL_ID) -> str | None:
    """Resolved commit sha of the model weights, or None when offline."""
    try:
        from huggingface_hub import HfApi
    except ImportError:  # pragma: no cover - huggingface_hub ships with transformers
        return None
    try:
        return HfApi().model_info(model_id).sha
    except Exception:  # pragma: no cover - network or auth problems must not break the run
        return None


class EmbeddingGemmaEncoder:
    """Local ``google/embeddinggemma-2`` text encoder (mean pooling, float32 output)."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | None = None,
        max_length: int = DEFAULT_MAX_LENGTH,
        dim: int = DEFAULT_EMBEDDING_DIM,
        precision: str = DEFAULT_PRECISION,
    ) -> None:
        if precision not in SUPPORTED_PRECISIONS:
            raise ValueError(f"precision must be one of {SUPPORTED_PRECISIONS}, got {precision!r}")
        self.model_id = model_id
        self.device = device
        self.max_length = max_length
        self.dim = dim
        self.precision = precision
        self._torch: Any = None
        self._tokenizer: Any = None
        self._model: Any = None

    def dims_by_precision(self) -> dict[str, str]:
        """Supported precisions and the torch dtype each one resolves to."""
        return dict(_DTYPE_NAMES)

    @property
    def name(self) -> str:
        return embedder_fingerprint(self.model_id, resolve_revision(self.model_id))

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        resolved_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = getattr(torch, resolve_dtype_name(self.precision, resolved_device))
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = (
            AutoModel.from_pretrained(self.model_id, dtype=dtype).to(resolved_device).eval()
        )
        self.device = resolved_device

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Mean-pool the text tower and return a ``(n, dim)`` float32 matrix."""
        self._load()
        torch = self._torch
        encoded = self._tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            hidden = self._model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return pooled.float().cpu().numpy()
