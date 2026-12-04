"""Sentence-aware chunking for the Plot RAG pipeline.

The chunker keeps every chunk addressable back to a concrete `tmdb_id` and a
`chunk_ordinal` so retrieval results stay transparent, and never truncates a
sentence mid-thought unless that single sentence is longer than the target size.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

import pandas as pd

DEFAULT_TOP_N = 5_000
DEFAULT_CHUNK_TARGET_CHARS = 1_200
DEFAULT_CHUNK_OVERLAP_CHARS = 200

_TERMINATORS = ".!?"
_CLOSERS = "\"')]"
_WORD_RE = re.compile(r"\S+")
_TRAILING_WORD_RE = re.compile(r"([A-Za-z][A-Za-z.]*)$")
_ABBREVIATIONS = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "st",
        "sr",
        "jr",
        "vs",
        "etc",
        "inc",
        "ltd",
        "co",
        "no",
        "vol",
        "u.s",
        "u.k",
        "u.n",
        "e.g",
        "i.e",
        "a.m",
        "p.m",
    }
)

REQUIRED_CATALOG_COLUMNS = ("tmdb_id", "plot_summary", "rating_count")


def _is_sentence_break(text: str, start: int, end: int) -> bool:
    """Decide whether the terminator run ending at `end` closes a sentence."""
    candidate = text[start:end].rstrip(_TERMINATORS + _CLOSERS).strip()
    if not candidate:
        return False
    match = _TRAILING_WORD_RE.search(candidate)
    if match is None:
        # Digits, symbols, or a lone terminator: treat as a real break.
        return True
    token = match.group(1)
    if token.isupper() and len(token) == 1:
        # Initial such as "J. R. R. Tolkien".
        return False
    if "." in token:
        # Acronym that already carries its own dots ("U.S.", "e.g.") closes the
        # sentence: the title-case word that follows starts a new one.
        return True
    return token.lower() not in _ABBREVIATIONS


def iter_sentences(text: str) -> list[tuple[int, int]]:
    """Return ``(start, end)`` offsets of every sentence inside `text`."""
    spans: list[tuple[int, int]] = []
    length = len(text)
    start: int | None = None
    index = 0
    while index < length:
        char = text[index]
        if start is None:
            if not char.isspace():
                start = index
            index += 1
            continue
        if char not in _TERMINATORS:
            index += 1
            continue
        terminator_end = index
        while terminator_end < length and text[terminator_end] in _TERMINATORS:
            terminator_end += 1
        if char == "." and terminator_end < length and text[terminator_end].isdigit():
            # Decimal number such as "3.5".
            index = terminator_end
            continue
        while terminator_end < length and text[terminator_end] in _CLOSERS:
            terminator_end += 1
        lookahead = terminator_end
        while lookahead < length and text[lookahead].isspace():
            lookahead += 1
        if lookahead >= length or _is_sentence_break(text, start, terminator_end):
            spans.append((start, terminator_end))
            start = None
        index = terminator_end
    if start is not None:
        end = length
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            spans.append((start, end))
    return spans


def split_sentences(text: str) -> list[str]:
    """Split `text` into sentences, preserving terminal punctuation."""
    return [text[start:end] for start, end in iter_sentences(text)]


def _split_oversized_sentence(
    text: str, start: int, end: int, target_chars: int
) -> list[tuple[int, int]]:
    """Hard-split one sentence on word boundaries so each piece fits `target_chars`."""
    pieces: list[tuple[int, int]] = []
    piece_start = start
    word_end = start
    for match in _WORD_RE.finditer(text, start, end):
        if match.end() - piece_start > target_chars and word_end > piece_start:
            pieces.append((piece_start, word_end))
            piece_start = match.start()
        word_end = match.end()
    if word_end > piece_start:
        pieces.append((piece_start, word_end))
    return pieces


def _expand_spans(text: str, target_chars: int) -> list[tuple[int, int]]:
    expanded: list[tuple[int, int]] = []
    for start, end in iter_sentences(text):
        if end - start <= target_chars:
            expanded.append((start, end))
        else:
            expanded.extend(_split_oversized_sentence(text, start, end, target_chars))
    return expanded


def chunk_plot(
    text: str,
    target_chars: int = DEFAULT_CHUNK_TARGET_CHARS,
    overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
) -> list[str]:
    """Chunk one plot into sentence-aligned, optionally overlapping windows."""
    if target_chars <= 0:
        raise ValueError("target_chars must be positive")
    if overlap_chars < 0:
        raise ValueError("overlap_chars must be non-negative")
    if overlap_chars >= target_chars:
        raise ValueError("overlap_chars must be smaller than target_chars")
    if not text or not text.strip():
        return []

    spans = _expand_spans(text, target_chars)
    if not spans:
        return []

    chunks: list[str] = []
    cursor = 0
    total = len(spans)
    while cursor < total:
        chunk_start = spans[cursor][0]
        chunk_end = spans[cursor][1]
        following = cursor + 1
        while following < total and spans[following][1] - chunk_start <= target_chars:
            chunk_end = spans[following][1]
            following += 1
        chunks.append(text[chunk_start:chunk_end])
        if following >= total:
            break

        overlap_cursor = following
        candidate = following - 1
        while candidate > cursor:
            if chunk_end - spans[candidate][0] > overlap_chars:
                break
            overlap_cursor = candidate
            candidate -= 1
        cursor = overlap_cursor
    return chunks


def select_corpus(catalog_df: pd.DataFrame, top_n: int = DEFAULT_TOP_N) -> pd.DataFrame:
    """Select the Top-N rows with plot text, ranked by rating count."""
    if top_n <= 0:
        raise ValueError("top_n must be positive")
    missing = [column for column in REQUIRED_CATALOG_COLUMNS if column not in catalog_df.columns]
    if missing:
        raise ValueError(f"catalog is missing required columns: {missing}")

    text = catalog_df["plot_summary"].fillna("").astype(str).str.strip()
    eligible = catalog_df[text != ""]
    if eligible.empty:
        raise ValueError("catalog has no plot text to index")

    ordered = eligible.sort_values(
        ["rating_count", "tmdb_id"],
        ascending=[False, True],
        kind="mergesort",
        na_position="last",
    )
    return ordered.head(top_n).reset_index(drop=True)


def build_chunks(
    catalog_df: pd.DataFrame,
    top_n: int = DEFAULT_TOP_N,
    target_chars: int = DEFAULT_CHUNK_TARGET_CHARS,
    overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
) -> pd.DataFrame:
    """Build the chunk table for the Top-N corpus."""
    selected = select_corpus(catalog_df, top_n=top_n)
    records: list[dict[str, object]] = []
    for row in selected.to_dict("records"):
        text = str(row["plot_summary"]).strip()
        pieces = chunk_plot(text, target_chars=target_chars, overlap_chars=overlap_chars)
        if not pieces:
            continue
        for ordinal, piece in enumerate(pieces):
            records.append(
                {
                    "tmdb_id": int(row["tmdb_id"]),
                    "chunk_ordinal": ordinal,
                    "chunk_count": len(pieces),
                    "origin": "plot",
                    "text": piece,
                    "title": row.get("title"),
                    "year": row.get("year"),
                    "plot_source": row.get("plot_source"),
                    "plot_license": row.get("plot_license"),
                    "rating_count": row.get("rating_count"),
                }
            )
    if not records:
        raise ValueError("chunking produced no chunks")
    return pd.DataFrame.from_records(records)


def corpus_content_hash(chunks_df: pd.DataFrame) -> str:
    """Content hash over `(tmdb_id, chunk_ordinal, text)` in canonical order."""
    ordered: Iterable[tuple[int, int, str]] = (
        (int(row["tmdb_id"]), int(row["chunk_ordinal"]), str(row["text"]))
        for row in chunks_df[["tmdb_id", "chunk_ordinal", "text"]].to_dict("records")
    )
    digest = hashlib.sha256()
    for tmdb_id, ordinal, text in sorted(ordered):
        digest.update(f"{tmdb_id}\t{ordinal}\t{text}\n".encode())
    return digest.hexdigest()
