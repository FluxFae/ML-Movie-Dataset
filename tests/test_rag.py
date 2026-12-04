"""Offline tests for the Plot RAG pipeline: chunking transparency and corpus selection."""

from __future__ import annotations

import pandas as pd
import pytest

from ml_movie_data.rag.chunking import (
    build_chunks,
    chunk_plot,
    corpus_content_hash,
    iter_sentences,
    select_corpus,
    split_sentences,
)


def _catalog(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Minimal catalog frame shaped like master_catalog_enriched.parquet."""
    defaults: dict[str, object] = {
        "movielens_id": 1,
        "title": "Untitled (2000)",
        "year": 2000,
        "plot_source": "cmu",
        "plot_license": "CC-BY-SA-3.0",
        "rating_count": 100,
    }
    return pd.DataFrame([{**defaults, **row} for row in rows])


def _plot(sentences: int, filler: str = "word") -> str:
    """Build a plot whose sentences are ~100 chars each."""
    body = f"{filler} " * 18
    return " ".join(f"Sentence {idx} starts here and {body.strip()}." for idx in range(sentences))


def test_split_sentences_returns_sentences_with_terminal_punctuation() -> None:
    assert split_sentences("First one. Second one! Third one?") == [
        "First one.",
        "Second one!",
        "Third one?",
    ]


def test_split_sentences_keeps_common_abbreviations_intact() -> None:
    text = "Mr. Smith met Dr. Jones in the U.S. Then they left."
    assert split_sentences(text) == [
        "Mr. Smith met Dr. Jones in the U.S.",
        "Then they left.",
    ]


def test_iter_sentences_offsets_address_the_original_text() -> None:
    text = "  First one.   Second one!  "
    spans = iter_sentences(text)
    assert [text[start:end] for start, end in spans] == ["First one.", "Second one!"]


def test_chunk_plot_never_splits_a_sentence() -> None:
    text = _plot(12)
    original = split_sentences(text)
    chunks = chunk_plot(text, target_chars=400, overlap_chars=0)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.endswith(".")
    emitted = [sentence for chunk in chunks for sentence in split_sentences(chunk)]
    assert emitted == original


def test_chunk_plot_respects_target_chars() -> None:
    text = _plot(12)
    for chunk in chunk_plot(text, target_chars=400, overlap_chars=80):
        assert len(chunk) <= 400


def test_chunk_plot_hard_splits_a_sentence_longer_than_target() -> None:
    words = [f"word{idx}" for idx in range(900)]
    text = " ".join(words) + "."
    chunks = chunk_plot(text, target_chars=500, overlap_chars=0)
    assert len(chunks) > 1
    assert all(len(chunk) <= 500 for chunk in chunks)
    assert " ".join(chunks).split() == text.split()


def test_chunk_plot_overlap_repeats_the_trailing_sentence() -> None:
    text = _plot(12)
    chunks = chunk_plot(text, target_chars=400, overlap_chars=150)
    for previous, following in zip(chunks, chunks[1:], strict=False):
        tail = split_sentences(previous)[-1]
        assert following.startswith(tail)


def test_chunk_plot_returns_no_chunks_for_blank_text() -> None:
    assert chunk_plot("   \n\t ") == []
    assert chunk_plot("") == []


def test_chunk_plot_offsets_index_the_original_plot() -> None:
    text = _plot(9)
    for chunk in chunk_plot(text, target_chars=400, overlap_chars=120):
        assert chunk in text


def test_build_chunks_carries_tmdb_id_and_contiguous_ordinals() -> None:
    catalog = _catalog([{"tmdb_id": 11, "plot_summary": _plot(8), "rating_count": 900}])
    chunks = build_chunks(catalog, top_n=10, target_chars=400, overlap_chars=100)
    assert set(chunks["tmdb_id"]) == {11}
    assert list(chunks["chunk_ordinal"]) == list(range(len(chunks)))
    assert set(chunks["chunk_count"]) == {len(chunks)}
    assert set(chunks["origin"]) == {"plot"}
    assert set(chunks["plot_source"]) == {"cmu"}
    assert set(chunks["plot_license"]) == {"CC-BY-SA-3.0"}


def test_build_chunks_skips_rows_without_plot_text() -> None:
    catalog = _catalog(
        [
            {"tmdb_id": 21, "plot_summary": _plot(4), "rating_count": 900},
            {"tmdb_id": 22, "plot_summary": None, "rating_count": 800},
            {"tmdb_id": 23, "plot_summary": "   ", "rating_count": 700},
        ]
    )
    chunks = build_chunks(catalog, top_n=10, target_chars=400, overlap_chars=0)
    assert set(chunks["tmdb_id"]) == {21}


def test_select_corpus_takes_top_n_by_rating_count_with_tmdb_tiebreak() -> None:
    catalog = _catalog(
        [
            {"tmdb_id": 31, "plot_summary": "Plot one.", "rating_count": 50},
            {"tmdb_id": 32, "plot_summary": "Plot two.", "rating_count": 900},
            {"tmdb_id": 33, "plot_summary": "Plot three.", "rating_count": 900},
            {"tmdb_id": 34, "plot_summary": "", "rating_count": 999_999},
            {"tmdb_id": 35, "plot_summary": "Plot five.", "rating_count": 10},
        ]
    )
    selected = select_corpus(catalog, top_n=3)
    assert list(selected["tmdb_id"]) == [32, 33, 31]


def test_select_corpus_fails_closed_on_empty_corpus() -> None:
    catalog = _catalog([{"tmdb_id": 41, "plot_summary": "", "rating_count": 5}])
    with pytest.raises(ValueError, match="no plot text"):
        select_corpus(catalog, top_n=10)


def test_corpus_content_hash_ignores_row_order_but_tracks_text() -> None:
    catalog = _catalog(
        [
            {"tmdb_id": 51, "plot_summary": "Alpha plot.", "rating_count": 900},
            {"tmdb_id": 52, "plot_summary": "Beta plot.", "rating_count": 800},
        ]
    )
    chunks = build_chunks(catalog, top_n=10, target_chars=400, overlap_chars=0)
    reordered = build_chunks(catalog.iloc[::-1], top_n=10, target_chars=400, overlap_chars=0)
    assert corpus_content_hash(chunks) == corpus_content_hash(reordered)

    mutated = chunks.copy()
    mutated.loc[0, "text"] = f"{mutated.loc[0, 'text']} extra"
    assert corpus_content_hash(mutated) != corpus_content_hash(chunks)
