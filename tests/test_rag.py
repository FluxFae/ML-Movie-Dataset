"""Offline tests for the Plot RAG pipeline: chunking transparency and corpus selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_movie_data.rag.build_rag_index import (
    export_artifacts,
    recompute_gates,
    run_rag_pipeline,
)
from ml_movie_data.rag.chunking import (
    build_chunks,
    chunk_plot,
    corpus_content_hash,
    iter_sentences,
    select_corpus,
    split_sentences,
)
from ml_movie_data.rag.embedder import (
    DEFAULT_EMBEDDING_DIM,
    PROMPT_QUERY,
    EmbeddingGemmaEncoder,
    build_document_text,
    build_query_text,
    embed_texts,
    embedder_fingerprint,
    l2_normalize,
    resolve_dtype_name,
)
from ml_movie_data.rag.neon_loader import (
    CHUNK_COLUMNS,
    GENERATION_COLUMNS,
    GENERATION_WRITE_COLUMNS,
    RAG_SCHEMA_VERSION,
    build_generation_record,
    format_vector,
    load_index,
)
from ml_movie_data.rag.retrieval_eval import (
    RagIndex,
    attach_query_vectors,
    build_self_retrieval_cases,
    check_chunk_transparency_gate,
    check_embedding_stability_gate,
    check_retrieval_quality_gate,
    evaluate_retrieval,
    render_gate_report,
)


def _generation_record(generation: str) -> dict[str, object]:
    return build_generation_record(
        _chunk_frame(1),
        generation=generation,
        embedder_name="hf:google/embeddinggemma-2@abc",
        embedder_dim=4,
        content_hash="deadbeef",
    )


class RecordingEncoder:
    """Fake encoder that records the batch shapes it receives."""

    name = "fake:encoder@deadbeef"
    dim = 4

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.batch_sizes: list[int] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.batch_sizes.append(len(texts))
        return np.array(
            [[float(len(text) + offset) for offset in range(self.dim)] for text in texts],
            dtype=np.float32,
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


def test_build_query_text_applies_the_model_card_query_prompt() -> None:
    assert PROMPT_QUERY == "task: search result | query: "
    assert build_query_text("a heist movie in Las Vegas") == (
        "task: search result | query: a heist movie in Las Vegas"
    )


def test_build_document_text_uses_title_when_available() -> None:
    assert build_document_text("They rob a casino.", "Ocean's Eleven (2001)") == (
        "title: Ocean's Eleven (2001) | text: They rob a casino."
    )
    assert build_document_text("They rob a casino.", None) == (
        "title: none | text: They rob a casino."
    )
    assert build_document_text("They rob a casino.", "   ") == (
        "title: none | text: They rob a casino."
    )


def test_l2_normalize_produces_unit_rows() -> None:
    matrix = np.array([[3.0, 4.0], [0.0, 2.0]], dtype=np.float32)
    normalized = l2_normalize(matrix)
    norms = np.linalg.norm(normalized, axis=1)
    assert np.allclose(norms, np.array([1.0, 1.0], dtype=np.float32), atol=1e-6)


def test_embed_texts_batches_in_order_and_returns_float32() -> None:
    encoder = RecordingEncoder()
    texts = [f"text {idx}" for idx in range(20)]
    matrix = embed_texts(encoder, texts, batch_size=8)
    assert encoder.batch_sizes == [8, 8, 4]
    assert matrix.shape == (20, 4)
    assert matrix.dtype == np.float32


def test_embed_texts_normalizes_rows_by_default() -> None:
    encoder = RecordingEncoder()
    matrix = embed_texts(encoder, ["alpha", "beta"], batch_size=2)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-6)


def test_embed_texts_can_skip_normalization_for_parity_checks() -> None:
    encoder = RecordingEncoder()
    matrix = embed_texts(encoder, ["alpha"], batch_size=2, normalize=False)
    assert not np.allclose(np.linalg.norm(matrix, axis=1), 1.0)


def test_embed_texts_rejects_non_positive_batch_size() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        embed_texts(RecordingEncoder(), ["alpha"], batch_size=0)


def test_embed_texts_returns_empty_matrix_for_empty_input() -> None:
    matrix = embed_texts(RecordingEncoder(dim=6), [], batch_size=4)
    assert matrix.shape == (0, 6)


def test_embed_texts_fails_closed_when_encoder_returns_wrong_row_count() -> None:
    class BrokenEncoder(RecordingEncoder):
        def encode(self, texts: list[str]) -> np.ndarray:
            return np.zeros((len(texts) + 1, self.dim), dtype=np.float32)

    with pytest.raises(ValueError, match="row count"):
        embed_texts(BrokenEncoder(), ["alpha", "beta"], batch_size=2)


def test_embed_texts_fails_closed_on_dimension_drift_between_batches() -> None:
    class DriftingEncoder(RecordingEncoder):
        def encode(self, texts: list[str]) -> np.ndarray:
            width = 4 if not self.batch_sizes else 5
            self.batch_sizes.append(len(texts))
            return np.ones((len(texts), width), dtype=np.float32)

    with pytest.raises(ValueError, match="dimension"):
        embed_texts(DriftingEncoder(), ["a", "b", "c"], batch_size=2)


def test_embedder_fingerprint_pins_the_resolved_revision() -> None:
    assert embedder_fingerprint(
        "google/embeddinggemma-2", "f9972ac22e696a105c482202646979e33e4b5a1e"
    ) == ("hf:google/embeddinggemma-2@f9972ac22e696a105c482202646979e33e4b5a1e")
    assert embedder_fingerprint("google/embeddinggemma-2", None) == (
        "hf:google/embeddinggemma-2@unknown"
    )


class RecordingCursor:
    """Fake psycopg cursor that records every statement it executes."""

    def __init__(self, recorder: RecordingConnection) -> None:
        self.recorder = recorder

    def execute(self, sql: str, params: object = None) -> None:
        self.recorder.statements.append((" ".join(sql.split()), params))

    def executemany(self, sql: str, params_seq: list[object]) -> None:
        self.recorder.statements.append((" ".join(sql.split()), list(params_seq)))

    def __enter__(self) -> RecordingCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class RecordingConnection:
    def __init__(self) -> None:
        self.statements: list[tuple[str, object]] = []
        self.commits = 0

    def cursor(self) -> RecordingCursor:
        return RecordingCursor(self)

    def commit(self) -> None:
        self.commits += 1


def _chunk_frame(count: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "tmdb_id": 100 + idx,
                "chunk_ordinal": 0,
                "chunk_count": 1,
                "origin": "plot",
                "title": f"Movie {idx}",
                "year": 2000 + idx,
                "plot_source": "cmu",
                "plot_license": "CC-BY-SA-3.0",
                "text": f"Plot text for movie {idx}.",
            }
            for idx in range(count)
        ]
    )


def _embeddings(count: int = 3, dim: int = 4) -> np.ndarray:
    matrix = np.arange(1, count * dim + 1, dtype=np.float32).reshape(count, dim)
    return l2_normalize(matrix)


def test_format_vector_renders_pgvector_literal() -> None:
    assert format_vector([1.5, -2.0, 0.0]) == "[1.5,-2,0]"


def test_build_generation_record_counts_documents_and_chunks() -> None:
    chunks = pd.concat([_chunk_frame(2), _chunk_frame(1).assign(tmdb_id=500)], ignore_index=True)
    record = build_generation_record(
        chunks,
        generation="mmd-v1",
        embedder_name="hf:google/embeddinggemma-2@abc",
        embedder_dim=768,
        content_hash="deadbeef",
        chunk_target_chars=1200,
        chunk_overlap_chars=200,
        top_n=5000,
    )
    assert record["generation"] == "mmd-v1"
    assert record["chunk_count"] == 3
    assert record["document_count"] == 3
    assert record["origin_counts"] == {"plot": 3}
    assert record["distance_metric"] == "cosine"
    assert record["schema_version"] == RAG_SCHEMA_VERSION


def test_build_generation_record_rejects_unsafe_generation_names() -> None:
    with pytest.raises(ValueError, match="generation"):
        build_generation_record(
            _chunk_frame(1),
            generation="mmd-v1; DROP TABLE rag_chunk_vector",
            embedder_name="hf:x@y",
            embedder_dim=768,
            content_hash="deadbeef",
        )


def test_load_index_writes_jsonb_columns_as_json_text() -> None:
    connection = RecordingConnection()
    record = _generation_record("mmd-v1")
    record["origin_counts"] = {"plot": 2, "metadata_composition": 1}
    load_index(connection, record, _chunk_frame(3), _embeddings(3))
    params = next(
        params
        for sql, params in connection.statements
        if sql.startswith("INSERT INTO rag_index_generation")
    )
    origin_at = GENERATION_WRITE_COLUMNS.index("origin_counts")
    assert params[origin_at] == '{"metadata_composition": 1, "plot": 2}'


def test_load_index_writes_generation_rows_then_alias_last() -> None:
    conn = RecordingConnection()
    chunks = _chunk_frame(3)
    report = load_index(
        conn,
        _generation_record("mmd-v1"),
        chunks,
        _embeddings(3),
        alias="mmd-prod",
        batch_size=2,
    )
    kinds = [sql.split()[0].upper() for sql, _ in conn.statements]
    assert kinds[0] == "INSERT"
    assert "rag_index_generation" in conn.statements[0][0]
    assert kinds[-1] == "INSERT"
    assert "rag_index_alias" in conn.statements[-1][0]
    chunk_writes = [params for sql, params in conn.statements if "rag_chunk_vector" in sql]
    assert len(chunk_writes) == 2
    assert [len(batch) for batch in chunk_writes] == [2, 1]
    assert report["chunks_written"] == 3
    assert report["alias"] == "mmd-prod"
    assert conn.commits == 1


def test_load_index_fails_closed_when_embeddings_and_chunks_disagree() -> None:
    with pytest.raises(ValueError, match="row count"):
        load_index(
            RecordingConnection(),
            _generation_record("mmd-v1"),
            _chunk_frame(3),
            _embeddings(2),
            alias="mmd-prod",
        )


def test_load_index_fails_closed_on_dimension_mismatch() -> None:
    with pytest.raises(ValueError, match="dimension"):
        load_index(
            RecordingConnection(),
            _generation_record("mmd-v1"),
            _chunk_frame(2),
            _embeddings(2, dim=3),
            alias="mmd-prod",
        )


def test_load_index_fails_closed_on_unsafe_alias() -> None:
    with pytest.raises(ValueError, match="alias"):
        load_index(
            RecordingConnection(),
            _generation_record("mmd-v1"),
            _chunk_frame(1),
            _embeddings(1),
            alias="prod; SELECT 1",
        )


def test_load_index_replaces_an_existing_generation_before_writing() -> None:
    conn = RecordingConnection()
    load_index(
        conn,
        _generation_record("mmd-v1"),
        _chunk_frame(1),
        _embeddings(1),
        alias="mmd-prod",
        replace=True,
    )
    deletes = [sql for sql, _ in conn.statements if sql.upper().startswith("DELETE")]
    assert deletes, "expected a DELETE before re-inserting the generation"
    assert conn.statements[0][0].upper().startswith("DELETE")
    assert conn.commits == 1


def test_rag_schema_declares_every_column_the_loader_writes() -> None:
    schema = (
        Path(__file__).resolve().parents[1] / "src/ml_movie_data/rag/rag_schema.sql"
    ).read_text(encoding="utf-8")
    for column in CHUNK_COLUMNS:
        assert f"    {column} " in schema, f"{column} missing from rag_schema.sql"
    for column in GENERATION_COLUMNS:
        assert f"    {column} " in schema, f"{column} missing from rag_schema.sql"
    assert f"VECTOR({DEFAULT_EMBEDDING_DIM})" in schema


def _synthetic_index(movies: int = 6, chunks_per_movie: int = 2, dim: int = 8) -> RagIndex:
    rows = []
    vectors = []
    rng = np.random.default_rng(7)
    for movie in range(movies):
        for ordinal in range(chunks_per_movie):
            rows.append(
                {
                    "tmdb_id": 1000 + movie,
                    "chunk_ordinal": ordinal,
                    "chunk_count": chunks_per_movie,
                    "origin": "plot",
                    "title": f"Movie {movie} ({2000 + movie})",
                    "plot_source": "cmu",
                    "plot_license": "CC-BY-SA-3.0",
                    "text": f"Movie {movie} chunk {ordinal} plot text.",
                }
            )
            vectors.append(rng.normal(size=dim).astype(np.float32))
    return RagIndex(
        chunks_df=pd.DataFrame(rows),
        embeddings=l2_normalize(np.vstack(vectors)),
    )


def test_search_returns_ranked_hits_with_chunk_transparency() -> None:
    index = _synthetic_index()
    target = index.embeddings[3]
    hits = index.search(target, k=3)
    assert len(hits) == 3
    assert hits[0]["tmdb_id"] == int(index.chunks_df.iloc[3]["tmdb_id"])
    assert hits[0]["chunk_ordinal"] == int(index.chunks_df.iloc[3]["chunk_ordinal"])
    assert hits[0]["text"] == str(index.chunks_df.iloc[3]["text"])
    assert hits[0]["cosine_similarity"] == pytest.approx(1.0, abs=1e-5)
    scores = [hit["cosine_similarity"] for hit in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_rejects_non_positive_k() -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        _synthetic_index().search(np.ones(8, dtype=np.float32), k=0)


def test_search_clamps_k_to_the_corpus_size() -> None:
    index = _synthetic_index(movies=2, chunks_per_movie=2)
    assert len(index.search(index.embeddings[0], k=50)) == 4


def test_build_self_retrieval_cases_is_deterministic_and_ground_truth_is_in_corpus() -> None:
    chunks = _chunk_frame(4)
    first = build_self_retrieval_cases(chunks, count=4, seed=13)
    second = build_self_retrieval_cases(chunks, count=4, seed=13)
    assert first == second
    assert len(first) == 4
    corpus_ids = set(chunks["tmdb_id"].tolist())
    for case in first:
        assert case["relevant_tmdb_ids"] <= corpus_ids
        assert case["query"].strip()
        movie_id = next(iter(case["relevant_tmdb_ids"]))
        source = chunks.loc[chunks["tmdb_id"] == movie_id, "text"].iloc[0]
        assert case["query"] in source


def test_build_self_retrieval_cases_fails_closed_without_corpus() -> None:
    with pytest.raises(ValueError, match="no chunks"):
        build_self_retrieval_cases(pd.DataFrame(columns=["tmdb_id", "text"]), count=3)


def _angular_index() -> RagIndex:
    """Four movies on a unit circle 30 degrees apart: every ranking is provable."""
    rows = [
        {
            "tmdb_id": 1000 + idx,
            "chunk_ordinal": 0,
            "chunk_count": 1,
            "origin": "plot",
            "title": f"Movie {idx}",
            "plot_source": "cmu",
            "plot_license": "CC-BY-SA-3.0",
            "text": f"Movie {idx} plot text.",
        }
        for idx in range(4)
    ]
    angles = np.radians([0.0, 30.0, 60.0, 90.0])
    embeddings = np.column_stack([np.cos(angles), np.sin(angles)]).astype(np.float32)
    return RagIndex(chunks_df=pd.DataFrame(rows), embeddings=embeddings)


def _angle_query(degrees: float) -> np.ndarray:
    radians = np.radians(degrees)
    return np.array([np.cos(radians), np.sin(radians)], dtype=np.float32)


def test_evaluate_retrieval_computes_recall_and_mrr_golden_values() -> None:
    index = _angular_index()
    # 35 deg: 1001 wins. 85 deg: 1003 wins. 179 deg: 1000 is last of four.
    cases = [
        {"query": "q1", "query_vector": _angle_query(35.0), "relevant_tmdb_ids": {1001}},
        {"query": "q2", "query_vector": _angle_query(85.0), "relevant_tmdb_ids": {1003}},
        {"query": "q3", "query_vector": _angle_query(179.0), "relevant_tmdb_ids": {1000}},
    ]
    report = evaluate_retrieval(index, cases, k_values=(1, 3))
    assert report["case_count"] == 3
    assert report["recall"]["3"] == pytest.approx(2 / 3, abs=1e-6)
    assert report["recall"]["1"] == pytest.approx(2 / 3, abs=1e-6)
    assert report["mrr"] == pytest.approx((1 + 1 + 0) / 3, abs=1e-6)
    assert report["failure_count"] == 1
    assert report["failures"][0]["relevant_tmdb_ids"] == [1000]


def test_retrieval_quality_gate_fails_closed_below_threshold() -> None:
    report = {"recall": {"10": 0.42}, "mrr": 0.31}
    gate = check_retrieval_quality_gate(report, min_recall=0.80, min_mrr=0.50)
    assert gate["passed"] is False
    assert gate["min_recall"] == 0.80
    assert gate["recall_at_10"] == 0.42


def test_retrieval_quality_gate_passes_above_threshold() -> None:
    gate = check_retrieval_quality_gate({"recall": {"10": 0.95}, "mrr": 0.81}, 0.80, 0.50)
    assert gate["passed"] is True


def test_chunk_transparency_gate_rejects_hits_without_citable_text() -> None:
    good = [
        {
            "tmdb_id": 1000,
            "chunk_ordinal": 0,
            "text": "Movie 0 chunk 0 plot text.",
            "cosine_similarity": 0.7,
        }
    ]
    assert check_chunk_transparency_gate(good, [{"query": "q", "hits": good}])["passed"] is True

    bad = [{"tmdb_id": 1000, "chunk_ordinal": 0, "text": "   ", "cosine_similarity": 0.7}]
    failing = check_chunk_transparency_gate(bad, [{"query": "q", "hits": bad}])
    assert failing["passed"] is False
    assert failing["empty_text_hits"] == 1

    out_of_range = [
        {
            "tmdb_id": 1001,
            "chunk_ordinal": 0,
            "text": "Valid text.",
            "cosine_similarity": 1.4,
        }
    ]
    assert (
        check_chunk_transparency_gate(out_of_range, [{"query": "q", "hits": out_of_range}])[
            "passed"
        ]
        is False
    )


def test_render_gate_report_is_ascii_safe() -> None:
    report = render_gate_report(
        {
            "generation": "mmd-v1",
            "chunks": 19_209,
            "failures": [{"query": "café – naïve", "missing": 1001}],
        }
    )
    report.encode("ascii")
    assert "mmd-v1" in report


class NoisyBatchEncoder(RecordingEncoder):
    """Fake encoder whose output depends on batch composition (bf16 drift stand-in)."""

    def encode(self, texts: list[str]) -> np.ndarray:
        self.batch_sizes.append(len(texts))
        signal = 1.0 if len(texts) == 1 else -1.0
        return np.array(
            [[signal * (len(text) + offset) for offset in range(self.dim)] for text in texts],
            dtype=np.float32,
        )


def test_embedding_stability_gate_passes_for_a_deterministic_encoder() -> None:
    gate = check_embedding_stability_gate(RecordingEncoder(), ["alpha", "beta", "gamma"], 3)
    assert gate["passed"] is True
    assert gate["min_cosine"] == pytest.approx(1.0, abs=1e-6)
    assert gate["sample_size"] == 3


def test_embedding_stability_gate_fails_when_batching_changes_vectors() -> None:
    gate = check_embedding_stability_gate(NoisyBatchEncoder(), ["alpha", "beta", "gamma"], 3)
    assert gate["passed"] is False
    assert gate["min_cosine"] < gate["min_cosine_required"]


def test_embedding_stability_gate_fails_closed_on_empty_sample() -> None:
    with pytest.raises(ValueError, match="no texts"):
        check_embedding_stability_gate(RecordingEncoder(), [], 4)


def test_attach_query_vectors_applies_the_query_prompt() -> None:
    encoder = RecordingEncoder()
    cases = attach_query_vectors(
        [{"query": "a heist", "relevant_tmdb_ids": {1}}],
        encoder,
        batch_size=1,
    )
    assert cases[0]["prompted_query"] == build_query_text("a heist")
    assert cases[0]["query_vector"].shape == (encoder.dim,)


def test_run_rag_pipeline_returns_aligned_artifacts_and_passing_gates() -> None:
    catalog = _catalog(
        [
            {"tmdb_id": 61, "plot_summary": _plot(6), "rating_count": 900, "title": "Alpha (1999)"},
            {"tmdb_id": 62, "plot_summary": _plot(5, filler="sand"), "rating_count": 800},
            {"tmdb_id": 63, "plot_summary": _plot(4, filler="ocean"), "rating_count": 700},
        ]
    )
    chunks, embeddings, metrics = run_rag_pipeline(
        catalog,
        encoder=RecordingEncoder(dim=8),
        top_n=3,
        target_chars=400,
        overlap_chars=80,
        eval_cases=3,
        batch_size=2,
        generation="mmd-test",
    )
    assert len(chunks) == len(embeddings)
    assert embeddings.shape[1] == 8
    assert metrics["index"]["generation"] == "mmd-test"
    assert metrics["index"]["embedder_dim"] == 8
    assert metrics["index"]["chunk_count"] == len(chunks)
    assert metrics["index"]["document_count"] == 3
    assert metrics["ct_ai_gates"]["gates_passed"] is True
    assert metrics["eval"]["self_retrieval"]["case_count"] == 3
    assert metrics["ct_ai_gates"]["retrieval_quality_gate"]["recall_at_10"] == pytest.approx(1.0)


def test_run_rag_pipeline_fails_closed_when_the_corpus_is_empty() -> None:
    with pytest.raises(ValueError, match="no plot text"):
        run_rag_pipeline(
            _catalog([{"tmdb_id": 71, "plot_summary": "", "rating_count": 1}]),
            encoder=RecordingEncoder(dim=4),
            top_n=5,
        )


def test_exported_artifacts_support_an_offline_gate_rerun(tmp_path: Path) -> None:
    catalog = _catalog(
        [
            {"tmdb_id": 81, "plot_summary": _plot(6), "rating_count": 900, "title": "Alpha (1999)"},
            {"tmdb_id": 82, "plot_summary": _plot(5, filler="sand"), "rating_count": 800},
            {"tmdb_id": 83, "plot_summary": _plot(4, filler="ocean"), "rating_count": 700},
        ]
    )
    cases: list[dict] = []
    chunks, embeddings, metrics = run_rag_pipeline(
        catalog,
        encoder=RecordingEncoder(dim=8),
        top_n=3,
        target_chars=400,
        overlap_chars=80,
        eval_cases=3,
        batch_size=2,
        generation="mmd-test",
        collect_cases=cases,
    )
    export_artifacts(tmp_path, chunks, embeddings, cases, metrics)

    recomputed = recompute_gates(tmp_path)
    assert recomputed["ct_ai_gates"]["gates_passed"] is True
    assert recomputed["report"]["case_count"] == 3
    assert recomputed["report"]["mrr"] == pytest.approx(
        metrics["eval"]["self_retrieval"]["mrr"], abs=1e-6
    )
    assert recomputed["report"]["recall"]["10"] == pytest.approx(
        metrics["eval"]["self_retrieval"]["recall"]["10"], abs=1e-6
    )


def test_resolve_dtype_name_pins_float32_for_deterministic_encoding() -> None:
    assert resolve_dtype_name("fp32", "cuda") == "float32"
    assert resolve_dtype_name("bf16", "cuda") == "bfloat16"


def test_resolve_dtype_name_forces_float32_on_cpu() -> None:
    assert resolve_dtype_name("bf16", "cpu") == "float32"
    assert resolve_dtype_name("fp32", "cpu") == "float32"


def test_resolve_dtype_name_rejects_unknown_precision() -> None:
    with pytest.raises(ValueError, match="precision"):
        resolve_dtype_name("int4", "cuda")


def test_encoder_defaults_to_deterministic_precision() -> None:
    encoder = EmbeddingGemmaEncoder()
    assert encoder.precision == "fp32"
    assert encoder.dims_by_precision() == {"fp32": "float32", "bf16": "bfloat16"}
