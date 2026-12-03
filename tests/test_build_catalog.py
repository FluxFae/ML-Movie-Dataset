"""Tests for master catalog construction and CT-AI v2 data quality gates."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ml_movie_data.catalog.build_catalog import (
    build_master_catalog,
    extract_cmu_year,
    extract_movielens_year,
    load_belief_movies,
    load_cmu_metadata,
    load_cmu_plots,
    load_movielens,
    main,
    normalize_title,
)


def test_normalize_title_handles_year_accents_articles_and_punctuation() -> None:
    assert normalize_title("Toy Story (1995)") == "toy story"
    assert normalize_title("The Matrix (1999)") == "matrix"
    assert normalize_title("Amélie (2001)") == "amelie"
    assert normalize_title("El Laberinto del Fauno (2006)") == "laberinto del fauno"
    assert normalize_title("  Spider-Man: Into the Spider-Verse! (2018) ") == (
        "spider man into the spider verse"
    )
    assert normalize_title("") == ""
    assert normalize_title(None) == ""  # type: ignore[arg-type]


def test_extract_movielens_year() -> None:
    assert extract_movielens_year("Toy Story (1995)") == 1995
    assert extract_movielens_year("Movie (Part 1) (2023) ") == 2023
    assert extract_movielens_year("No Year Movie") is None
    assert extract_movielens_year(None) is None  # type: ignore[arg-type]


def test_extract_cmu_year() -> None:
    assert extract_cmu_year("2001-08-24") == 2001
    assert extract_cmu_year("1999-12") == 1999
    assert extract_cmu_year("2010") == 2010
    assert extract_cmu_year("") is None
    assert extract_cmu_year("unknown") is None


def _write_synthetic_inputs(tmp_path: Path) -> dict[str, Path]:
    ml_movies = tmp_path / "ml_movies.csv"
    ml_movies.write_text(
        "\n".join(
            [
                "movieId,title,genres",
                "1,The Matrix (1999),Action|Sci-Fi",
                "2,Dune: Part Two (2024),Action|Adventure|Sci-Fi",
                "3,Missing Link Movie (2005),Drama",
                "4,Duplicate TMDB Alias (2001),Comedy",
                "5,Duplicate TMDB Alias Alt (2001),Comedy",
                "6,No Year Title,Drama",
            ]
        ),
        encoding="utf-8",
    )

    ml_links = tmp_path / "ml_links.csv"
    ml_links.write_text(
        "\n".join(
            [
                "movieId,imdbId,tmdbId",
                "1,0133093,603",
                "2,15239678,693134",
                "3,0000003,",
                "4,0000004,99999",
                "5,0000005,99999",
                "6,0000006,88888",
                "7,0000007,77777",
            ]
        ),
        encoding="utf-8",
    )

    belief_movies = tmp_path / "belief_movies.csv"
    belief_movies.write_text(
        "\n".join(
            [
                "movieId,title,genres",
                "1,The Matrix (1999),Action|Sci-Fi",
                "7,Belief Linked Film (2023),Drama",
                "90001,Belief Unlinked Film (2024),Horror",
            ]
        ),
        encoding="utf-8",
    )

    # Two CMU candidates for Matrix (1999): prefer the one with a plot summary.
    # Plus a +-1 year match for Belief Linked Film (2022 vs 2023).
    cmu_meta = tmp_path / "movie.metadata.tsv"
    cmu_meta.write_text(
        "\n".join(
            [
                "100\t/m/m1\tThe Matrix\t1999-03-31\t\t136\t{}\t{}\t{\"g1\": \"Sci-Fi\"}",
                "101\t/m/m2\tThe Matrix\t1999\t\t136\t{}\t{}\t{\"g1\": \"Sci-Fi\"}",
                "200\t/m/b1\tBelief Linked Film\t2022-11-10\t\t100\t{}\t{}\t{\"g2\": \"Drama\"}",
            ]
        ),
        encoding="utf-8",
    )

    cmu_plots = tmp_path / "plot_summaries.txt"
    cmu_plots.write_text(
        "\n".join(
            [
                "101\tNeo discovers reality is a simulated world controlled by machines.",
                "200\tA quiet drama about memory and cinema.",
            ]
        ),
        encoding="utf-8",
    )

    return {
        "ml_movies": ml_movies,
        "ml_links": ml_links,
        "belief_movies": belief_movies,
        "cmu_meta": cmu_meta,
        "cmu_plots": cmu_plots,
    }


def test_build_master_catalog_and_ctai_quality_gates(tmp_path: Path) -> None:
    paths = _write_synthetic_inputs(tmp_path)

    ml_df = load_movielens(paths["ml_movies"], paths["ml_links"])
    belief_df = load_belief_movies(paths["belief_movies"], paths["ml_links"])
    cmu_df = load_cmu_metadata(paths["cmu_meta"])
    plots_map = load_cmu_plots(paths["cmu_plots"])

    master_df, report = build_master_catalog(
        ml_df=ml_df,
        belief_df=belief_df,
        cmu_df=cmu_df,
        plots_map=plots_map,
    )

    # CT-AI Data Quality invariants: no null/duplicate tmdb_id or movielens_id
    assert master_df["tmdb_id"].notna().all()
    assert master_df["movielens_id"].notna().all()
    assert master_df["tmdb_id"].is_unique
    assert master_df["movielens_id"].is_unique
    assert ((master_df["year"] >= 1870) & (master_df["year"] <= 2030)).all()
    assert master_df["movielens_id"].is_monotonic_increasing

    # Movie 1 (Matrix) matched CMU 101 (exact_year, preferred because it has a plot)
    row_matrix = master_df.loc[master_df["movielens_id"] == 1].iloc[0]
    assert row_matrix["tmdb_id"] == 603
    assert row_matrix["wiki_id"] == "101"
    assert row_matrix["match_type"] == "exact_year"
    assert row_matrix["catalog_source"] == "ml-latest+belief2024"
    assert bool(row_matrix["has_plot_summary"]) is True
    assert row_matrix["plot_source"] == "cmu"

    # Movie 2 (Dune: Part Two) has no CMU match, preserved for Wikipedia enrichment
    row_dune = master_df.loc[master_df["movielens_id"] == 2].iloc[0]
    assert row_dune["tmdb_id"] == 693134
    assert row_dune["year"] == 2024
    assert row_dune["match_type"] == "no_cmu_match"
    assert bool(row_dune["has_plot_summary"]) is False
    assert row_dune["plot_source"] == "none"

    # Movie 7 (Belief Linked Film) matched via +-1 year fallback
    row_belief = master_df.loc[master_df["movielens_id"] == 7].iloc[0]
    assert row_belief["tmdb_id"] == 77777
    assert row_belief["match_type"] == "year_plus_minus_1"
    assert row_belief["catalog_source"] == "belief2024"

    # Report verification
    assert report["master_catalog_count"] == 4  # ids 1, 2, 4, 7
    assert report["exact_year_matches"] == 1
    assert report["year_plus_minus_1_matches"] == 1
    assert report["no_cmu_match_count"] == 2
    assert report["with_plot_summary_count"] == 2
    assert report["missing_plot_2013_plus_count"] == 1  # Dune: Part Two (2024)
    assert report["belief2024_without_tmdb_count"] == 1  # id 90001


def test_cli_writes_parquet_and_json_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _write_synthetic_inputs(tmp_path)
    out_dir = tmp_path / "out"

    monkeypatch.setattr(
        "sys.argv",
        [
            "build_catalog",
            "--ml-movies",
            str(paths["ml_movies"]),
            "--ml-links",
            str(paths["ml_links"]),
            "--belief-movies",
            str(paths["belief_movies"]),
            "--cmu-metadata",
            str(paths["cmu_meta"]),
            "--cmu-plots",
            str(paths["cmu_plots"]),
            "--out-dir",
            str(out_dir),
        ],
    )
    main()

    parquet_path = out_dir / "master_catalog.parquet"
    report_path = out_dir / "catalog_join_report.json"
    assert parquet_path.exists()
    assert report_path.exists()

    loaded = pd.read_parquet(parquet_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(loaded) == report["master_catalog_count"] == 4
