"""Offline tests and ISTQB CT-AI v2 data quality gates for Wikipedia enrichment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from ml_movie_data.catalog.enrich_wikipedia import (
    MEDIAWIKI_API_URL,
    WIKIDATA_SPARQL_URL,
    append_cache_records,
    clean_wikitext,
    compute_rating_counts,
    enrich_catalog_with_wikipedia,
    extract_plot_from_wikitext,
    format_imdb_id,
    load_cache,
    main,
    select_enrichment_candidates,
)


def test_format_imdb_id() -> None:
    assert format_imdb_id(133093) == "tt0133093"
    assert format_imdb_id(15239678) == "tt15239678"
    assert format_imdb_id(0) == ""
    assert format_imdb_id(-1) == ""


def test_extract_and_clean_wikitext_plot_section() -> None:
    wikitext = """
{{Short description|2024 science fiction film}}
'''Dune: Part Two''' is a 2024 film.

== Plot ==
<!-- spoiler warning -->
[[File:Example.jpg|thumb|A frame with [[Nested Link|nested]] caption]]
[[Paul Atreides]] unites with [[Chani (Dune)|Chani]] and the {{nihongo|Fremen|フレメン}}
while seeking revenge against the conspirators who destroyed his family.<ref>{{cite web|url=https://example.com}}</ref>
Facing a choice between the love of his life and the fate of the known universe,
he endeavors to prevent a terrible future{{nbsp}}that only he can foresee.
[https://example.org/notes Official note] and [https://example.org] end here.<ref name="x" />

=== Sub-arc ===
He rides a sandworm across Arrakis and confronts Harkonnen forces in a decisive battle.

== Cast ==
* [[Timothée Chalamet]] as Paul Atreides
"""
    section, cleaned = extract_plot_from_wikitext(wikitext)
    assert section == "Plot"
    assert "Paul Atreides unites with Chani and the Fremen" in cleaned
    assert "Official note" in cleaned
    assert "Timothée Chalamet" not in cleaned
    assert "[[" not in cleaned
    assert "{{" not in cleaned
    assert "<ref" not in cleaned
    assert "<!--" not in cleaned
    assert "Example.jpg" not in cleaned

    # Priority check: Plot beats Synopsis, and short stubs are rejected
    stub_wikitext = """
== Plot ==
Too short.

== Synopsis ==
This synopsis has enough rich narrative detail about a detective investigating a mysterious
disappearance across coastal towns during winter, uncovering corruption and secrets that
ultimately reshape every character's fate before the final confrontation at the harbor.
"""
    section_syn, cleaned_syn = extract_plot_from_wikitext(stub_wikitext)
    assert section_syn == "Synopsis"
    assert "detective investigating" in cleaned_syn

    assert clean_wikitext("") == ""
    assert extract_plot_from_wikitext("== Cast ==\n* Someone") == ("", "")


def test_select_enrichment_candidates_ranking_and_cutoff() -> None:
    catalog_df = pd.DataFrame(
        [
            {
                "movielens_id": 1,
                "tmdb_id": 10,
                "imdb_id": 10,
                "title": "Old Missing (2010)",
                "year": 2010,
                "has_plot_summary": False,
            },
            {
                "movielens_id": 2,
                "tmdb_id": 20,
                "imdb_id": 20,
                "title": "Already CMU (2015)",
                "year": 2015,
                "has_plot_summary": True,
            },
            {
                "movielens_id": 3,
                "tmdb_id": 30,
                "imdb_id": 30,
                "title": "Low Votes Modern (2024)",
                "year": 2024,
                "has_plot_summary": False,
            },
            {
                "movielens_id": 4,
                "tmdb_id": 40,
                "imdb_id": 40,
                "title": "High Votes Modern (2021)",
                "year": 2021,
                "has_plot_summary": False,
            },
            {
                "movielens_id": 5,
                "tmdb_id": 50,
                "imdb_id": 50,
                "title": "Tie Votes Newer (2023)",
                "year": 2023,
                "has_plot_summary": False,
            },
        ]
    )
    rating_counts = {1: 999, 2: 800, 3: 5, 4: 500, 5: 5}

    selected = select_enrichment_candidates(
        catalog_df,
        rating_counts,
        min_year=2013,
        top_n=2,
    )
    assert list(selected["movielens_id"]) == [4, 3]
    assert list(selected["rating_count"]) == [500, 5]


def test_incremental_cache_skips_resolved_and_retries_errors(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.jsonl"
    append_cache_records(
        cache_path,
        [
            {
                "tmdb_id": 100,
                "movielens_id": 1,
                "status": "no_wikipedia_page",
                "plot_summary": "",
            },
            {
                "tmdb_id": 200,
                "movielens_id": 2,
                "status": "error",
                "plot_summary": "",
            },
        ],
    )
    loaded = load_cache(cache_path)
    assert loaded[100]["status"] == "no_wikipedia_page"
    assert loaded[200]["status"] == "error"

    catalog_df = pd.DataFrame(
        [
            {
                "movielens_id": 1,
                "tmdb_id": 100,
                "imdb_id": 100,
                "title": "Missing Cached (2020)",
                "year": 2020,
                "has_plot_summary": False,
                "plot_source": "none",
                "plot_license": "none",
                "plot_summary": "",
            },
            {
                "movielens_id": 2,
                "tmdb_id": 200,
                "imdb_id": 200,
                "title": "Errored Cached (2021)",
                "year": 2021,
                "has_plot_summary": False,
                "plot_source": "none",
                "plot_license": "none",
                "plot_summary": "",
            },
        ]
    )

    called_queries: list[str] = []

    def fake_post(
        url: str, data: dict[str, Any], headers: dict[str, str] | None, timeout: float
    ) -> dict[str, Any]:
        if url == WIKIDATA_SPARQL_URL:
            called_queries.append(data["query"])
            if "tt0000200" in data["query"]:
                return {
                    "results": {
                        "bindings": [
                            {
                                "extId": {"value": "tt0000200"},
                                "articleTitle": {"value": "Errored Cached (2021 film)"},
                            }
                        ]
                    }
                }
            return {"results": {"bindings": []}}
        return {
            "query": {
                "pages": [
                    {
                        "pageid": 9002,
                        "title": "Errored Cached (2021 film)",
                        "fullurl": "https://en.wikipedia.org/wiki/Errored_Cached_(2021_film)",
                        "revisions": [
                            {
                                "revid": 777002,
                                "slots": {
                                    "main": {
                                        "content": (
                                            "== Plot ==\n"
                                            "After a transient failure in the initial ingestion "
                                            "pipeline, an engineer reconstructs the forgotten "
                                            "archive and verifies every checksum before deploying "
                                            "the resilient service across multiple global regions."
                                        )
                                    }
                                },
                            }
                        ],
                    }
                ]
            }
        }

    enriched_df, report = enrich_catalog_with_wikipedia(
        catalog_df,
        {1: 10, 2: 20},
        cache_path=cache_path,
        post_json=fake_post,
        enable_search_fallback=False,
    )
    assert report["skipped_cached"] == 1
    assert report["fetched_this_run"] == 1
    assert not any("tt0000100" in q for q in called_queries)
    row_2 = enriched_df.loc[enriched_df["tmdb_id"] == 200].iloc[0]
    assert bool(row_2["has_plot_summary"]) is True
    assert row_2["plot_source"] == "wikipedia"

    # Re-run with retry_missing=True should attempt tmdb_id=100 again
    called_queries.clear()
    _, report_retry = enrich_catalog_with_wikipedia(
        catalog_df,
        {1: 10, 2: 20},
        cache_path=cache_path,
        post_json=fake_post,
        enable_search_fallback=False,
        retry_missing=True,
    )
    assert report_retry["skipped_cached"] == 1  # only tmdb_id=200 (found) is skipped
    assert any("tt0000100" in q for q in called_queries)


def _sample_catalog_for_e2e() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "movielens_id": 1,
                "tmdb_id": 603,
                "imdb_id": 133093,
                "title": "The Matrix (1999)",
                "year": 1999,
                "has_plot_summary": True,
                "plot_source": "cmu",
                "plot_license": "CC-BY-SA-3.0",
                "plot_summary": "Existing CMU Matrix plot.",
            },
            {
                "movielens_id": 2,
                "tmdb_id": 693134,
                "imdb_id": 15239678,
                "title": "Dune: Part Two (2024)",
                "year": 2024,
                "has_plot_summary": False,
                "plot_source": "none",
                "plot_license": "none",
                "plot_summary": "",
            },
            {
                "movielens_id": 3,
                "tmdb_id": 555003,
                "imdb_id": 0,
                "title": "TMDb Only Movie (2022)",
                "year": 2022,
                "has_plot_summary": False,
                "plot_source": "none",
                "plot_license": "none",
                "plot_summary": "",
            },
            {
                "movielens_id": 4,
                "tmdb_id": 555004,
                "imdb_id": 9000004,
                "title": "Fallback Film (2021)",
                "year": 2021,
                "has_plot_summary": False,
                "plot_source": "none",
                "plot_license": "none",
                "plot_summary": "",
            },
            {
                "movielens_id": 5,
                "tmdb_id": 555005,
                "imdb_id": 9000005,
                "title": "Unfound Indie (2020)",
                "year": 2020,
                "has_plot_summary": False,
                "plot_source": "none",
                "plot_license": "none",
                "plot_summary": "",
            },
        ]
    )


def _mock_wikimedia_post(
    url: str, data: dict[str, Any], headers: dict[str, str] | None, timeout: float
) -> dict[str, Any]:
    if url == WIKIDATA_SPARQL_URL:
        query = data["query"]
        if "wdt:P345" in query:
            return {
                "results": {
                    "bindings": [
                        {"extId": {"value": "tt15239678"}, "articleTitle": {"value": "Dune 2"}}
                    ]
                }
            }
        if "wdt:P4947" in query:
            return {
                "results": {
                    "bindings": [
                        {
                            "extId": {"value": "555003"},
                            "articleTitle": {"value": "TMDb Only Movie (2022 film)"},
                        }
                    ]
                }
            }
        return {"results": {"bindings": []}}

    assert url == MEDIAWIKI_API_URL
    if data.get("list") == "search":
        srsearch = data.get("srsearch", "")
        if "Fallback Film" in srsearch:
            return {
                "query": {
                    "search": [
                        {
                            "title": "Fallback Film (2021 film)",
                            "snippet": "A 2021 drama <span>film</span> directed by...",
                        }
                    ]
                }
            }
        return {"query": {"search": []}}

    # Batch page fetch with redirect for "Dune 2" -> "Dune: Part Two"
    return {
        "query": {
            "redirects": [{"from": "Dune 2", "to": "Dune: Part Two"}],
            "pages": [
                {
                    "pageid": 1001,
                    "title": "Dune: Part Two",
                    "fullurl": "https://en.wikipedia.org/wiki/Dune:_Part_Two",
                    "revisions": [
                        {
                            "revid": 888001,
                            "slots": {
                                "main": {
                                    "content": (
                                        "== Plot ==\n"
                                        "[[Paul Atreides]] joins the [[Fremen]] across the "
                                        "desert of Arrakis while leading a rebellion against "
                                        "House Harkonnen and confronting visions of a "
                                        "devastating holy war across the cosmos.<ref>ref</ref>"
                                    )
                                }
                            },
                        }
                    ],
                },
                {
                    "pageid": 1002,
                    "title": "TMDb Only Movie (2022 film)",
                    "fullurl": "https://en.wikipedia.org/wiki/TMDb_Only_Movie_(2022_film)",
                    "revisions": [
                        {
                            "revid": 888002,
                            "slots": {
                                "main": {
                                    "content": (
                                        "== Synopsis ==\n"
                                        "An archivist discovers {{cite book|title=ignore}} "
                                        "hidden reels in an abandoned theater and pieces "
                                        "together an untold chapter of independent cinema "
                                        "history spanning three decades of political upheaval."
                                    )
                                }
                            },
                        }
                    ],
                },
                {
                    "pageid": 1003,
                    "title": "Fallback Film (2021 film)",
                    "fullurl": "https://en.wikipedia.org/wiki/Fallback_Film_(2021_film)",
                    "revisions": [
                        {
                            "revid": 888003,
                            "slots": {
                                "main": {
                                    "content": (
                                        "== Plot ==\n"
                                        "Two estranged siblings reunite in Lisbon during a "
                                        "fierce autumn storm to settle their late father's "
                                        "maritime estate and uncover a decades-old smuggling "
                                        "mystery involving missing harbor ledgers and a "
                                        "forgotten lighthouse."
                                    )
                                }
                            },
                        }
                    ],
                },
            ],
        }
    }


def test_enrich_catalog_end_to_end_and_ctai_invariants(tmp_path: Path) -> None:
    catalog_df = _sample_catalog_for_e2e()
    cache_path = tmp_path / "wiki_cache.jsonl"
    rating_counts = {1: 1000, 2: 500, 3: 300, 4: 200, 5: 100}

    enriched_df, report = enrich_catalog_with_wikipedia(
        catalog_df,
        rating_counts,
        cache_path=cache_path,
        post_json=_mock_wikimedia_post,
        min_year=2013,
        top_n=10,
    )

    # CT-AI Data Quality invariants
    assert len(enriched_df) == len(catalog_df) == 5
    assert enriched_df["tmdb_id"].notna().all()
    assert enriched_df["movielens_id"].notna().all()
    assert enriched_df["tmdb_id"].is_unique
    assert enriched_df["movielens_id"].is_unique

    # Existing CMU row must remain untouched
    row_cmu = enriched_df.loc[enriched_df["tmdb_id"] == 603].iloc[0]
    assert row_cmu["plot_source"] == "cmu"
    assert row_cmu["plot_license"] == "CC-BY-SA-3.0"
    assert row_cmu["plot_summary"] == "Existing CMU Matrix plot."
    assert row_cmu["wikipedia_url"] == ""
    assert pd.isna(row_cmu["wikipedia_rev_id"])

    # Enriched Wikipedia rows carry full CC-BY-SA-4.0 attribution and clean text
    wiki_rows = enriched_df[enriched_df["plot_source"] == "wikipedia"]
    assert len(wiki_rows) == 3
    for row in wiki_rows.itertuples(index=False):
        assert bool(row.has_plot_summary) is True
        assert row.plot_license == "CC-BY-SA-4.0"
        assert str(row.wikipedia_url).startswith("https://en.wikipedia.org/wiki/")
        assert pd.notna(row.wikipedia_page_id) and int(row.wikipedia_page_id) > 0
        assert pd.notna(row.wikipedia_rev_id) and int(row.wikipedia_rev_id) > 0
        assert str(row.plot_retrieved_at) != ""
        assert "[[" not in row.plot_summary
        assert "{{" not in row.plot_summary
        assert "<ref" not in row.plot_summary

    # Missing row stays unenriched
    row_missing = enriched_df.loc[enriched_df["tmdb_id"] == 555005].iloc[0]
    assert bool(row_missing["has_plot_summary"]) is False
    assert row_missing["plot_source"] == "none"

    # Report consistency
    assert report["total_plots_before"] == 1
    assert report["total_plots_after"] == 4
    assert report["cmu_plots_count"] == 1
    assert report["wikipedia_plots_count"] == 3
    assert report["modern_plots_before"] == 0
    assert report["modern_plots_after"] == 3
    assert report["found_resolution_methods"] == {
        "wikidata_imdb": 1,
        "wikidata_tmdb": 1,
        "mediawiki_search": 1,
    }


def test_cli_writes_enriched_parquet_cache_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog_path = tmp_path / "master_catalog.parquet"
    ratings_path = tmp_path / "ratings.csv"
    cache_path = tmp_path / "cache.jsonl"
    out_dir = tmp_path / "out"

    _sample_catalog_for_e2e().to_parquet(catalog_path, index=False)
    ratings_path.write_text(
        "\n".join(
            [
                "userId,movieId,rating,timestamp",
                "1,2,4.5,1700000000",
                "2,2,5.0,1700000001",
                "1,3,4.0,1700000002",
                "1,4,3.5,1700000003",
            ]
        ),
        encoding="utf-8",
    )
    assert compute_rating_counts(ratings_path, chunksize=2) == {2: 2, 3: 1, 4: 1}

    monkeypatch.setattr(
        "ml_movie_data.catalog.enrich_wikipedia.HttpJsonClient.post_json",
        lambda self, url, data, headers=None, timeout=30.0: _mock_wikimedia_post(
            url, data, headers, timeout
        ),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "enrich_wikipedia",
            "--catalog",
            str(catalog_path),
            "--ratings",
            str(ratings_path),
            "--cache",
            str(cache_path),
            "--out-dir",
            str(out_dir),
            "--top-n",
            "10",
            "--delay-seconds",
            "0",
        ],
    )
    main()

    out_parquet = out_dir / "master_catalog_enriched.parquet"
    out_report = out_dir / "wikipedia_enrichment_report.json"
    assert out_parquet.exists()
    assert out_report.exists()
    assert cache_path.exists()

    loaded = pd.read_parquet(out_parquet)
    report = json.loads(out_report.read_text(encoding="utf-8"))
    assert len(loaded) == report["catalog_total"] == 5
    assert report["wikipedia_plots_count"] == 3
