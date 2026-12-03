"""Build the canonical Master Catalog joining MovieLens, Belief 2024, and CMU Movie Summaries."""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

CMU_METADATA_COLUMNS = [
    "wiki_id",
    "freebase_id",
    "title",
    "release_date",
    "box_office",
    "runtime",
    "languages",
    "countries",
    "genres",
]

MIN_VALID_YEAR = 1870
MAX_VALID_YEAR = 2030
MODERN_PLOT_CUTOFF_YEAR = 2013

_YEAR_SUFFIX_RE = re.compile(r"\s*\(\d{4}\)\s*$")
_LEADING_ARTICLE_RE = re.compile(r"^(the|a|an|el|la|los|las)\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_MULTISPACE_RE = re.compile(r"\s+")
_MOVIELENS_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")
_CMU_YEAR_RE = re.compile(r"\b(18\d{2}|19\d{2}|20\d{2})\b")


def normalize_title(raw_title: str | None) -> str:
    """Normalize movie titles for cross-dataset matching."""
    if not isinstance(raw_title, str) or not raw_title.strip():
        return ""
    cleaned = _YEAR_SUFFIX_RE.sub("", raw_title.strip())
    cleaned = unicodedata.normalize("NFKD", cleaned)
    cleaned = "".join(ch for ch in cleaned if not unicodedata.combining(ch))
    cleaned = cleaned.lower()
    cleaned = _LEADING_ARTICLE_RE.sub("", cleaned)
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    return _MULTISPACE_RE.sub(" ", cleaned).strip()


def extract_movielens_year(title_with_year: str | None) -> int | None:
    """Extract release year from MovieLens 'Title (YYYY)' strings."""
    if not isinstance(title_with_year, str):
        return None
    match = _MOVIELENS_YEAR_RE.search(title_with_year.strip())
    if not match:
        return None
    year = int(match.group(1))
    return year if MIN_VALID_YEAR <= year <= MAX_VALID_YEAR else None


def extract_cmu_year(release_date: str | None) -> int | None:
    """Extract release year from CMU date strings ('YYYY-MM-DD', 'YYYY-MM', or 'YYYY')."""
    if not isinstance(release_date, str) or not release_date.strip():
        return None
    match = _CMU_YEAR_RE.search(release_date.strip())
    if not match:
        return None
    year = int(match.group(1))
    return year if MIN_VALID_YEAR <= year <= MAX_VALID_YEAR else None


def _prepare_movies_with_links(
    movies_path: Path,
    links_path: Path,
    *,
    require_tmdb_id: bool,
) -> pd.DataFrame:
    """Load a MovieLens-format movies CSV joined with links.csv."""
    movies = pd.read_csv(movies_path)
    links = pd.read_csv(links_path)

    join_type = "inner" if require_tmdb_id else "left"
    df = movies.merge(links, on="movieId", how=join_type)

    if require_tmdb_id:
        df = df[df["tmdbId"].notna()].copy()

    df["tmdbId"] = pd.to_numeric(df["tmdbId"], errors="coerce").astype("Int64")
    df["imdbId"] = pd.to_numeric(df["imdbId"], errors="coerce").fillna(-1).astype(int)
    df["year"] = df["title"].apply(extract_movielens_year)
    df["norm_title"] = df["title"].apply(normalize_title)
    df = df[(df["norm_title"] != "") & (df["year"].notna())].copy()
    df["year"] = df["year"].astype(int)
    df = df.drop_duplicates(subset=["movieId"]).reset_index(drop=True)
    return df


def load_movielens(movies_path: Path, links_path: Path) -> pd.DataFrame:
    """Load MovieLens movies.csv joined with valid tmdbId links."""
    df = _prepare_movies_with_links(movies_path, links_path, require_tmdb_id=True)
    df["tmdbId"] = df["tmdbId"].astype(int)
    return df


def load_belief_movies(movies_path: Path, links_path: Path) -> pd.DataFrame:
    """Load ml_belief_2024 movies.csv left-joined with links.csv (preserving unlinked count)."""
    return _prepare_movies_with_links(movies_path, links_path, require_tmdb_id=False)


def load_cmu_metadata(metadata_path: Path) -> pd.DataFrame:
    """Load CMU MovieSummaries movie.metadata.tsv (headerless)."""
    meta = pd.read_csv(
        metadata_path,
        sep="\t",
        header=None,
        names=CMU_METADATA_COLUMNS,
        quoting=csv.QUOTE_NONE,
        dtype={"wiki_id": str, "freebase_id": str, "title": str, "release_date": str},
    )
    meta["wiki_id"] = meta["wiki_id"].fillna("").str.strip()
    meta["freebase_id"] = meta["freebase_id"].fillna("").str.strip()
    meta["year"] = meta["release_date"].apply(extract_cmu_year)
    meta["norm_title"] = meta["title"].apply(normalize_title)
    meta = meta[
        (meta["wiki_id"] != "") & (meta["norm_title"] != "") & (meta["year"].notna())
    ].copy()
    meta["year"] = meta["year"].astype(int)
    return meta.drop_duplicates(subset=["wiki_id"]).reset_index(drop=True)


def load_cmu_plots(plots_path: Path) -> dict[str, str]:
    """Load CMU plot_summaries.txt into a {wiki_id: plot_text} dictionary."""
    plots: dict[str, str] = {}
    with plots_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t", maxsplit=1)
            if len(parts) == 2:
                wiki_id, plot_text = parts[0].strip(), parts[1].strip()
                if wiki_id and plot_text:
                    plots[wiki_id] = plot_text
    return plots


def _combine_catalog_sources(
    ml_df: pd.DataFrame,
    belief_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, int, int]:
    """Merge ml-latest and belief2024 rows while enforcing unique tmdb_id and movielens_id."""
    ml_ids = set(ml_df["movieId"].astype(int))
    belief_ids: set[int] = set()
    belief_without_tmdb = 0
    extra_belief_rows = pd.DataFrame()

    if belief_df is not None and not belief_df.empty:
        belief_ids = set(belief_df["movieId"].astype(int))
        unlinked_mask = belief_df["tmdbId"].isna()
        belief_without_tmdb = int(unlinked_mask.sum())

        linked_belief = belief_df[~unlinked_mask & ~belief_df["movieId"].isin(ml_ids)].copy()
        if not linked_belief.empty:
            linked_belief["tmdbId"] = linked_belief["tmdbId"].astype(int)
            linked_belief["catalog_source"] = "belief2024"
            extra_belief_rows = linked_belief

    base = ml_df.copy()
    base["catalog_source"] = base["movieId"].apply(
        lambda mid: "ml-latest+belief2024" if int(mid) in belief_ids else "ml-latest"
    )

    combined = (
        pd.concat([base, extra_belief_rows], ignore_index=True)
        if not extra_belief_rows.empty
        else base
    )
    combined = combined.sort_values(["movieId"]).drop_duplicates(subset=["tmdbId"], keep="first")
    combined = combined.reset_index(drop=True)
    return combined, len(extra_belief_rows), belief_without_tmdb


def _pick_cmu_candidate(
    candidates: list[dict[str, Any]],
    target_year: int,
    plots_map: dict[str, str],
) -> tuple[dict[str, Any] | None, str]:
    """Select best CMU match using exact year first, then +-1 year tolerance."""
    if not candidates:
        return None, "no_cmu_match"

    exact = [c for c in candidates if c["cmu_year"] == target_year]
    if exact:
        with_plot = [c for c in exact if c["wiki_id"] in plots_map]
        return (with_plot[0] if with_plot else exact[0]), "exact_year"

    near = [c for c in candidates if abs(c["cmu_year"] - target_year) == 1]
    if near:
        with_plot = [c for c in near if c["wiki_id"] in plots_map]
        return (with_plot[0] if with_plot else near[0]), "year_plus_minus_1"

    return None, "no_cmu_match"


def build_master_catalog(
    ml_df: pd.DataFrame,
    cmu_df: pd.DataFrame,
    plots_map: dict[str, str],
    belief_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build unified master catalog preserving all linked movies for training and RAG."""
    combined_df, belief_extra_linked, belief_without_tmdb = _combine_catalog_sources(
        ml_df=ml_df,
        belief_df=belief_df,
    )

    cmu_by_title: dict[str, list[dict[str, Any]]] = {}
    for row in cmu_df.itertuples(index=False):
        cmu_by_title.setdefault(row.norm_title, []).append(
            {
                "wiki_id": row.wiki_id,
                "freebase_id": row.freebase_id,
                "cmu_title": row.title,
                "cmu_year": int(row.year),
                "cmu_genres": row.genres if pd.notna(row.genres) else "",
            }
        )

    rows: list[dict[str, Any]] = []
    exact_matches = 0
    fuzzy_matches = 0
    no_match_count = 0

    for ml_row in combined_df.itertuples(index=False):
        candidates = cmu_by_title.get(ml_row.norm_title, [])
        chosen, match_type = _pick_cmu_candidate(candidates, int(ml_row.year), plots_map)

        if match_type == "exact_year":
            exact_matches += 1
        elif match_type == "year_plus_minus_1":
            fuzzy_matches += 1
        else:
            no_match_count += 1

        wiki_id = chosen["wiki_id"] if chosen else ""
        plot_text = plots_map.get(wiki_id, "") if wiki_id else ""
        has_plot = bool(plot_text)

        rows.append(
            {
                "movielens_id": int(ml_row.movieId),
                "tmdb_id": int(ml_row.tmdbId),
                "imdb_id": int(ml_row.imdbId),
                "wiki_id": wiki_id,
                "freebase_id": chosen["freebase_id"] if chosen else "",
                "title": ml_row.title,
                "cmu_title": chosen["cmu_title"] if chosen else "",
                "norm_title": ml_row.norm_title,
                "year": int(ml_row.year),
                "cmu_year": int(chosen["cmu_year"]) if chosen else pd.NA,
                "ml_genres": ml_row.genres if pd.notna(ml_row.genres) else "",
                "cmu_genres": chosen["cmu_genres"] if chosen else "",
                "catalog_source": ml_row.catalog_source,
                "match_type": match_type,
                "has_plot_summary": has_plot,
                "plot_source": "cmu" if has_plot else "none",
                "plot_license": "CC-BY-SA-3.0" if has_plot else "none",
                "plot_summary": plot_text,
            }
        )

    master_df = pd.DataFrame(rows)
    if not master_df.empty:
        master_df["cmu_year"] = master_df["cmu_year"].astype("Int64")
        master_df = master_df.sort_values("movielens_id").reset_index(drop=True)

    if master_df.empty:
        missing_modern = 0
    else:
        modern_missing_mask = (master_df["year"] >= MODERN_PLOT_CUTOFF_YEAR) & (
            ~master_df["has_plot_summary"]
        )
        missing_modern = int(modern_missing_mask.sum())

    report: dict[str, int] = {
        "movielens_with_tmdb_count": int(len(ml_df)),
        "belief2024_extra_linked_count": belief_extra_linked,
        "belief2024_without_tmdb_count": belief_without_tmdb,
        "cmu_metadata_count": int(len(cmu_df)),
        "cmu_plots_count": int(len(plots_map)),
        "master_catalog_count": int(len(master_df)),
        "exact_year_matches": exact_matches,
        "year_plus_minus_1_matches": fuzzy_matches,
        "no_cmu_match_count": no_match_count,
        "with_plot_summary_count": int(master_df["has_plot_summary"].sum())
        if not master_df.empty
        else 0,
        "missing_plot_2013_plus_count": missing_modern,
    }
    return master_df, report


def main() -> None:
    """CLI entry point to build the Master Catalog and join report."""
    parser = argparse.ArgumentParser(
        description="Build unified Master Catalog from MovieLens, Belief 2024, and CMU Summaries."
    )
    parser.add_argument(
        "--ml-movies", type=Path, required=True, help="Path to ml-latest/movies.csv"
    )
    parser.add_argument("--ml-links", type=Path, required=True, help="Path to ml-latest/links.csv")
    parser.add_argument(
        "--belief-movies",
        type=Path,
        default=None,
        help="Optional path to ml_belief_2024_data_release_2/movies.csv",
    )
    parser.add_argument(
        "--cmu-metadata", type=Path, required=True, help="Path to CMU movie.metadata.tsv"
    )
    parser.add_argument(
        "--cmu-plots", type=Path, required=True, help="Path to CMU plot_summaries.txt"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/catalog"),
        help="Output directory for master_catalog.parquet and catalog_join_report.json",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ml_df = load_movielens(args.ml_movies, args.ml_links)
    belief_df = (
        load_belief_movies(args.belief_movies, args.ml_links)
        if args.belief_movies is not None
        else None
    )
    cmu_df = load_cmu_metadata(args.cmu_metadata)
    plots_map = load_cmu_plots(args.cmu_plots)

    master_df, report = build_master_catalog(
        ml_df=ml_df,
        cmu_df=cmu_df,
        plots_map=plots_map,
        belief_df=belief_df,
    )

    parquet_path = args.out_dir / "master_catalog.parquet"
    report_path = args.out_dir / "catalog_join_report.json"

    master_df.to_parquet(parquet_path, index=False)
    report_json = json.dumps(report, indent=2, ensure_ascii=False)
    report_path.write_text(report_json, encoding="utf-8")

    print(report_json)
    print(f"Saved master catalog: {parquet_path}")


if __name__ == "__main__":
    main()
