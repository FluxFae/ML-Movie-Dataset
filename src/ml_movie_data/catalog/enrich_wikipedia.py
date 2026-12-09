"""Enrich modern movies (2013+) in the Master Catalog with CC-BY-SA Wikipedia plot summaries."""

from __future__ import annotations

import argparse
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ml_movie_data.catalog.build_catalog import MODERN_PLOT_CUTOFF_YEAR, normalize_title

WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"
MEDIAWIKI_API_URL = "https://en.wikipedia.org/w/api.php"
DEFAULT_USER_AGENT = (
    "ml-movie-data/0.1.0 (https://github.com/FluxFae/ML-Movie-Dataset; MLOps portfolio)"
)

MIN_PLOT_CHARS = 120
MIN_PLOT_WORDS = 25
WIKIDATA_BATCH_SIZE = 200
MEDIAWIKI_BATCH_SIZE = 50

PLOT_SECTION_PRIORITY = (
    "plot",
    "plot summary",
    "synopsis",
    "premise",
    "storyline",
)

PostJsonFn = Callable[[str, dict[str, Any], dict[str, str] | None, float], dict[str, Any]]

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.DOTALL)
_REF_PAIR_RE = re.compile(r"<ref\b[^>]*>.*?</ref>", flags=re.DOTALL | re.IGNORECASE)
_REF_SELF_RE = re.compile(r"<ref\b[^>]*/\s*>", flags=re.IGNORECASE)
_INNERMOST_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
_WIKILINK_RE = re.compile(r"\[\[([^\[\]]+)\]\]")
_EXT_LINK_LABELED_RE = re.compile(r"\[https?://\S+\s+([^\]]+)\]")
_EXT_LINK_BARE_RE = re.compile(r"\[https?://[^\s\]]+\]")
_BOLD_ITALIC_RE = re.compile(r"'{2,5}")
_SUBHEADING_RE = re.compile(r"^={3,}\s*(.*?)\s*={3,}\s*$", flags=re.MULTILINE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_LEVEL2_HEADING_RE = re.compile(r"^==\s*([^=][^=\n]*?)\s*==\s*$", flags=re.MULTILINE)
_YEAR_SUFFIX_RE = re.compile(r"\s*\(\d{4}\)\s*$")
_FILM_DISAMBIG_RE = re.compile(r"\s*\((?:\d{4}\s+)?film\)\s*$", flags=re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def format_imdb_id(imdb_id: int) -> str:
    """Format an integer IMDb numeric identifier into canonical 'tt0000000' form."""
    if imdb_id <= 0:
        return ""
    return f"tt{imdb_id:07d}"


def compute_rating_counts(ratings_path: Path, chunksize: int = 2_000_000) -> dict[int, int]:
    """Stream MovieLens ratings.csv to compute rating counts per movieId."""
    counts: Counter[int] = Counter()
    for chunk in pd.read_csv(ratings_path, usecols=["movieId"], chunksize=chunksize):
        value_counts = chunk["movieId"].dropna().astype(int).value_counts()
        for movie_id, count in value_counts.items():
            counts[int(movie_id)] += int(count)
    return dict(counts)


def select_enrichment_candidates(
    catalog_df: pd.DataFrame,
    rating_counts: dict[int, int],
    *,
    min_year: int = MODERN_PLOT_CUTOFF_YEAR,
    top_n: int | None = 3000,
) -> pd.DataFrame:
    """Select modern movies missing plot summaries, ranked by rating count descending."""
    df = catalog_df.copy()
    df["rating_count"] = df["movielens_id"].map(lambda mid: int(rating_counts.get(int(mid), 0)))
    mask = (df["year"] >= min_year) & (~df["has_plot_summary"].astype(bool))
    candidates = df.loc[mask].sort_values(
        by=["rating_count", "year", "movielens_id"],
        ascending=[False, False, True],
    )
    if top_n is not None and top_n > 0:
        candidates = candidates.head(top_n)
    return candidates.reset_index(drop=True)


def load_cache(cache_path: Path) -> dict[int, dict[str, Any]]:
    """Load incremental JSONL cache keyed by tmdb_id (latest record wins)."""
    if not cache_path.exists():
        return {}
    cache: dict[int, dict[str, Any]] = {}
    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            cache[int(record["tmdb_id"])] = record
    return cache


def append_cache_records(cache_path: Path, records: list[dict[str, Any]]) -> None:
    """Append enrichment cache records to JSONL and flush immediately."""
    if not records:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def _strip_prefixed_wikilinks(
    text: str,
    prefixes: tuple[str, ...] = ("file:", "image:", "category:"),
) -> str:
    """Remove [[File:...]], [[Image:...]], and [[Category:...]] links including nested brackets."""
    result: list[str] = []
    idx = 0
    length = len(text)
    lower_text = text.lower()

    while idx < length:
        if text[idx : idx + 2] == "[[":
            after_open = lower_text[idx + 2 :].lstrip()
            if any(after_open.startswith(prefix) for prefix in prefixes):
                depth = 1
                cursor = idx + 2
                while cursor < length and depth > 0:
                    if text[cursor : cursor + 2] == "[[":
                        depth += 1
                        cursor += 2
                    elif text[cursor : cursor + 2] == "]]":
                        depth -= 1
                        cursor += 2
                    else:
                        cursor += 1
                idx = cursor
                continue
        result.append(text[idx])
        idx += 1

    return "".join(result)


def clean_wikitext(raw: str) -> str:
    """Strip MediaWiki markup, references, templates, and HTML into clean prose."""
    if not raw:
        return ""

    text = _HTML_COMMENT_RE.sub("", raw)
    text = _REF_PAIR_RE.sub("", text)
    text = _REF_SELF_RE.sub("", text)

    # Preserve common inline character/language templates before stripping general templates.
    text = re.sub(r"\{\{\s*nbsp\s*\}\}", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\{\{\s*'\s*\}\}", "'", text)
    text = re.sub(r"\{\{\s*(?:ndash|endash)\s*\}\}", "–", text, flags=re.IGNORECASE)
    text = re.sub(r"\{\{\s*(?:mdash|emdash)\s*\}\}", "—", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\{\{\s*nihongo\s*\|\s*([^|}]+?)(?:\s*\|[^}]*)?\}\}",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\{\{\s*lang(?:-[a-z-]+)?\s*\|\s*(?:[a-z-]+\s*\|\s*)?([^|}]+?)(?:\s*\|[^}]*)?\}\}",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )

    for _ in range(25):
        updated = _INNERMOST_TEMPLATE_RE.sub("", text)
        if updated == text:
            break
        text = updated

    text = _strip_prefixed_wikilinks(text)

    def _replace_wikilink(match: re.Match[str]) -> str:
        inner = match.group(1)
        if "|" in inner:
            return inner.split("|")[-1]
        return inner

    for _ in range(5):
        updated = _WIKILINK_RE.sub(_replace_wikilink, text)
        if updated == text:
            break
        text = updated

    text = _EXT_LINK_LABELED_RE.sub(r"\1", text)
    text = _EXT_LINK_BARE_RE.sub("", text)
    text = _BOLD_ITALIC_RE.sub("", text)
    text = _SUBHEADING_RE.sub(r"\1", text)
    text = _HTML_TAG_RE.sub("", text)
    text = html.unescape(text)

    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()
    return cleaned


def extract_plot_from_wikitext(wikitext: str) -> tuple[str, str]:
    """Extract and clean the highest-priority plot section from Wikipedia wikitext."""
    if not wikitext:
        return "", ""

    matches = list(_LEVEL2_HEADING_RE.finditer(wikitext))
    if not matches:
        return "", ""

    sections: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        heading = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(wikitext)
        sections.append((heading, wikitext[start:end]))

    by_normalized: dict[str, tuple[str, str]] = {}
    for heading, body in sections:
        key = heading.lower()
        if key not in by_normalized:
            by_normalized[key] = (heading, body)

    for target_heading in PLOT_SECTION_PRIORITY:
        if target_heading in by_normalized:
            original_heading, raw_body = by_normalized[target_heading]
            cleaned = clean_wikitext(raw_body)
            if len(cleaned) >= MIN_PLOT_CHARS and len(cleaned.split()) >= MIN_PLOT_WORDS:
                return original_heading, cleaned

    return "", ""


class HttpJsonClient:
    """Polite stdlib HTTP POST JSON client with rate limiting and retry backoff."""

    def __init__(
        self,
        *,
        user_agent: str = DEFAULT_USER_AGENT,
        delay_seconds: float = 0.5,
        max_retries: int = 4,
    ) -> None:
        self.user_agent = user_agent
        self.delay_seconds = delay_seconds
        self.max_retries = max_retries
        self._last_request_ts = 0.0

    def _throttle(self) -> None:
        if self.delay_seconds <= 0:
            return
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.delay_seconds:
            time.sleep(self.delay_seconds - elapsed)

    def post_json(
        self,
        url: str,
        data: dict[str, Any],
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """Execute form-encoded POST request returning parsed JSON with retries."""
        encoded = urllib.parse.urlencode(data).encode("utf-8")
        req_headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
        }
        if headers:
            req_headers.update(headers)

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            request = urllib.request.Request(url, data=encoded, headers=req_headers, method="POST")
            self._last_request_ts = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    payload = response.read().decode("utf-8")
                    return dict(json.loads(payload))
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    wait = (
                        float(retry_after)
                        if retry_after and retry_after.isdigit()
                        else min(30.0, (2**attempt) * max(0.5, self.delay_seconds))
                    )
                    time.sleep(wait)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(min(15.0, (2**attempt) * max(0.5, self.delay_seconds)))
                    continue
                raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Unexpected HTTP client exit")


def _query_wikidata_property_batch(
    prop_id: str,
    values: list[str],
    *,
    post_json: PostJsonFn,
) -> dict[str, str]:
    """Query Wikidata SPARQL for English Wikipedia titles given an external ID property."""
    if not values:
        return {}
    escaped_values = " ".join(f'"{val}"' for val in values)
    sparql = (
        "SELECT ?extId ?articleTitle WHERE {\n"
        f"  VALUES ?extId {{ {escaped_values} }}\n"
        f"  ?item wdt:{prop_id} ?extId .\n"
        "  ?article schema:about ?item ;\n"
        "           schema:isPartOf <https://en.wikipedia.org/> ;\n"
        "           schema:name ?articleTitle .\n"
        "}"
    )
    response = post_json(
        WIKIDATA_SPARQL_URL,
        {"query": sparql, "format": "json"},
        {"Accept": "application/sparql-results+json"},
        45.0,
    )
    resolved: dict[str, str] = {}
    bindings = response.get("results", {}).get("bindings", [])
    for row in bindings:
        ext_id = row.get("extId", {}).get("value", "")
        article_title = row.get("articleTitle", {}).get("value", "")
        if ext_id and article_title and ext_id not in resolved:
            resolved[ext_id] = article_title
    return resolved


def resolve_titles_via_wikidata(
    imdb_ids: list[str],
    tmdb_ids: list[int],
    *,
    post_json: PostJsonFn,
) -> tuple[dict[str, str], dict[int, str]]:
    """Resolve English Wikipedia article titles in batches via Wikidata P345 and P4947."""
    imdb_map: dict[str, str] = {}
    unique_imdb = [val for val in dict.fromkeys(imdb_ids) if val]
    for idx in range(0, len(unique_imdb), WIKIDATA_BATCH_SIZE):
        batch = unique_imdb[idx : idx + WIKIDATA_BATCH_SIZE]
        imdb_map.update(_query_wikidata_property_batch("P345", batch, post_json=post_json))

    tmdb_map: dict[int, str] = {}
    unique_tmdb = [str(val) for val in dict.fromkeys(tmdb_ids) if val > 0]
    for idx in range(0, len(unique_tmdb), WIKIDATA_BATCH_SIZE):
        batch = unique_tmdb[idx : idx + WIKIDATA_BATCH_SIZE]
        raw_hits = _query_wikidata_property_batch("P4947", batch, post_json=post_json)
        for key, title in raw_hits.items():
            if key.isdigit():
                tmdb_map[int(key)] = title

    return imdb_map, tmdb_map


def resolve_title_via_mediawiki_search(
    title: str,
    year: int,
    *,
    post_json: PostJsonFn,
) -> str | None:
    """Fallback MediaWiki search constrained strictly to matching film title and year."""
    clean_query_title = _YEAR_SUFFIX_RE.sub("", title).strip()
    target_norm = normalize_title(clean_query_title)
    if not target_norm:
        return None

    response = post_json(
        MEDIAWIKI_API_URL,
        {
            "action": "query",
            "list": "search",
            "srsearch": f'"{clean_query_title}" {year} film',
            "srlimit": 3,
            "format": "json",
            "formatversion": 2,
        },
        None,
        30.0,
    )
    hits = response.get("query", {}).get("search", [])
    year_str = str(year)

    for hit in hits:
        candidate_title = str(hit.get("title", "")).strip()
        if not candidate_title:
            continue
        stripped_candidate = _FILM_DISAMBIG_RE.sub("", candidate_title).strip()
        if normalize_title(stripped_candidate) != target_norm:
            continue

        snippet_clean = _HTML_TAG_RE.sub(" ", str(hit.get("snippet", "")))
        haystack = f"{candidate_title} {snippet_clean}".lower()
        if "film" in haystack and (year_str in haystack or str(year - 1) in haystack):
            return candidate_title

    return None


def _resolve_redirect_target(
    title: str,
    norm_map: dict[str, str],
    redir_map: dict[str, str],
) -> str:
    current = norm_map.get(title, title)
    visited: set[str] = set()
    while current in redir_map and current not in visited:
        visited.add(current)
        current = redir_map[current]
    return current


def fetch_wikipedia_pages_batch(
    titles: list[str],
    *,
    post_json: PostJsonFn,
) -> dict[str, dict[str, Any]]:
    """Fetch wikitext, pageid, revid, and canonical URL for up to 50 titles per request."""
    unique_titles = [title for title in dict.fromkeys(titles) if title]
    results: dict[str, dict[str, Any]] = {}

    for idx in range(0, len(unique_titles), MEDIAWIKI_BATCH_SIZE):
        batch = unique_titles[idx : idx + MEDIAWIKI_BATCH_SIZE]
        response = post_json(
            MEDIAWIKI_API_URL,
            {
                "action": "query",
                "format": "json",
                "formatversion": 2,
                "redirects": 1,
                "prop": "revisions|info",
                "rvprop": "ids|content",
                "rvslots": "main",
                "inprop": "url",
                "titles": "|".join(batch),
            },
            None,
            45.0,
        )
        query = response.get("query", {})
        norm_map = {item["from"]: item["to"] for item in query.get("normalized", [])}
        redir_map = {item["from"]: item["to"] for item in query.get("redirects", [])}

        pages_by_title: dict[str, dict[str, Any]] = {}
        for page in query.get("pages", []):
            page_title = str(page.get("title", ""))
            if not page_title or page.get("missing"):
                continue
            revisions = page.get("revisions", [])
            if not revisions:
                continue
            rev = revisions[0]
            slot_main = rev.get("slots", {}).get("main", {})
            wikitext = str(slot_main.get("content", rev.get("content", "")) or "")
            pages_by_title[page_title] = {
                "pageid": int(page["pageid"]),
                "title": page_title,
                "fullurl": str(page.get("fullurl", "")),
                "revid": int(rev["revid"]),
                "wikitext": wikitext,
            }

        for input_title in batch:
            resolved_title = _resolve_redirect_target(input_title, norm_map, redir_map)
            if resolved_title in pages_by_title:
                results[input_title] = pages_by_title[resolved_title]

    return results


def _build_cache_record(
    candidate: dict[str, Any],
    *,
    status: str,
    resolution_method: str,
    retrieved_at: str,
    page: dict[str, Any] | None = None,
    plot_section: str = "",
    plot_summary: str = "",
    error: str = "",
) -> dict[str, Any]:
    return {
        "tmdb_id": int(candidate["tmdb_id"]),
        "movielens_id": int(candidate["movielens_id"]),
        "title": str(candidate["title"]),
        "year": int(candidate["year"]),
        "imdb_id_str": str(candidate["imdb_id_str"]),
        "status": status,
        "resolution_method": resolution_method,
        "wikipedia_title": str(page["title"]) if page else "",
        "wikipedia_page_id": int(page["pageid"]) if page else None,
        "wikipedia_rev_id": int(page["revid"]) if page else None,
        "wikipedia_url": str(page["fullurl"]) if page else "",
        "plot_section": plot_section,
        "plot_summary": plot_summary,
        "plot_retrieved_at": retrieved_at if status == "found" else "",
        "error": error,
    }


def _apply_cached_enrichment(
    catalog_df: pd.DataFrame,
    rating_counts: dict[int, int],
    cache: dict[int, dict[str, Any]],
) -> pd.DataFrame:
    """Return enriched DataFrame, never overwriting existing CMU plot summaries."""
    df = catalog_df.copy()
    df["rating_count"] = (
        df["movielens_id"].map(lambda mid: int(rating_counts.get(int(mid), 0))).astype("int64")
    )
    df["wikipedia_title"] = ""
    df["wikipedia_page_id"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df["wikipedia_rev_id"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df["wikipedia_url"] = ""
    df["plot_retrieved_at"] = ""

    for idx in df.index:
        if bool(df.at[idx, "has_plot_summary"]):
            continue
        tmdb_id = int(df.at[idx, "tmdb_id"])
        cached = cache.get(tmdb_id)
        if not cached or cached.get("status") != "found":
            continue
        plot_text = str(cached.get("plot_summary", "")).strip()
        if not plot_text:
            continue

        df.at[idx, "has_plot_summary"] = True
        df.at[idx, "plot_source"] = "wikipedia"
        df.at[idx, "plot_license"] = "CC-BY-SA-4.0"
        df.at[idx, "plot_summary"] = plot_text
        df.at[idx, "wikipedia_title"] = str(cached.get("wikipedia_title", ""))
        if cached.get("wikipedia_page_id") is not None:
            df.at[idx, "wikipedia_page_id"] = int(cached["wikipedia_page_id"])
        if cached.get("wikipedia_rev_id") is not None:
            df.at[idx, "wikipedia_rev_id"] = int(cached["wikipedia_rev_id"])
        df.at[idx, "wikipedia_url"] = str(cached.get("wikipedia_url", ""))
        df.at[idx, "plot_retrieved_at"] = str(cached.get("plot_retrieved_at", ""))

    df["has_plot_summary"] = df["has_plot_summary"].astype(bool)
    return df


def _summarize_plot_lengths(series: pd.Series) -> dict[str, float | int]:
    if series.empty:
        return {"min_chars": 0, "median_chars": 0, "mean_chars": 0.0, "max_chars": 0}
    lengths = series.astype(str).str.len()
    return {
        "min_chars": int(lengths.min()),
        "median_chars": int(lengths.median()),
        "mean_chars": round(float(lengths.mean()), 1),
        "max_chars": int(lengths.max()),
    }


def enrich_catalog_with_wikipedia(
    catalog_df: pd.DataFrame,
    rating_counts: dict[int, int],
    *,
    cache_path: Path,
    post_json: PostJsonFn,
    min_year: int = MODERN_PLOT_CUTOFF_YEAR,
    top_n: int | None = 3000,
    enable_search_fallback: bool = True,
    retry_missing: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run incremental Wikipedia CC-BY-SA plot enrichment for top-rated modern movies."""
    cache = load_cache(cache_path)
    candidates_df = select_enrichment_candidates(
        catalog_df,
        rating_counts,
        min_year=min_year,
        top_n=top_n,
    )

    pending: list[dict[str, Any]] = []
    skipped_cached = 0
    for row in candidates_df.itertuples(index=False):
        tmdb_id = int(row.tmdb_id)
        existing = cache.get(tmdb_id)
        if existing is not None:
            status = existing.get("status")
            if status == "found" or (status != "error" and not retry_missing):
                skipped_cached += 1
                continue
        pending.append(
            {
                "tmdb_id": tmdb_id,
                "movielens_id": int(row.movielens_id),
                "title": str(row.title),
                "year": int(row.year),
                "imdb_id_str": format_imdb_id(int(row.imdb_id)),
            }
        )

    fetched_this_run = 0
    for start in range(0, len(pending), MEDIAWIKI_BATCH_SIZE):
        batch = pending[start : start + MEDIAWIKI_BATCH_SIZE]
        imdb_list = [item["imdb_id_str"] for item in batch if item["imdb_id_str"]]
        imdb_map, _ = resolve_titles_via_wikidata(imdb_list, [], post_json=post_json)

        unresolved_tmdb = [item["tmdb_id"] for item in batch if item["imdb_id_str"] not in imdb_map]
        tmdb_map: dict[int, str] = {}
        if unresolved_tmdb:
            _, tmdb_map = resolve_titles_via_wikidata([], unresolved_tmdb, post_json=post_json)

        resolved_titles: dict[int, tuple[str, str]] = {}
        for item in batch:
            imdb_str = item["imdb_id_str"]
            tmdb_id = item["tmdb_id"]
            if imdb_str and imdb_str in imdb_map:
                resolved_titles[tmdb_id] = (imdb_map[imdb_str], "wikidata_imdb")
            elif tmdb_id in tmdb_map:
                resolved_titles[tmdb_id] = (tmdb_map[tmdb_id], "wikidata_tmdb")
            elif enable_search_fallback:
                try:
                    found_title = resolve_title_via_mediawiki_search(
                        item["title"],
                        item["year"],
                        post_json=post_json,
                    )
                except Exception as exc:
                    resolved_titles[tmdb_id] = (f"__ERROR__:{exc}", "error")
                    continue
                if found_title:
                    resolved_titles[tmdb_id] = (found_title, "mediawiki_search")

        titles_to_fetch = [
            title for title, method in resolved_titles.values() if method != "error" and title
        ]
        pages_by_title: dict[str, dict[str, Any]] = {}
        batch_error = ""
        if titles_to_fetch:
            try:
                pages_by_title = fetch_wikipedia_pages_batch(
                    titles_to_fetch,
                    post_json=post_json,
                )
            except Exception as exc:
                batch_error = str(exc)

        retrieved_at = datetime.now(UTC).isoformat()
        batch_records: list[dict[str, Any]] = []
        for item in batch:
            tmdb_id = item["tmdb_id"]
            if tmdb_id not in resolved_titles:
                record = _build_cache_record(
                    item,
                    status="no_wikipedia_page",
                    resolution_method="none",
                    retrieved_at=retrieved_at,
                )
            else:
                wiki_title, method = resolved_titles[tmdb_id]
                if method == "error":
                    record = _build_cache_record(
                        item,
                        status="error",
                        resolution_method="none",
                        retrieved_at=retrieved_at,
                        error=wiki_title.removeprefix("__ERROR__:"),
                    )
                elif batch_error:
                    record = _build_cache_record(
                        item,
                        status="error",
                        resolution_method=method,
                        retrieved_at=retrieved_at,
                        error=batch_error,
                    )
                else:
                    page = pages_by_title.get(wiki_title)
                    if not page:
                        record = _build_cache_record(
                            item,
                            status="no_wikipedia_page",
                            resolution_method=method,
                            retrieved_at=retrieved_at,
                        )
                    else:
                        section_name, cleaned_plot = extract_plot_from_wikitext(page["wikitext"])
                        if cleaned_plot:
                            record = _build_cache_record(
                                item,
                                status="found",
                                resolution_method=method,
                                retrieved_at=retrieved_at,
                                page=page,
                                plot_section=section_name,
                                plot_summary=cleaned_plot,
                            )
                        else:
                            record = _build_cache_record(
                                item,
                                status="no_plot_section",
                                resolution_method=method,
                                retrieved_at=retrieved_at,
                                page=page,
                            )
            cache[tmdb_id] = record
            batch_records.append(record)

        append_cache_records(cache_path, batch_records)
        fetched_this_run += len(batch_records)

    enriched_df = _apply_cached_enrichment(catalog_df, rating_counts, cache)

    candidate_ids = set(candidates_df["tmdb_id"].astype(int))
    candidate_records = [cache[tid] for tid in candidate_ids if tid in cache]
    status_counts = Counter(rec.get("status", "unknown") for rec in candidate_records)
    method_counts = Counter(
        rec.get("resolution_method", "none")
        for rec in candidate_records
        if rec.get("status") == "found"
    )

    modern_before = catalog_df[catalog_df["year"] >= min_year]
    modern_after = enriched_df[enriched_df["year"] >= min_year]
    wiki_plots = enriched_df.loc[enriched_df["plot_source"] == "wikipedia", "plot_summary"]

    report: dict[str, Any] = {
        "min_year": min_year,
        "top_n_requested": top_n if top_n and top_n > 0 else "all",
        "candidates_selected": int(len(candidates_df)),
        "skipped_cached": skipped_cached,
        "fetched_this_run": fetched_this_run,
        "candidate_status_counts": dict(status_counts),
        "found_resolution_methods": dict(method_counts),
        "catalog_total": int(len(enriched_df)),
        "total_plots_before": int(catalog_df["has_plot_summary"].astype(bool).sum()),
        "total_plots_after": int(enriched_df["has_plot_summary"].astype(bool).sum()),
        "cmu_plots_count": int((enriched_df["plot_source"] == "cmu").sum()),
        "wikipedia_plots_count": int((enriched_df["plot_source"] == "wikipedia").sum()),
        "modern_total_count": int(len(modern_after)),
        "modern_plots_before": int(modern_before["has_plot_summary"].astype(bool).sum()),
        "modern_plots_after": int(modern_after["has_plot_summary"].astype(bool).sum()),
        "wikipedia_plot_length_stats": _summarize_plot_lengths(wiki_plots),
    }
    return enriched_df, report


def main() -> None:
    """CLI entry point for Wikipedia CC-BY-SA plot enrichment."""
    parser = argparse.ArgumentParser(
        description="Enrich modern movies in Master Catalog with Wikipedia CC-BY-SA plots."
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("artifacts/catalog/master_catalog.parquet"),
        help="Path to base master_catalog.parquet",
    )
    parser.add_argument(
        "--ratings",
        type=Path,
        default=Path("data/ml-latest/ratings.csv"),
        help="Path to MovieLens ratings.csv for popularity ranking",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("artifacts/catalog/wikipedia_plot_cache.jsonl"),
        help="Path to incremental JSONL Wikipedia cache",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/catalog"),
        help="Output directory for master_catalog_enriched.parquet and JSON report",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=3000,
        help="Maximum number of top-rated modern missing-plot movies to enrich (0 = all)",
    )
    parser.add_argument(
        "--min-year",
        type=int,
        default=MODERN_PLOT_CUTOFF_YEAR,
        help="Minimum release year for Wikipedia enrichment",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=0.5,
        help="Minimum delay between Wikimedia API requests",
    )
    parser.add_argument(
        "--no-search-fallback",
        action="store_true",
        help="Disable MediaWiki search fallback when Wikidata IDs have no sitelink",
    )
    parser.add_argument(
        "--retry-missing",
        action="store_true",
        help="Retry previously cached non-found entries (no_wikipedia_page / no_plot_section)",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    catalog_df = pd.read_parquet(args.catalog)
    rating_counts = compute_rating_counts(args.ratings)
    client = HttpJsonClient(delay_seconds=args.delay_seconds)

    enriched_df, report = enrich_catalog_with_wikipedia(
        catalog_df,
        rating_counts,
        cache_path=args.cache,
        post_json=client.post_json,
        min_year=args.min_year,
        top_n=args.top_n if args.top_n > 0 else None,
        enable_search_fallback=not args.no_search_fallback,
        retry_missing=args.retry_missing,
    )

    out_parquet = args.out_dir / "master_catalog_enriched.parquet"
    out_report = args.out_dir / "wikipedia_enrichment_report.json"

    enriched_df.to_parquet(out_parquet, index=False)
    report_json = json.dumps(report, indent=2, ensure_ascii=False)
    out_report.write_text(report_json, encoding="utf-8")

    print(report_json)
    print(f"Saved enriched catalog: {out_parquet}")


if __name__ == "__main__":
    main()
