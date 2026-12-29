"""Tier 2 Metadata & Critical Consensus Ingestion via Wikidata SPARQL.

Queries public Wikidata SPARQL (zero API key required) using the exact `wikidata` QIDs
already present on 100% of rows in `film-awards-db`, caching a clean CSV to
`data/raw/tier2_wikidata_metadata.csv`.

POINT-IN-TIME DISCIPLINE:
Only strictly release-locked film properties are extracted:
- `min_pub_date` (`P577`): Earliest release/premiere date -> release month & Q4 prestige flag.
- `duration_min` (`P2047`): Theatrical runtime in minutes.
- `original_languages` (`P364`): English vs. non-English language.
- `countries` (`P495`): US vs. international production.
- `distributors` (`P750`): Major prestige/studio campaign distributor flag.
- `rt_tomatometer` & `metacritic_score` (`P444` with `P447` reviewer): Critical review scores
  locked at theatrical release (strictly avoiding lifetime post-Oscar box office gross).
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests


SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = "awards-ml-2027/0.2 (https://github.com/jnsq4c/awards-ml-2027)"


def _sparql_post(query: str, timeout: int = 60, retries: int = 3) -> list[dict[str, Any]]:
    """Run a Wikidata SPARQL query with polite retry/backoff on transient 429/5xx."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.post(
                SPARQL_ENDPOINT,
                data={"query": query, "format": "json"},
                headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"},
                timeout=timeout,
            )
            if resp.status_code in (429, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            return list(resp.json()["results"]["bindings"])
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Wikidata SPARQL query failed after {retries} retries: {last_err}")


def _parse_score_0_100(raw_score: str, reviewer: str) -> float | None:
    """Normalize Rotten Tomatoes ('93%') or Metacritic ('84/100') score strings to 0..100."""
    s = raw_score.strip()
    m_pct = re.match(r"^(\d+(?:\.\d+)?)\s*%$", s)
    if m_pct:
        val = float(m_pct.group(1))
        return val if 0.0 <= val <= 100.0 else None

    m_frac = re.match(r"^(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)$", s)
    if m_frac:
        num, den = float(m_frac.group(1)), float(m_frac.group(2))
        if den > 0:
            val = 100.0 * num / den
            return val if 0.0 <= val <= 100.0 else None

    m_num = re.match(r"^(\d+(?:\.\d+)?)$", s)
    if m_num:
        val = float(m_num.group(1))
        if 0.0 <= val <= 10.0 and "rotten" not in reviewer.lower():
            return val * 10.0
        if 0.0 <= val <= 100.0:
            return val
    return None


def fetch_or_load_tier2_metadata(
    qids: list[str],
    cache_path: str | Path = "data/raw/tier2_wikidata_metadata.csv",
    batch_size: int = 150,
    force: bool = False,
) -> pd.DataFrame:
    """Fetch (or load cached) Tier 2 Wikidata metadata & critic scores for film QIDs."""
    dest = Path(cache_path)
    unique_qids = sorted({str(q).strip() for q in qids if pd.notna(q) and str(q).strip().startswith("Q")})

    existing_df: pd.DataFrame | None = None
    missing_qids = unique_qids
    if dest.exists() and dest.stat().st_size > 0 and not force:
        existing_df = pd.read_csv(dest)
        cached_set = set(existing_df["wikidata"].astype(str))
        missing_qids = [q for q in unique_qids if q not in cached_set]
        if not missing_qids:
            return existing_df

    meta_by_qid: dict[str, dict[str, Any]] = {
        q: {
            "wikidata": q,
            "min_pub_date": "",
            "duration_min": np.nan,
            "original_languages": "",
            "countries": "",
            "distributors": "",
            "rt_tomatometer": np.nan,
            "metacritic_score": np.nan,
        }
        for q in missing_qids
    }

    for start in range(0, len(missing_qids), batch_size):
        chunk = missing_qids[start : start + batch_size]
        values = " ".join(f"wd:{q}" for q in chunk)

        # Query 1: Release date, duration, languages, countries, distributors
        q_meta = f"""
        SELECT ?film
          (MIN(?pubDate) AS ?minPubDate)
          (SAMPLE(?dur) AS ?duration)
          (GROUP_CONCAT(DISTINCT ?langLabel; separator="|") AS ?languages)
          (GROUP_CONCAT(DISTINCT ?countryLabel; separator="|") AS ?countries)
          (GROUP_CONCAT(DISTINCT ?distLabel; separator="|") AS ?distributors)
        WHERE {{
          VALUES ?film {{ {values} }}
          OPTIONAL {{ ?film wdt:P577 ?pubDate. }}
          OPTIONAL {{ ?film wdt:P2047 ?dur. }}
          OPTIONAL {{ ?film wdt:P364 ?langItem. ?langItem rdfs:label ?langLabel. FILTER(LANG(?langLabel) = "en") }}
          OPTIONAL {{ ?film wdt:P495 ?countryItem. ?countryItem rdfs:label ?countryLabel. FILTER(LANG(?countryLabel) = "en") }}
          OPTIONAL {{ ?film wdt:P750 ?distItem. ?distItem rdfs:label ?distLabel. FILTER(LANG(?distLabel) = "en") }}
        }}
        GROUP BY ?film
        """
        for row in _sparql_post(q_meta):
            qid = row["film"]["value"].rsplit("/", 1)[-1]
            rec = meta_by_qid.get(qid)
            if rec is None:
                continue
            if "minPubDate" in row and row["minPubDate"].get("value"):
                rec["min_pub_date"] = str(row["minPubDate"]["value"])[:10]
            if "duration" in row and row["duration"].get("value"):
                try:
                    dur_val = float(row["duration"]["value"])
                    if 30.0 <= dur_val <= 400.0:
                        rec["duration_min"] = dur_val
                except ValueError:
                    pass
            if "languages" in row and row["languages"].get("value"):
                rec["original_languages"] = str(row["languages"]["value"])
            if "countries" in row and row["countries"].get("value"):
                rec["countries"] = str(row["countries"]["value"])
            if "distributors" in row and row["distributors"].get("value"):
                rec["distributors"] = str(row["distributors"]["value"])

        # Query 2: Review scores (Rotten Tomatoes Tomatometer + Metacritic Metascore)
        q_scores = f"""
        SELECT ?film ?score ?reviewerLabel ?methodLabel WHERE {{
          VALUES ?film {{ {values} }}
          ?film p:P444 ?stmt.
          ?stmt ps:P444 ?score.
          OPTIONAL {{ ?stmt pq:P447 ?rev. ?rev rdfs:label ?reviewerLabel. FILTER(LANG(?reviewerLabel) = "en") }}
          OPTIONAL {{ ?stmt pq:P459 ?meth. ?meth rdfs:label ?methodLabel. FILTER(LANG(?methodLabel) = "en") }}
        }}
        """
        for row in _sparql_post(q_scores):
            qid = row["film"]["value"].rsplit("/", 1)[-1]
            rec = meta_by_qid.get(qid)
            if rec is None:
                continue
            rev = str(row.get("reviewerLabel", {}).get("value", "")).lower()
            meth = str(row.get("methodLabel", {}).get("value", "")).lower()
            raw_score = str(row.get("score", {}).get("value", ""))
            parsed = _parse_score_0_100(raw_score, rev)
            if parsed is None:
                continue
            if "rotten tomatoes" in rev and ("tomatometer" in meth or not meth or "average" not in meth):
                if pd.isna(rec["rt_tomatometer"]):
                    rec["rt_tomatometer"] = parsed
            elif "metacritic" in rev and ("metascore" in meth or not meth):
                if pd.isna(rec["metacritic_score"]):
                    rec["metacritic_score"] = parsed

        # Polite pause between batches for Wikidata public endpoint
        time.sleep(0.4)

    new_df = pd.DataFrame(list(meta_by_qid.values()))
    if existing_df is not None:
        out_df = pd.concat([existing_df, new_df], ignore_index=True)
        out_df = out_df.drop_duplicates(subset=["wikidata"], keep="last")
    else:
        out_df = new_df

    out_df = out_df.sort_values("wikidata").reset_index(drop=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(dest, index=False)
    return out_df
