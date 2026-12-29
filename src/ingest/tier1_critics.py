"""Tier 1 Precursor Ingestion: Strictly Pre-Ballot-Lock December Critics' Awards.

Fetches historical (1956–2026) and current-season (Dec 2026) December critics'
precursors directly from the public Wikipedia API and caches a clean, offline-reproducible
CSV to `data/raw/tier1_critics_precursors.csv`.

POINT-IN-TIME ZERO-LEAKAGE FIREWALL:
- **NYFCC** (New York Film Critics Circle): Announced early December -> strictly < Jan 2.
- **LAFCA** (Los Angeles Film Critics Association): Announced early December -> strictly < Jan 2.
- **NBR** (National Board of Review): Announced early December -> strictly < Jan 2.
- **Critics' Choice Awards (CCA)**: **NOMINATIONS ONLY** (announced early December).
  CCA winners resolve Jan 3+ (AFTER the Jan 2 KPMG Golden Globes ballot lock), so this
  module NEVER records winner status for CCA—every CCA row is strictly `status="nominated"`.
- **NSFC** (National Society of Film Critics) resolves in early January and is EXCLUDED.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pandas as pd
import requests


WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "awards-ml-2027/0.2 (https://github.com/jnsq4c/awards-ml-2027)"

# (group_key, award_role, wikipedia_page, nominations_only)
# award_role in {"film", "director", "actor", "actress", "lead_performance", "top_ten"}
TIER1_PAGES: list[tuple[str, str, str, bool]] = [
    # NYFCC (December winners)
    ("nyfcc", "film", "New_York_Film_Critics_Circle_Award_for_Best_Film", False),
    ("nyfcc", "director", "New_York_Film_Critics_Circle_Award_for_Best_Director", False),
    ("nyfcc", "actor", "New_York_Film_Critics_Circle_Award_for_Best_Actor", False),
    ("nyfcc", "actress", "New_York_Film_Critics_Circle_Award_for_Best_Actress", False),
    # LAFCA (December winners; switched from Actor/Actress to gender-neutral Lead Performance in 2022)
    ("lafca", "film", "Los_Angeles_Film_Critics_Association_Award_for_Best_Film", False),
    ("lafca", "director", "Los_Angeles_Film_Critics_Association_Award_for_Best_Director", False),
    ("lafca", "actor", "Los_Angeles_Film_Critics_Association_Award_for_Best_Actor", False),
    ("lafca", "actress", "Los_Angeles_Film_Critics_Association_Award_for_Best_Actress", False),
    (
        "lafca",
        "lead_performance",
        "Los_Angeles_Film_Critics_Association_Award_for_Best_Lead_Performance",
        False,
    ),
    # NBR (December winners + Top Ten Films)
    ("nbr", "film", "National_Board_of_Review_Award_for_Best_Film", False),
    ("nbr", "director", "National_Board_of_Review_Award_for_Best_Director", False),
    ("nbr", "actor", "National_Board_of_Review_Award_for_Best_Actor", False),
    ("nbr", "actress", "National_Board_of_Review_Award_for_Best_Actress", False),
    ("nbr", "top_ten", "National_Board_of_Review:_Top_Ten_Films", False),
    # Critics' Choice Movie Awards — STRICTLY NOMINATIONS ONLY (winners are Jan 3+ post-lock!)
    ("cca", "film", "Critics'_Choice_Movie_Award_for_Best_Picture", True),
    ("cca", "director", "Critics'_Choice_Movie_Award_for_Best_Director", True),
    ("cca", "actor", "Critics'_Choice_Movie_Award_for_Best_Actor", True),
    ("cca", "actress", "Critics'_Choice_Movie_Award_for_Best_Actress", True),
]

YEAR_RE = re.compile(r"\b(19[3-9]\d|20[0-2]\d)\b")


class _WikiTableParser(HTMLParser):
    """Lightweight stdlib HTML parser extracting wikitable rows with rowspan & link metadata."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[dict[str, Any]]]] = []
        self._in_wikitable = False
        self._table_depth = 0
        self._cur_table: list[list[dict[str, Any]]] = []
        self._cur_row: list[dict[str, Any]] | None = None
        self._cur_cell: dict[str, Any] | None = None
        self._in_sup = False
        self._in_style_or_script = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag in ("style", "script"):
            self._in_style_or_script = True
            return
        if tag == "sup":
            self._in_sup = True
            return
        if tag == "table":
            cls = attr_map.get("class") or ""
            if not self._in_wikitable and "wikitable" in cls:
                self._in_wikitable = True
                self._table_depth = 1
                self._cur_table = []
            elif self._in_wikitable:
                self._table_depth += 1
        elif self._in_wikitable and self._table_depth == 1:
            if tag == "tr":
                self._cur_row = []
            elif tag in ("td", "th") and self._cur_row is not None:
                rowspan_raw = attr_map.get("rowspan") or "1"
                m = re.search(r"\d+", rowspan_raw)
                rowspan = int(m.group(0)) if m else 1
                style = (attr_map.get("style") or "").lower()
                bgcolor = (attr_map.get("bgcolor") or "").lower()
                self._cur_cell = {
                    "text_parts": [],
                    "links": [],
                    "rowspan": max(1, rowspan),
                    "is_header": tag == "th",
                    "has_highlight": (
                        "faeb86" in style
                        or "b0c4de" in style
                        or "ffff99" in style
                        or "faeb86" in bgcolor
                        or "b0c4de" in bgcolor
                    ),
                    "has_bold": False,
                }
            elif tag in ("b", "strong") and self._cur_cell is not None:
                self._cur_cell["has_bold"] = True
            elif tag == "a" and self._cur_cell is not None and not self._in_sup:
                href = attr_map.get("href") or ""
                title = attr_map.get("title") or ""
                if href.startswith("/wiki/") and not href.startswith("/wiki/File:"):
                    self._cur_cell["links"].append(title)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("style", "script"):
            self._in_style_or_script = False
            return
        if tag == "sup":
            self._in_sup = False
            return
        if tag == "table" and self._in_wikitable:
            self._table_depth -= 1
            if self._table_depth == 0:
                self._in_wikitable = False
                self.tables.append(self._cur_table)
                self._cur_table = []
        elif self._in_wikitable and self._table_depth == 1:
            if tag in ("td", "th") and self._cur_cell is not None and self._cur_row is not None:
                text = " ".join("".join(self._cur_cell["text_parts"]).split())
                self._cur_cell["text"] = text
                del self._cur_cell["text_parts"]
                self._cur_row.append(self._cur_cell)
                self._cur_cell = None
            elif tag == "tr" and self._cur_row is not None:
                if self._cur_row:
                    self._cur_table.append(self._cur_row)
                self._cur_row = None

    def handle_data(self, data: str) -> None:
        if self._cur_cell is not None and not self._in_sup and not self._in_style_or_script:
            self._cur_cell["text_parts"].append(data)


def _expand_rowspans(raw_rows: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    """Expand HTML `rowspan` cells so every row has aligned columns."""
    expanded: list[list[dict[str, Any]]] = []
    # active_spans[col_idx] = (remaining_rows, cell_dict)
    active_spans: dict[int, tuple[int, dict[str, Any]]] = {}

    for row in raw_rows:
        out_row: list[dict[str, Any]] = []
        col_idx = 0
        raw_iter = iter(row)

        while True:
            if col_idx in active_spans:
                rem, cell = active_spans[col_idx]
                out_row.append(cell)
                if rem <= 1:
                    del active_spans[col_idx]
                else:
                    active_spans[col_idx] = (rem - 1, cell)
                col_idx += 1
            else:
                try:
                    cell = next(raw_iter)
                except StopIteration:
                    break
                out_row.append(cell)
                rs = cell.get("rowspan", 1)
                if rs > 1:
                    active_spans[col_idx] = (rs - 1, cell)
                col_idx += 1

        # Drain any trailing spans to the right
        while col_idx in active_spans:
            rem, cell = active_spans[col_idx]
            out_row.append(cell)
            if rem <= 1:
                del active_spans[col_idx]
            else:
                active_spans[col_idx] = (rem - 1, cell)
            col_idx += 1

        expanded.append(out_row)
    return expanded


def _fetch_page_html(page: str, timeout: int = 30) -> str:
    resp = requests.get(
        WIKIPEDIA_API,
        params={"action": "parse", "page": page, "prop": "text", "format": "json"},
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        raise ValueError(f"Wikipedia API error for {page}: {data['error']}")
    return str(data["parse"]["text"]["*"])


def _fetch_page_wikitext(page: str, timeout: int = 30) -> str:
    resp = requests.get(
        WIKIPEDIA_API,
        params={"action": "parse", "page": page, "prop": "wikitext", "format": "json"},
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
    )
    resp.raise_for_status()
    return str(resp.json()["parse"]["wikitext"]["*"])


def _parse_nbr_top_ten(wikitext: str) -> list[dict[str, Any]]:
    """Parse `National_Board_of_Review:_Top_Ten_Films` bulleted year lists."""
    records: list[dict[str, Any]] = []
    current_year: int | None = None
    link_re = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")

    for line in wikitext.splitlines():
        stripped = line.strip()
        # Year headers look like `{{Anchor|2026}}'''2026:'''` or `'''2019:'''` or `=== 2010 ===`
        if not stripped.startswith("*"):
            m_yr = re.search(r"(?:Anchor\||'''|==\s*)(19[3-9]\d|20[0-2]\d)\b", stripped)
            if m_yr:
                current_year = int(m_yr.group(1))
            continue

        if current_year is None or current_year < 1955:
            continue

        # Bullet item: `* ''[[Project Hail Mary (film)|Project Hail Mary]]''`
        m_link = link_re.search(stripped)
        if m_link:
            wiki_title = m_link.group(1).strip()
            display = (m_link.group(2) or m_link.group(1)).strip()
            display = display.replace("''", "").strip()
            records.append(
                {
                    "award_group": "nbr",
                    "award_role": "top_ten",
                    "award_year": current_year,
                    "status": "won",
                    "entity_text": display,
                    "entity_wiki": wiki_title,
                    "film_text": display,
                    "film_wiki": wiki_title,
                }
            )
    return records


def _parse_award_tables(
    html_text: str,
    group_key: str,
    award_role: str,
    nominations_only: bool,
) -> list[dict[str, Any]]:
    """Parse all wikitables on an award Wikipedia page into structured rows."""
    parser = _WikiTableParser()
    parser.feed(html_text)

    records: list[dict[str, Any]] = []
    for table in parser.tables:
        if len(table) < 2:
            continue
        expanded = _expand_rowspans(table)
        header_texts = [c["text"].lower() for c in expanded[0]]

        # Locate year, film, and person columns by header keywords
        year_col = next((i for i, h in enumerate(header_texts) if "year" in h), 0)
        film_col = next(
            (i for i, h in enumerate(header_texts) if any(k in h for k in ("film", "winner", "movie"))),
            None,
        )
        person_col = next(
            (
                i
                for i, h in enumerate(header_texts)
                if any(k in h for k in ("actor", "actress", "director", "performer", "winner"))
            ),
            None,
        )

        # Skip non-award summary tables (e.g., "Multiple wins" or "Statistics" tables)
        if not any("year" in h for h in header_texts):
            continue

        # Disambiguate when header says "Winner"
        if award_role == "film":
            if film_col is None and len(header_texts) > 1:
                film_col = 1
            person_col = None
        else:
            # For director/actor/actress/lead_performance:
            # Person is usually col 1, film is the column mentioning "film" (often col 2 or 3)
            if person_col is None or person_col == year_col:
                person_col = 1 if len(header_texts) > 1 else None
            # Find explicit "film" column distinct from person_col
            explicit_film = next(
                (i for i, h in enumerate(header_texts) if "film" in h and i != person_col),
                None,
            )
            film_col = explicit_film if explicit_film is not None else (
                2 if len(header_texts) > 2 else None
            )

        for row in expanded[1:]:
            if year_col >= len(row):
                continue
            yr_match = YEAR_RE.search(row[year_col]["text"])
            if not yr_match:
                continue
            award_year = int(yr_match.group(1))
            if award_year < 1955:
                continue

            # For LAFCA Best Lead Performance (2022+), rows with yellow highlight (#FAEB86)
            # are winners and unhighlighted rows are runners-up. Keep winners + runners-up clearly!
            if nominations_only:
                # FIREWALL: Critics' Choice NEVER records winner status (only nominations!)
                status = "nominated"
            elif group_key == "lafca" and award_role == "lead_performance":
                is_win = any(c.get("has_highlight") or c.get("has_bold") for c in row[1:])
                status = "won" if is_win else "runner_up"
            else:
                status = "won"

            film_text = ""
            film_wiki = ""
            if film_col is not None and film_col < len(row):
                fc = row[film_col]
                film_text = re.sub(r"[‡†§≈*#]+", "", fc["text"]).strip()
                film_wiki = fc["links"][0] if fc["links"] else ""

            entity_text = film_text
            entity_wiki = film_wiki
            if person_col is not None and person_col < len(row):
                pc = row[person_col]
                entity_text = re.sub(r"[‡†§≈*#]+", "", pc["text"]).strip()
                entity_wiki = pc["links"][0] if pc["links"] else ""

            if not entity_text and not film_text:
                continue

            records.append(
                {
                    "award_group": group_key,
                    "award_role": award_role,
                    "award_year": award_year,
                    "status": status,
                    "entity_text": entity_text,
                    "entity_wiki": entity_wiki,
                    "film_text": film_text,
                    "film_wiki": film_wiki,
                }
            )

    return records


def fetch_or_load_tier1_critics(
    cache_path: str | Path = "data/raw/tier1_critics_precursors.csv",
    force: bool = False,
) -> pd.DataFrame:
    """Fetch (or load cached) Tier 1 pre-ballot-lock December critics' precursors."""
    dest = Path(cache_path)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return pd.read_csv(dest)

    all_records: list[dict[str, Any]] = []
    for group_key, role, page, noms_only in TIER1_PAGES:
        if role == "top_ten":
            wt = _fetch_page_wikitext(page)
            recs = _parse_nbr_top_ten(wt)
        else:
            html_text = _fetch_page_html(page)
            recs = _parse_award_tables(html_text, group_key, role, noms_only)
        all_records.extend(recs)

    df = pd.DataFrame(all_records)
    # Hard firewall assertion: CCA rows must NEVER have status == "won"
    cca_wins = df[(df["award_group"] == "cca") & (df["status"] != "nominated")]
    if len(cca_wins) > 0:
        raise RuntimeError(f"FIREWALL VIOLATION: Found non-nominated CCA rows: {len(cca_wins)}")

    df = df.drop_duplicates().sort_values(
        ["award_group", "award_role", "award_year", "entity_text"]
    ).reset_index(drop=True)

    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    return df
