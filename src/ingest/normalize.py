"""Load, filter, harmonize, and audit `fluzao/film-awards-db`.

Key responsibilities:
1. Strictly filter `awards-db.csv` to `scope == "main"` (film awards & major festival
   official selections/prizes — excluding TV, podcasts, career honours, and parallel sidebars).
2. Join `category-map.csv` using `(award, category)` + `(from_year, to_year)` range so
   historical category renames (e.g., Berlin switching from Best Actor/Actress to
   Silver Bear for Best Leading Performance) harmonize into canonical `category_group`s.
3. Extract our 7 core Golden Globes film categories into a clean race-level panel
   where each race (`race_id`) is a genuine single-ballot competition:
   - Splits 1959-1963 `Best Motion Picture – Musical or Comedy` via `category_label`
     because the Globes awarded Comedy and Musical separately in those 5 years.
   - Excludes winners-only years (1944-1949, 1952, 1954-1956) from the modeling panel
     because non-winning nominees were never recorded, while preserving ALL 1944-2027
     `scope == "main"` Golden Globes rows in `gg_all_main` for prior career history!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class IngestAuditReport:
    """Structured data-quality profile produced during ingestion."""

    total_raw_rows: int
    main_scope_rows: int
    awards_coverage: dict[str, dict[str, int]]
    gg_main_rows: int
    gg_core7_all_years_rows: int
    gg_core7_modeling_rows: int
    gg_core7_modeling_races: int
    gg_core7_year_min: int
    gg_core7_year_max: int
    excluded_winners_only_years: list[int]
    multi_winner_tie_races: list[str]
    missing_values_core7: dict[str, int]
    rows_2027_by_category: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def attach_category_groups(main_df: pd.DataFrame, category_map_df: pd.DataFrame) -> pd.DataFrame:
    """Join `category-map.csv` onto `main_df` respecting `(from_year, to_year)` windows.

    Why year-range matching matters:
    In `category-map.csv`, the same `(award, category)` name occasionally maps to
    different historical groups in different decades. Matching both the exact name
    AND checking `from_year <= ceremony_year <= to_year` guarantees a deterministic
    1-to-1 group assignment without duplicating rows.
    """
    cmap = category_map_df.copy()
    cmap["from_year"] = pd.to_numeric(cmap["from_year"], errors="coerce").fillna(0).astype(int)
    cmap["to_year"] = pd.to_numeric(cmap["to_year"], errors="coerce").fillna(9999).astype(int)

    # Merge on (award, category) then keep the row whose [from_year, to_year] covers ceremony_year.
    merged = main_df.merge(
        cmap[["award", "category", "from_year", "to_year", "group"]],
        on=["award", "category"],
        how="left",
    )
    in_range = (
        merged["group"].isna()
        | (
            (merged["ceremony_year"] >= merged["from_year"])
            & (merged["ceremony_year"] <= merged["to_year"])
        )
    )
    filtered = merged[in_range].copy()

    # Deduplicate cleanly in case two map entries overlap on a boundary year
    filtered = filtered.drop_duplicates(subset=["row_id"], keep="first")

    # Safety fallback: if a row had a map entry outside its year range, preserve the row with NaN group
    if len(filtered) < len(main_df):
        missing_ids = set(main_df["row_id"]) - set(filtered["row_id"])
        fallback = main_df[main_df["row_id"].isin(missing_ids)].copy()
        fallback["group"] = np.nan
        filtered = pd.concat([filtered, fallback], ignore_index=True)

    filtered = filtered.drop(columns=["from_year", "to_year"], errors="ignore")
    filtered = filtered.rename(columns={"group": "category_group"})
    return filtered.sort_values("row_id").reset_index(drop=True)


def load_and_normalize_awards(
    awards_csv_path: str | Path,
    category_map_csv_path: str | Path,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, IngestAuditReport]:
    """Load `awards-db.csv`, filter to `scope == 'main'`, and build the core-7 Golden Globes table.

    Returns:
        main_df: All `scope == 'main'` rows across all 5 awards (Golden Globes, Cannes,
            Venice, Berlin, BAFTA) with canonical `category_group` attached.
        core7_df: Clean race-level panel of the 7 core Golden Globes categories from
            `min_train_year` (1957) through `predict_year` (2027), ready for feature engineering.
        audit: IngestAuditReport summarizing coverage, exclusions, ties, and missingness.
    """
    raw_df = pd.read_csv(awards_csv_path, low_memory=False)
    cmap_df = pd.read_csv(category_map_csv_path, low_memory=False)

    allowed_scope = config["firewall"]["allowed_scope"]
    main_df = raw_df[raw_df["scope"] == allowed_scope].copy()
    main_df["ceremony_year"] = pd.to_numeric(main_df["ceremony_year"], errors="raise").astype(int)

    # Attach canonical category groups from category-map.csv
    main_df = attach_category_groups(main_df, cmap_df)

    # Build lookup from source category name -> canonical category metadata
    cat_entries = config["categories"]
    source_to_meta = {entry["source_category"]: entry for entry in cat_entries}

    award_name = config["event"]["award_name"]
    min_train_year = int(config["evaluation"]["min_train_year"])
    predict_year = int(config["event"]["predict_year"])

    gg_main = main_df[main_df["award"] == award_name].copy()
    gg_core7_all = gg_main[gg_main["category"].isin(source_to_meta.keys())].copy()

    # Map canonical category metadata onto each row
    gg_core7_all["category_id"] = gg_core7_all["category"].map(
        lambda c: source_to_meta[c]["id"]
    )
    gg_core7_all["category_display"] = gg_core7_all["category"].map(
        lambda c: source_to_meta[c]["display_name"]
    )
    gg_core7_all["category_kind"] = gg_core7_all["category"].map(
        lambda c: source_to_meta[c]["kind"]
    )
    gg_core7_all["is_person_category"] = gg_core7_all["category"].map(
        lambda c: bool(source_to_meta[c]["is_person_category"])
    )

    # Identify winners-only years (where no non-winning nominees were recorded)
    yr_nom_counts = (
        gg_core7_all.groupby("ceremony_year")["result"]
        .apply(lambda s: int((s == "nominated").sum()))
    )
    excluded_winners_only_years = sorted(
        int(y) for y, n_noms in yr_nom_counts.items() if n_noms == 0 and y != predict_year
    )

    # Filter to modeling panel: >= min_train_year and <= predict_year
    core7_df = gg_core7_all[
        (gg_core7_all["ceremony_year"] >= min_train_year)
        & (gg_core7_all["ceremony_year"] <= predict_year)
    ].copy()

    # Build canonical race_id.
    # Historical nuance (1959-1963): Golden Globes gave separate Picture – Comedy and
    # Picture – Musical prizes, both stored under `Best Motion Picture – Musical or Comedy`.
    # Splitting by `category_label` in those 5 years preserves genuine single-winner races.
    def _build_race_id(row: pd.Series) -> str:
        yr = int(row["ceremony_year"])
        cid = str(row["category_id"])
        if cid == "picture-comedy" and 1959 <= yr <= 1963:
            label = str(row["category_label"]).lower()
            sub = "musical" if "musical" in label and "comedy" not in label else "comedy"
            return f"{yr}__{cid}__{sub}"
        return f"{yr}__{cid}"

    core7_df["race_id"] = core7_df.apply(_build_race_id, axis=1)

    # Target variable `won`: 1 for winner, 0 for non-winner, NaN for unannounced future ceremony (2027)
    core7_df["won"] = np.where(
        core7_df["ceremony_year"] == predict_year,
        np.nan,
        (core7_df["result"] == "won").astype(float),
    )

    # Stable nominee display label (person name for person categories, film title for Picture)
    core7_df["nominee_display"] = np.where(
        core7_df["is_person_category"],
        core7_df["nominees"].fillna(""),
        core7_df["film"].fillna(""),
    )

    # Audit multi-winner tie races in historical modeling data
    hist = core7_df[core7_df["ceremony_year"] < predict_year]
    wins_per_race = hist.groupby("race_id")["won"].sum()
    tie_races = sorted(wins_per_race[wins_per_race > 1].index.tolist())

    # Sanity check: every historical race must have >= 2 nominees and >= 1 winner
    race_sizes = hist.groupby("race_id").size()
    if (race_sizes < 2).any():
        bad = race_sizes[race_sizes < 2].index.tolist()
        raise ValueError(f"Found historical races with < 2 nominees: {bad}")
    if (wins_per_race < 1).any():
        bad = wins_per_race[wins_per_race < 1].index.tolist()
        raise ValueError(f"Found historical races with 0 winners: {bad}")

    # Coverage summary across all 5 awards in `scope == "main"`
    awards_coverage: dict[str, dict[str, int]] = {}
    for aw, grp in main_df.groupby("award"):
        awards_coverage[str(aw)] = {
            "rows": int(len(grp)),
            "min_year": int(grp["ceremony_year"].min()),
            "max_year": int(grp["ceremony_year"].max()),
        }

    # Missing-value profile on core7 modeling rows (only check person IDs on person rows)
    person_rows = core7_df[core7_df["is_person_category"]]
    missing_profile = {
        "film": int(core7_df["film"].isna().sum()),
        "imdb": int(core7_df["imdb"].isna().sum()),
        "result": int(core7_df["result"].isna().sum()),
        "nominees_on_person_rows": int(person_rows["nominees"].isna().sum()),
        "nominee_imdb_on_person_rows": int(person_rows["nominee_imdb"].isna().sum()),
    }

    rows_2027 = (
        core7_df[core7_df["ceremony_year"] == predict_year]
        .groupby("category_id")
        .size()
        .to_dict()
    )
    rows_2027 = {str(k): int(v) for k, v in rows_2027.items()}

    audit = IngestAuditReport(
        total_raw_rows=int(len(raw_df)),
        main_scope_rows=int(len(main_df)),
        awards_coverage=awards_coverage,
        gg_main_rows=int(len(gg_main)),
        gg_core7_all_years_rows=int(len(gg_core7_all)),
        gg_core7_modeling_rows=int(len(core7_df)),
        gg_core7_modeling_races=int(core7_df["race_id"].nunique()),
        gg_core7_year_min=int(core7_df["ceremony_year"].min()),
        gg_core7_year_max=int(core7_df["ceremony_year"].max()),
        excluded_winners_only_years=excluded_winners_only_years,
        multi_winner_tie_races=tie_races,
        missing_values_core7=missing_profile,
        rows_2027_by_category=rows_2027,
    )

    core7_df = core7_df.sort_values(
        ["ceremony_year", "category_id", "film", "nominee_display"]
    ).reset_index(drop=True)

    return main_df, core7_df, audit
