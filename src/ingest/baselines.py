"""Load read-only 2027 comparison baselines (LLM Swarm v1.2.0, Kalshi, Polymarket).

ZERO-LEAKAGE FIREWALL:
The DataFrame returned by `load_and_align_2027_baselines` is strictly for
POST-PREDICTION comparison in `src/eval/` and `outputs/`. It must NEVER be merged
into the feature matrix or passed into any training/validation routine.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd


def normalize_text(text: str) -> str:
    """Fold Unicode accents, punctuation, and case for robust nominee matching.

    Example: 'Alejandro González Iñárritu' -> 'alejandro gonzalez inarritu'
             'Sandra Hüller' -> 'sandra huller'
             'Léa Seydoux' -> 'lea seydoux'
    """
    if not isinstance(text, str):
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = re.sub(r"\s+", " ", ascii_only.strip().lower())
    return cleaned


def load_and_align_2027_baselines(
    ground_truth_json_path: str | Path,
    sweep_v1_2_json_path: str | Path,
    core7_2027_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Load 2027 Swarm v1.2.0, Kalshi, and Polymarket baselines and verify 100% row alignment.

    Raises:
        ValueError: If ANY nominee in the 2027 Golden Globes core-7 slate fails to match
            cleanly 1-to-1 with `film-awards-db` (never silently drops rows).
    """
    with open(ground_truth_json_path, "r", encoding="utf-8") as fh:
        gt = json.load(fh)
    with open(sweep_v1_2_json_path, "r", encoding="utf-8") as fh:
        sw = json.load(fh)

    aliases: dict[str, str] = {
        normalize_text(k): normalize_text(v)
        for k, v in config.get("baseline_name_aliases", {}).items()
    }

    # Build lookup index over 2027 film-awards-db rows keyed by (category_id, norm_nominee, norm_film)
    db27 = core7_2027_df.copy()
    if len(db27) == 0:
        raise ValueError("core7_2027_df is empty — cannot align 2027 baselines.")

    db27["_norm_nominee"] = db27["nominee_display"].map(normalize_text)
    db27["_norm_film"] = db27["film"].map(normalize_text)

    records: list[dict[str, Any]] = []
    unmatched: list[str] = []

    for cat in gt["categories"]:
        cid = cat["id"]
        sw_cat = sw["categories"].get(cid, {})
        sw_win_pct = sw_cat.get("winPct", {})
        sw_vote_share = sw_cat.get("avgVoteSharePct", {})

        cat_db = db27[db27["category_id"] == cid]
        for nom in cat["nominees"]:
            nid = nom["id"]
            raw_name = nom["name"]
            raw_film = nom.get("film", raw_name)

            norm_name = normalize_text(raw_name)
            norm_name = aliases.get(norm_name, norm_name)
            norm_film = normalize_text(raw_film)

            # Match first on exact (norm_nominee, norm_film), then fallback to norm_film
            # for film-level categories or unambiguous single-nominee films in that category.
            matches = cat_db[
                (cat_db["_norm_nominee"] == norm_name) & (cat_db["_norm_film"] == norm_film)
            ]
            if len(matches) == 0:
                matches = cat_db[cat_db["_norm_nominee"] == norm_name]
            if len(matches) == 0 and len(cat_db[cat_db["_norm_film"] == norm_film]) == 1:
                matches = cat_db[cat_db["_norm_film"] == norm_film]

            if len(matches) != 1:
                unmatched.append(
                    f"[{cid}] baseline nominee='{raw_name}' (film='{raw_film}') -> {len(matches)} matches"
                )
                continue

            db_row = matches.iloc[0]
            records.append(
                {
                    "row_id": int(db_row["row_id"]),
                    "race_id": str(db_row["race_id"]),
                    "category_id": cid,
                    "baseline_nominee_id": nid,
                    "baseline_name": raw_name,
                    "db_nominee_display": str(db_row["nominee_display"]),
                    "db_film": str(db_row["film"]),
                    "imdb": str(db_row["imdb"]),
                    "swarm_v1_2_pct": float(sw_win_pct[nid]),
                    "swarm_v1_2_vote_share_pct": float(sw_vote_share.get(nid, 0.0)),
                    "kalshi_pct": float(nom["kalshi"]) if nom.get("kalshi") is not None else None,
                    "polymarket_pct": (
                        float(nom["polymarket"]) if nom.get("polymarket") is not None else None
                    ),
                }
            )

    if unmatched:
        raise ValueError(
            f"Baseline alignment failed for {len(unmatched)} nominees:\n" + "\n".join(unmatched)
        )

    aligned_df = pd.DataFrame(records)

    # Verify 100% bidirectional coverage (every 2027 DB row is matched exactly once)
    expected_ids = set(db27["row_id"].astype(int))
    matched_ids = set(aligned_df["row_id"].astype(int))
    if expected_ids != matched_ids:
        missing_in_baseline = expected_ids - matched_ids
        raise ValueError(
            f"Incomplete 2027 baseline coverage! DB row_ids missing from baselines: {missing_in_baseline}"
        )

    # Also compute vig-free (normalized-to-100%) Kalshi probabilities per category as a helpful
    # diagnostic alongside raw Kalshi market prices (raw Kalshi boards sum to ~104-112% due to spread/vig).
    aligned_df["kalshi_norm_pct"] = (
        aligned_df.groupby("category_id")["kalshi_pct"]
        .transform(lambda s: 100.0 * s / s.sum())
    )

    return aligned_df.sort_values(["category_id", "row_id"]).reset_index(drop=True)
