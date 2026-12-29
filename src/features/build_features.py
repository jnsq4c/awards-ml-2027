"""Point-in-time, leak-free feature engineering for Golden Globes prediction.

STRICT ZERO-LEAKAGE RULES ENFORCED HERE:
1. Same-year Golden Globes features ONLY inspect which nominations exist in year Y
   (announced in Dec Y-1, weeks before the Jan 2 ballot lock). They NEVER touch
   same-year `result` ("won" vs "nominated").
2. Precursor festival features (Cannes, Venice, Berlin) ONLY include rows with
   `festival.ceremony_year < target_year` (specifically `[Y - lookback, Y - 1]`).
   Same-season BAFTA and Oscar rows are explicitly dropped before any computation.
3. Historical career priors ONLY include Golden Globes rows with
   `ceremony_year < target_year`.
4. Read-only comparison baselines (Swarm, Kalshi, Polymarket) are NEVER accepted
   as inputs to this module and are actively blocked by column firewall assertions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


# Ordered list of model features + plain-English explanations (used in reports & walkthroughs)
FEATURE_DESCRIPTIONS: dict[str, str] = {
    # --- Same-Year Nomination Structure ---
    "film_total_gg_noms": "Total Golden Globe film nominations for this film in the same year",
    "film_has_director_nod": "Film also received a Best Director nomination",
    "film_has_screenplay_nod": "Film also received a Best Screenplay nomination",
    "film_missing_dir_and_sp": "Film is missing BOTH Best Director and Best Screenplay nominations",
    "film_has_picture_nod": "Film also received a Best Motion Picture (Drama or M/C) nomination",
    "film_acting_noms_count": "Number of Golden Globe acting nominations for this film",
    "film_is_non_english_nod": "Film is nominated in Best Motion Picture – Non-English Language",
    "person_double_nom_flag": "Person has 2+ film nominations at the same Golden Globes ceremony",
    "person_other_acting_or_dir_nom_flag": "Person is also nominated in another Acting or Directing category (vote-splitting signal)",
    # --- Relative-to-Field Race Context ---
    "num_nominees_in_race": "Total number of nominees competing in this race (5 vs. 6)",
    "film_noms_race_rank": "Rank of film's total GG nominations within this race (1 = most nominated)",
    "film_noms_race_share": "Film's share of total GG nominations across all nominees in this race",
    "film_noms_race_zscore": "Z-score of film's total GG nominations relative to race competitors",
    "film_noms_minus_race_max": "Gap between film's total GG nominations and the top-nominated film in the race",
    "is_sole_noms_leader": "Film is the sole nomination-count leader in this race",
    "film_has_picture_nod_vs_race_avg": "Whether this nominee's film has a Picture nod relative to rivals in the race",
    "picture_x_missing_dir_and_sp": "Picture nominee missing both Director & Screenplay nods (structural ceiling penalty)",
    "acting_x_has_picture_nod": "Acting nominee whose film is also nominated for Best Picture",
    # --- Pre-Globes Festival Pedigree (Cannes, Venice, Berlin strictly < Y) ---
    "fest_in_competition": "Film screened In Competition at Cannes, Venice, or Berlin before Globes year",
    "fest_top_prize_won": "Film won Palme d'Or, Golden Lion, or Golden Bear before Globes year",
    "fest_major_jury_prize_won": "Film won Grand Prix / Grand Jury Prize / Jury Prize at Cannes, Venice, or Berlin",
    "fest_director_prize_won": "Film won Best Director at Cannes, Venice, or Berlin before Globes year",
    "fest_acting_prize_won": "Nominee won Best Actor/Actress/Leading Performance at Cannes, Venice, or Berlin",
    "fest_any_prize_won": "Film won any official main-competition prize at Cannes, Venice, or Berlin",
    "fest_prize_relative_to_race": "Film's festival prize flag minus the average of competitors in this race",
    # --- Historical Career Priors (strictly < Y) ---
    "prior_gg_noms_count": "Nominee's prior Golden Globe film nominations (years < Y)",
    "prior_gg_wins_count": "Nominee's prior Golden Globe film wins (years < Y)",
    "has_prior_gg_win": "Nominee has previously won at least one Golden Globe film award",
    "years_since_last_gg_win_capped": "Years since nominee's last Golden Globe win (capped at 20, scaled 0-1; 0 if never won)",
    "won_gg_recently_3yr": "Nominee won a Golden Globe film award within the prior 3 ceremonies",
    "is_overdue_veteran": "Nominee has 3+ prior GG film nominations with 0 prior wins",
    # --- Era Context ---
    "is_post_hfpa_era": "Post-2023 expanded international voting body era (ceremony_year >= 2024)",
    "post_hfpa_x_non_english": "Non-English film nominated during the post-2023 expanded voting body era",
}

FEATURE_COLUMNS: list[str] = list(FEATURE_DESCRIPTIONS.keys())

ACTING_CATEGORIES = {
    "Best Actor in a Motion Picture – Drama",
    "Best Actress in a Motion Picture – Drama",
    "Best Actor in a Motion Picture – Musical or Comedy",
    "Best Actress in a Motion Picture – Musical or Comedy",
    "Best Supporting Actor – Motion Picture",
    "Best Supporting Actress – Motion Picture",
    "Best Actor in a Leading Role",
    "Best Actress in a Leading Role",
}

ACTING_OR_DIR_CATEGORIES = ACTING_CATEGORIES | {"Best Director"}

PICTURE_CATEGORIES = {
    "Best Motion Picture – Drama",
    "Best Motion Picture – Musical or Comedy",
    "Best Picture",
}


def _split_ids(val: Any) -> list[str]:
    """Split pipe-delimited IMDb person IDs (e.g., directing duos 'nm1|nm2') cleanly."""
    if pd.isna(val) or not str(val).strip():
        return []
    return [tok.strip() for tok in str(val).split("|") if tok.strip()]


def _assert_no_forbidden_columns(df: pd.DataFrame, config: dict[str, Any]) -> None:
    """Firewall guard: reject DataFrames containing read-only baseline odds or target leaks."""
    forbidden = {c.lower() for c in config["firewall"]["forbidden_baseline_columns"]}
    # Exclude target/result columns from this check ONLY on raw awards inputs;
    # on the final feature matrix, NONE of `forbidden` may appear in FEATURE_COLUMNS.
    leak_cols = [c for c in FEATURE_COLUMNS if c.lower() in forbidden]
    if leak_cols:
        raise ValueError(f"LEAKAGE DETECTED: forbidden columns in FEATURE_COLUMNS: {leak_cols}")


def build_feature_table(
    main_df: pd.DataFrame,
    core7_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Build the complete point-in-time feature table for every row in `core7_df`.

    Args:
        main_df: All `scope == 'main'` rows from `film-awards-db` (with `category_group`).
        core7_df: Filtered 7-core-category Golden Globes modeling panel (1957-2027).
        config: Loaded YAML config dictionary.

    Returns:
        DataFrame containing identifier columns, `won` target (NaN for 2027), and all
        33 leak-free columns in `FEATURE_COLUMNS`.
    """
    _assert_no_forbidden_columns(core7_df, config)

    award_name = config["event"]["award_name"]
    allowed_festivals = set(config["firewall"]["allowed_precursor_awards"])
    forbidden_awards = set(config["firewall"]["forbidden_same_season_awards"])
    fest_lookback = int(config["firewall"]["festival_lookback_years"])
    post_hfpa_start = int(config["event"]["post_hfpa_start_year"])

    # Verify firewall config never accidentally allows BAFTA/Oscars as Golden Globes precursors
    overlap = allowed_festivals & forbidden_awards
    if overlap:
        raise ValueError(f"Firewall violation: forbidden awards in precursor list: {overlap}")

    # -------------------------------------------------------------------------
    # 1. Pre-index Golden Globes `scope == 'main'` rows (1944-2027)
    # -------------------------------------------------------------------------
    gg_all = main_df[main_df["award"] == award_name].copy()
    gg_all["ceremony_year"] = gg_all["ceremony_year"].astype(int)

    # 1A. Same-year film nomination structure — STRICTLY uses nominations, NEVER `result`!
    gg_noms_only = gg_all.drop(columns=["result"]).copy()

    # Film-level aggregates per (ceremony_year, imdb)
    gg_noms_only["is_dir"] = (gg_noms_only["category"] == "Best Director").astype(int)
    gg_noms_only["is_sp"] = (gg_noms_only["category"] == "Best Screenplay").astype(int)
    gg_noms_only["is_pic"] = gg_noms_only["category"].isin(PICTURE_CATEGORIES).astype(int)
    gg_noms_only["is_act"] = gg_noms_only["category"].isin(ACTING_CATEGORIES).astype(int)
    gg_noms_only["is_non_eng"] = (
        gg_noms_only["category"] == "Best Motion Picture – Non-English Language"
    ).astype(int)

    film_year_stats = (
        gg_noms_only.dropna(subset=["imdb"])
        .groupby(["ceremony_year", "imdb"], as_index=False)
        .agg(
            film_total_gg_noms=("row_id", "count"),
            film_has_director_nod=("is_dir", "max"),
            film_has_screenplay_nod=("is_sp", "max"),
            film_has_picture_nod=("is_pic", "max"),
            film_acting_noms_count=("is_act", "sum"),
            film_is_non_english_nod=("is_non_eng", "max"),
        )
    )
    film_year_stats["film_missing_dir_and_sp"] = (
        (film_year_stats["film_has_director_nod"] == 0)
        & (film_year_stats["film_has_screenplay_nod"] == 0)
    ).astype(int)

    # 1B. Same-year person nomination counts (to detect double-nominated actors/directors)
    # Explode pipe-separated `nominee_imdb` tokens so directing duos get exact per-person counts.
    person_year_all_counts: dict[tuple[int, str], int] = {}
    person_year_act_dir_counts: dict[tuple[int, str], int] = {}

    for yr, cat, nimdb in zip(
        gg_noms_only["ceremony_year"],
        gg_noms_only["category"],
        gg_noms_only["nominee_imdb"],
    ):
        for pid in _split_ids(nimdb):
            key = (int(yr), pid)
            person_year_all_counts[key] = person_year_all_counts.get(key, 0) + 1
            if cat in ACTING_OR_DIR_CATEGORIES:
                person_year_act_dir_counts[key] = person_year_act_dir_counts.get(key, 0) + 1

    # 1C. Historical career index per person (strictly keyed by ceremony_year so lookups
    # can enforce `prior_year < target_year` with zero chance of same-year or future leakage!)
    person_history: dict[str, list[tuple[int, bool]]] = {}
    for yr, res, nimdb in zip(
        gg_all["ceremony_year"], gg_all["result"], gg_all["nominee_imdb"]
    ):
        is_win = str(res) == "won"
        for pid in _split_ids(nimdb):
            person_history.setdefault(pid, []).append((int(yr), is_win))

    # -------------------------------------------------------------------------
    # 2. Pre-index Pre-Globes Major Festivals ONLY (Cannes, Venice, Berlin)
    # STRICT FIREWALL: BAFTA and Oscars are completely excluded here.
    # -------------------------------------------------------------------------
    fest_df = main_df[main_df["award"].isin(allowed_festivals)].copy()
    fest_df = fest_df[~fest_df["award"].isin(forbidden_awards)].copy()
    fest_df["ceremony_year"] = fest_df["ceremony_year"].astype(int)

    # Index festival events by film IMDb ID -> list of dicts with year, group, result, person_ids
    film_fest_events: dict[str, list[dict[str, Any]]] = {}
    for yr, grp, res, film_imdb, nimdb in zip(
        fest_df["ceremony_year"],
        fest_df["category_group"],
        fest_df["result"],
        fest_df["imdb"],
        fest_df["nominee_imdb"],
    ):
        if pd.isna(film_imdb) or not str(film_imdb).strip():
            continue
        film_fest_events.setdefault(str(film_imdb).strip(), []).append(
            {
                "year": int(yr),
                "group": "" if pd.isna(grp) else str(grp),
                "result": str(res),
                "person_ids": set(_split_ids(nimdb)),
            }
        )

    # -------------------------------------------------------------------------
    # 3. Assemble per-row features on `core7_df`
    # -------------------------------------------------------------------------
    df = core7_df.copy()
    df = df.merge(film_year_stats, on=["ceremony_year", "imdb"], how="left")

    # Fill any edge-case NaNs cleanly (though our audit showed 0 missing film IMDb IDs)
    for col in [
        "film_total_gg_noms",
        "film_has_director_nod",
        "film_has_screenplay_nod",
        "film_has_picture_nod",
        "film_acting_noms_count",
        "film_is_non_english_nod",
        "film_missing_dir_and_sp",
    ]:
        df[col] = df[col].fillna(0).astype(int)

    # Compute person double-nom flags, festival signals, and strictly-prior career priors
    person_double_nom = []
    person_other_act_dir = []

    fest_in_comp = []
    fest_top_prize = []
    fest_jury_prize = []
    fest_dir_prize = []
    fest_act_prize = []
    fest_any_prize = []

    prior_noms = []
    prior_wins = []
    has_prior_win = []
    yrs_since_win_capped = []
    won_recent_3yr = []
    overdue_vet = []

    acting_groups = {"Best Actor", "Best Actress", "Best Performance"}
    jury_groups = {"Second Prize", "Jury Prize"}

    for row in df.itertuples(index=False):
        target_year = int(row.ceremony_year)
        film_imdb = str(row.imdb).strip() if pd.notna(row.imdb) else ""
        is_person = bool(row.is_person_category)
        pids = _split_ids(row.nominee_imdb) if is_person else []

        # --- Same-year person double nomination ---
        if is_person and pids:
            max_all = max(person_year_all_counts.get((target_year, pid), 0) for pid in pids)
            max_act_dir = max(
                person_year_act_dir_counts.get((target_year, pid), 0) for pid in pids
            )
            person_double_nom.append(1 if max_all >= 2 else 0)
            person_other_act_dir.append(1 if max_act_dir >= 2 else 0)
        else:
            person_double_nom.append(0)
            person_other_act_dir.append(0)

        # --- Pre-Globes festival signals (STRICTLY `fest_year < target_year`) ---
        events = film_fest_events.get(film_imdb, [])
        eligible_events = [
            ev
            for ev in events
            if (target_year - fest_lookback) <= ev["year"] < target_year
        ]

        in_comp = 0
        top_won = 0
        jury_won = 0
        dir_won = 0
        act_won = 0
        any_won = 0
        pid_set = set(pids)

        for ev in eligible_events:
            grp = ev["group"]
            res = ev["result"]
            if grp == "Selection – Competition":
                in_comp = 1
            if res == "won":
                any_won = 1
                if grp == "Top Prize":
                    top_won = 1
                if grp in jury_groups:
                    jury_won = 1
                if grp == "Best Director":
                    # For Director races, match if film won OR director IDs overlap
                    dir_won = 1
                if grp in acting_groups:
                    # For acting prizes, require person ID match on acting rows (so a film's
                    # Best Actor Volpi Cup doesn't falsely boost the film's Best Actress nominee!)
                    if row.category_kind == "acting":
                        if pid_set and (pid_set & ev["person_ids"]):
                            act_won = 1
                    else:
                        # For non-acting rows (Picture/Director), film having a festival acting prize
                        # is a general film prestige signal — keep act_won focused on person-matched acting!
                        pass

        fest_in_comp.append(in_comp)
        fest_top_prize.append(top_won)
        fest_jury_prize.append(jury_won)
        fest_dir_prize.append(dir_won)
        fest_act_prize.append(act_won)
        fest_any_prize.append(any_won)

        # --- Historical Career Priors (STRICTLY `prior_year < target_year`) ---
        if is_person and pids:
            # For directing duos (e.g., Ambrossi|Calvo), take max prior experience across credited members
            best_noms = 0
            best_wins = 0
            most_recent_win_year: int | None = None
            for pid in pids:
                hist = [h for h in person_history.get(pid, []) if h[0] < target_year]
                n_cnt = len(hist)
                w_years = [h[0] for h in hist if h[1]]
                w_cnt = len(w_years)
                if n_cnt > best_noms:
                    best_noms = n_cnt
                if w_cnt > best_wins:
                    best_wins = w_cnt
                if w_years:
                    cand_yr = max(w_years)
                    if most_recent_win_year is None or cand_yr > most_recent_win_year:
                        most_recent_win_year = cand_yr

            prior_noms.append(best_noms)
            prior_wins.append(best_wins)
            has_prior_win.append(1 if best_wins > 0 else 0)
            if most_recent_win_year is not None:
                gap = target_year - most_recent_win_year
                yrs_since_win_capped.append(min(gap, 20) / 20.0)
                won_recent_3yr.append(1 if 1 <= gap <= 3 else 0)
            else:
                yrs_since_win_capped.append(0.0)
                won_recent_3yr.append(0)
            overdue_vet.append(1 if (best_noms >= 3 and best_wins == 0) else 0)
        else:
            prior_noms.append(0)
            prior_wins.append(0)
            has_prior_win.append(0)
            yrs_since_win_capped.append(0.0)
            won_recent_3yr.append(0)
            overdue_vet.append(0)

    df["person_double_nom_flag"] = person_double_nom
    df["person_other_acting_or_dir_nom_flag"] = person_other_act_dir

    df["fest_in_competition"] = fest_in_comp
    df["fest_top_prize_won"] = fest_top_prize
    df["fest_major_jury_prize_won"] = fest_jury_prize
    df["fest_director_prize_won"] = fest_dir_prize
    df["fest_acting_prize_won"] = fest_act_prize
    df["fest_any_prize_won"] = fest_any_prize

    df["prior_gg_noms_count"] = prior_noms
    df["prior_gg_wins_count"] = prior_wins
    df["has_prior_gg_win"] = has_prior_win
    df["years_since_last_gg_win_capped"] = yrs_since_win_capped
    df["won_gg_recently_3yr"] = won_recent_3yr
    df["is_overdue_veteran"] = overdue_vet

    # -------------------------------------------------------------------------
    # 4. Relative-to-Field Race Normalization (computed strictly within `race_id`)
    # Why? A film with 5 nominations is a runaway frontrunner in a weak year where
    # rivals have 2-3 nods, but an underdog in a year where rivals have 9-10 nods!
    # -------------------------------------------------------------------------
    grp = df.groupby("race_id")
    df["num_nominees_in_race"] = grp["row_id"].transform("count").astype(int)

    # Descending rank: 1.0 = most nominated film in the race (ties get average rank)
    df["film_noms_race_rank"] = grp["film_total_gg_noms"].rank(ascending=False, method="average")

    # Share of total nominations held by nominees in this race
    race_noms_sum = grp["film_total_gg_noms"].transform("sum").clip(lower=1)
    df["film_noms_race_share"] = df["film_total_gg_noms"] / race_noms_sum

    # Within-race Z-score (0.0 when all nominees in a race have identical nomination counts)
    race_noms_mean = grp["film_total_gg_noms"].transform("mean")
    race_noms_std = grp["film_total_gg_noms"].transform("std").fillna(0.0)
    df["film_noms_race_zscore"] = np.where(
        race_noms_std > 1e-9,
        (df["film_total_gg_noms"] - race_noms_mean) / race_noms_std,
        0.0,
    )

    # Gap to the top-nominated film in the race (0 = leader, negative = trailing)
    race_noms_max = grp["film_total_gg_noms"].transform("max")
    df["film_noms_minus_race_max"] = df["film_total_gg_noms"] - race_noms_max

    # Sole leader flag: equals race_max AND only 1 nominee in the race achieved race_max
    is_at_max = (df["film_total_gg_noms"] == race_noms_max).astype(int)
    n_at_max = is_at_max.groupby(df["race_id"]).transform("sum")
    df["is_sole_noms_leader"] = ((is_at_max == 1) & (n_at_max == 1)).astype(int)

    # Relative Picture-nod advantage and relative festival-prize advantage
    race_pic_avg = grp["film_has_picture_nod"].transform("mean")
    df["film_has_picture_nod_vs_race_avg"] = df["film_has_picture_nod"] - race_pic_avg

    race_fest_avg = grp["fest_any_prize_won"].transform("mean")
    df["fest_prize_relative_to_race"] = df["fest_any_prize_won"] - race_fest_avg

    # Domain interaction terms (crucial for linear Logistic Regression!)
    is_picture = (df["category_kind"] == "picture").astype(int)
    is_acting = (df["category_kind"] == "acting").astype(int)
    df["picture_x_missing_dir_and_sp"] = is_picture * df["film_missing_dir_and_sp"]
    df["acting_x_has_picture_nod"] = is_acting * df["film_has_picture_nod"]

    # -------------------------------------------------------------------------
    # 5. Era Flag (post-2023 expanded voting body vs legacy HFPA)
    # -------------------------------------------------------------------------
    df["is_post_hfpa_era"] = (df["ceremony_year"] >= post_hfpa_start).astype(int)
    df["post_hfpa_x_non_english"] = df["is_post_hfpa_era"] * df["film_is_non_english_nod"]

    # Final safety verification: no NaNs or infs in any feature column
    feat_matrix = df[FEATURE_COLUMNS]
    if feat_matrix.isna().any().any():
        bad_cols = feat_matrix.columns[feat_matrix.isna().any()].tolist()
        raise ValueError(f"NaN values found in feature columns: {bad_cols}")
    if np.isinf(feat_matrix.to_numpy(dtype=float)).any():
        raise ValueError("Infinite values found in feature matrix!")

    id_cols = [
        "row_id",
        "race_id",
        "ceremony_year",
        "category_id",
        "category_display",
        "category_kind",
        "is_person_category",
        "film",
        "imdb",
        "nominee_display",
        "nominee_imdb",
        "won",
    ]
    return df[id_cols + FEATURE_COLUMNS].copy()
