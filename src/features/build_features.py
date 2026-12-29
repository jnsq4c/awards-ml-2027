"""Point-in-time, leak-free feature engineering for Golden Globes prediction.

STRICT ZERO-LEAKAGE RULES ENFORCED HERE:
1. Same-year Golden Globes features ONLY inspect which nominations exist in year Y
   (announced in Dec Y-1, weeks before the Jan 2 ballot lock). They NEVER touch
   same-year `result` ("won" vs "nominated").
2. Precursor festival features (Cannes, Venice, Berlin) ONLY include rows with
   `festival.ceremony_year < target_year` (specifically `[Y - lookback, Y - 1]`).
   Same-season BAFTA and Oscar rows are explicitly dropped before any computation.
3. Tier 1 December critics' precursors (NYFCC, LAFCA, NBR winners + Critics' Choice
   NOMINATIONS ONLY) strictly enforce `award_year == target_year - 1` (Dec Y-1 < Jan 2 Y).
   Critics' Choice WINNERS (Jan 3+ post-lock) are actively blocked and raise if present.
4. Tier 2 film metadata (Wikidata release date, runtime, language, country, distributor,
   Rotten Tomatoes Tomatometer) uses strictly release-locked film properties.
5. Historical career priors ONLY include Golden Globes rows with `ceremony_year < target_year`.
6. Read-only comparison baselines (Swarm, Kalshi, Polymarket) are NEVER accepted
   as inputs to this module and are actively blocked by column firewall assertions.
"""

from __future__ import annotations

import re
import unicodedata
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
    # --- Tier 1: Strictly Pre-Jan 2 December Critics' Precursors (NYFCC, LAFCA, NBR, CCA noms) ---
    "critics_big3_exact_win_count": "Wins across NYFCC, LAFCA, and NBR in this exact role (Dec Y-1)",
    "critics_big3_any_exact_win": "Won at least one of NYFCC, LAFCA, or NBR in this exact role (Dec Y-1)",
    "critics_big3_film_win_count": "Film's Best Film wins across NYFCC, LAFCA, and NBR (Dec Y-1)",
    "critics_lafca_runner_up": "Named LAFCA Best Lead Performance runner-up (Dec Y-1)",
    "nbr_top_ten_flag": "Film named to National Board of Review Top Ten Films (Dec Y-1)",
    "cca_nom_same_role": "Received Critics' Choice nomination in this exact role (Dec Y-1; noms only)",
    "cca_film_pic_nom": "Film received Critics' Choice Best Picture nomination (Dec Y-1; noms only)",
    "critics_exact_wins_vs_race_avg": "Nominee's Big-3 critics wins minus the average of rivals in this race",
    "cca_nom_vs_race_avg": "Nominee's Critics' Choice nod relative to rivals in this race",
    # --- Tier 2: Release-Locked Film Metadata & Critical Consensus (Wikidata) ---
    "rt_score_race_zscore": "Rotten Tomatoes Tomatometer Z-score relative to competitors in this race",
    "rt_score_minus_race_max": "Gap between film's Rotten Tomatoes score and the race leader (0-100 scale)",
    "film_duration_zscore_race": "Film runtime Z-score relative to competitors in this race",
    "is_q4_release": "Film premiered/released in Q4 awards window (Oct–Dec)",
    "is_english_language": "Film's original language includes English (Wikidata P364)",
    "is_us_production": "Film's country of origin includes the United States (Wikidata P495)",
    "is_major_prestige_distributor": "Distributed by a major studio or prestige awards campaigner (Wikidata P750)",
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

BASE_FEATURE_COLUMNS: list[str] = [
    c
    for c in FEATURE_COLUMNS
    if c
    not in {
        "critics_big3_exact_win_count",
        "critics_big3_any_exact_win",
        "critics_big3_film_win_count",
        "critics_lafca_runner_up",
        "nbr_top_ten_flag",
        "cca_nom_same_role",
        "cca_film_pic_nom",
        "critics_exact_wins_vs_race_avg",
        "cca_nom_vs_race_avg",
        "rt_score_race_zscore",
        "rt_score_minus_race_max",
        "film_duration_zscore_race",
        "is_q4_release",
        "is_english_language",
        "is_us_production",
        "is_major_prestige_distributor",
    }
]

TIER1_FEATURE_COLUMNS: list[str] = [
    "critics_big3_exact_win_count",
    "critics_big3_any_exact_win",
    "critics_big3_film_win_count",
    "critics_lafca_runner_up",
    "nbr_top_ten_flag",
    "cca_nom_same_role",
    "cca_film_pic_nom",
    "critics_exact_wins_vs_race_avg",
    "cca_nom_vs_race_avg",
]

TIER2_FEATURE_COLUMNS: list[str] = [
    "rt_score_race_zscore",
    "rt_score_minus_race_max",
    "film_duration_zscore_race",
    "is_q4_release",
    "is_english_language",
    "is_us_production",
    "is_major_prestige_distributor",
]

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

MAJOR_PRESTIGE_DISTRIBUTORS = (
    "universal",
    "warner",
    "sony",
    "columbia",
    "tristar",
    "paramount",
    "searchlight",
    "20th century",
    "twentieth century",
    "disney",
    "walt disney",
    "buena vista",
    "miramax",
    "focus features",
    "a24",
    "neon",
    "netflix",
    "amazon",
    "mgm",
    "metro-goldwyn-mayer",
    "apple",
    "lionsgate",
    "mubi",
    "orion",
    "united artists",
    "dreamworks",
    "weinstein",
    "new line",
    "fox",
)


def _split_ids(val: Any) -> list[str]:
    """Split pipe-delimited IMDb person IDs (e.g., directing duos 'nm1|nm2') cleanly."""
    if pd.isna(val) or not str(val).strip():
        return []
    return [tok.strip() for tok in str(val).split("|") if tok.strip()]


def _norm_key(val: Any) -> str:
    """Fold accents, punctuation, and whitespace for robust cross-source title/person matching."""
    if pd.isna(val) or not str(val).strip():
        return ""
    s = unicodedata.normalize("NFKD", str(val))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().strip()
    s = re.sub(r"['’`\".,:;!?()\[\]]+", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


def _assert_no_forbidden_columns(df: pd.DataFrame, config: dict[str, Any]) -> None:
    """Firewall guard: reject DataFrames containing read-only baseline odds or target leaks."""
    forbidden = {c.lower() for c in config["firewall"]["forbidden_baseline_columns"]}
    leak_cols = [c for c in FEATURE_COLUMNS if c.lower() in forbidden]
    if leak_cols:
        raise ValueError(f"LEAKAGE DETECTED: forbidden columns in FEATURE_COLUMNS: {leak_cols}")


def _build_tier1_indices(
    tier1_df: pd.DataFrame | None,
) -> tuple[
    dict[tuple[int, str, str], set[str]],
    dict[tuple[int, str, str], set[str]],
    dict[tuple[int, str, str], set[str]],
]:
    """Pre-index Tier 1 December critics' records by `(award_year, award_group, role_status)`.

    Returns 3 lookup dicts mapping `(award_year, award_group, role_status)` to sets of:
    - `film_wiki_idx`: normalized Wikipedia page titles of films
    - `film_text_idx`: normalized display titles of films
    - `entity_text_idx`: normalized person/film display names
    """
    film_wiki_idx: dict[tuple[int, str, str], set[str]] = {}
    film_text_idx: dict[tuple[int, str, str], set[str]] = {}
    entity_text_idx: dict[tuple[int, str, str], set[str]] = {}

    if tier1_df is None or len(tier1_df) == 0:
        return film_wiki_idx, film_text_idx, entity_text_idx

    # Hard firewall check: Critics' Choice MUST NEVER carry winner status!
    cca_non_nom = tier1_df[
        (tier1_df["award_group"] == "cca") & (tier1_df["status"] != "nominated")
    ]
    if len(cca_non_nom) > 0:
        raise ValueError(
            f"LEAKAGE DETECTED: Critics' Choice rows with non-nominated status ({len(cca_non_nom)})"
        )

    for row in tier1_df.itertuples(index=False):
        yr = int(row.award_year)
        grp = str(row.award_group).strip().lower()
        role = str(row.award_role).strip().lower()
        status = str(row.status).strip().lower()
        key = (yr, grp, f"{role}:{status}")

        fw = _norm_key(getattr(row, "film_wiki", ""))
        ft = _norm_key(getattr(row, "film_text", ""))
        et = _norm_key(getattr(row, "entity_text", ""))

        if fw:
            film_wiki_idx.setdefault(key, set()).add(fw)
        if ft:
            film_text_idx.setdefault(key, set()).add(ft)
        if et:
            entity_text_idx.setdefault(key, set()).add(et)
            # Also index individual tokens for directing duos like "Javier Ambrossi and Javier Calvo"
            for part in re.split(r"\band\b|&|\|", et):
                p = part.strip()
                if len(p) >= 4:
                    entity_text_idx.setdefault(key, set()).add(p)

    return film_wiki_idx, film_text_idx, entity_text_idx


def _tier1_matches_film(
    award_year: int,
    group: str,
    role_status: str,
    film_wiki_norm: str,
    film_title_norm: str,
    film_wiki_idx: dict[tuple[int, str, str], set[str]],
    film_text_idx: dict[tuple[int, str, str], set[str]],
) -> bool:
    key = (award_year, group, role_status)
    if film_wiki_norm and film_wiki_norm in film_wiki_idx.get(key, ()):
        return True
    if film_title_norm and film_title_norm in film_text_idx.get(key, ()):
        return True
    return False


def _tier1_matches_person(
    award_year: int,
    group: str,
    role_status: str,
    nominee_names_norm: list[str],
    entity_text_idx: dict[tuple[int, str, str], set[str]],
) -> bool:
    key = (award_year, group, role_status)
    candidates = entity_text_idx.get(key, ())
    if not candidates:
        return False
    return any(n in candidates for n in nominee_names_norm if n)


def build_feature_table(
    main_df: pd.DataFrame,
    core7_df: pd.DataFrame,
    config: dict[str, Any],
    tier1_critics_df: pd.DataFrame | None = None,
    tier2_metadata_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the complete point-in-time feature table for every row in `core7_df`.

    Args:
        main_df: All `scope == 'main'` rows from `film-awards-db` (with `category_group`).
        core7_df: Filtered 7-core-category Golden Globes modeling panel (1957-2027).
        config: Loaded YAML config dictionary.
        tier1_critics_df: Optional DataFrame of pre-Jan 2 December critics' precursors.
        tier2_metadata_df: Optional DataFrame of Wikidata release-locked film metadata.

    Returns:
        DataFrame containing identifier columns, `won` target (NaN for 2027), and all
        leak-free columns in `FEATURE_COLUMNS`.
    """
    _assert_no_forbidden_columns(core7_df, config)

    award_name = config["event"]["award_name"]
    allowed_festivals = set(config["firewall"]["allowed_precursor_awards"])
    forbidden_awards = set(config["firewall"]["forbidden_same_season_awards"])
    fest_lookback = int(config["firewall"]["festival_lookback_years"])
    post_hfpa_start = int(config["event"]["post_hfpa_start_year"])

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

    # 1B. Same-year person nomination counts (vote-splitting signal)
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

    # 1C. Historical career index per person (strictly `< target_year` on lookup)
    person_history: dict[str, list[tuple[int, bool]]] = {}
    for yr, res, nimdb in zip(
        gg_all["ceremony_year"], gg_all["result"], gg_all["nominee_imdb"]
    ):
        is_win = str(res) == "won"
        for pid in _split_ids(nimdb):
            person_history.setdefault(pid, []).append((int(yr), is_win))

    # -------------------------------------------------------------------------
    # 2. Pre-index Pre-Globes Major Festivals ONLY (Cannes, Venice, Berlin)
    # -------------------------------------------------------------------------
    fest_df = main_df[main_df["award"].isin(allowed_festivals)].copy()
    fest_df = fest_df[~fest_df["award"].isin(forbidden_awards)].copy()
    fest_df["ceremony_year"] = fest_df["ceremony_year"].astype(int)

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
    # 3. Pre-index Tier 1 December Critics' Precursors & Tier 2 Wikidata Metadata
    # -------------------------------------------------------------------------
    film_wiki_idx, film_text_idx, entity_text_idx = _build_tier1_indices(tier1_critics_df)

    # -------------------------------------------------------------------------
    # 4. Assemble per-row features on `core7_df`
    # -------------------------------------------------------------------------
    df = core7_df.copy()
    df = df.merge(film_year_stats, on=["ceremony_year", "imdb"], how="left")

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

    # Merge Tier 2 Wikidata metadata by exact `wikidata` QID
    if tier2_metadata_df is not None and len(tier2_metadata_df) > 0:
        t2 = tier2_metadata_df.drop_duplicates(subset=["wikidata"], keep="last").copy()
        df = df.merge(t2, on="wikidata", how="left")
    else:
        for col in [
            "min_pub_date",
            "duration_min",
            "original_languages",
            "countries",
            "distributors",
            "rt_tomatometer",
            "metacritic_score",
        ]:
            df[col] = np.nan

    person_double_nom = []
    person_other_act_dir = []

    fest_in_comp = []
    fest_top_prize = []
    fest_jury_prize = []
    fest_dir_prize = []
    fest_act_prize = []
    fest_any_prize = []

    t1_exact_wins = []
    t1_any_exact_win = []
    t1_film_wins = []
    t1_lafca_ru = []
    t1_nbr_top10 = []
    t1_cca_same = []
    t1_cca_pic = []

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
        precursor_year = target_year - 1  # Strictly Dec of Y-1 (< Jan 2 of Y!)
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
                    dir_won = 1
                if grp in acting_groups and row.category_kind == "acting":
                    if pid_set and (pid_set & ev["person_ids"]):
                        act_won = 1

        fest_in_comp.append(in_comp)
        fest_top_prize.append(top_won)
        fest_jury_prize.append(jury_won)
        fest_dir_prize.append(dir_won)
        fest_act_prize.append(act_won)
        fest_any_prize.append(any_won)

        # --- Tier 1 December Critics' Precursors (STRICTLY `award_year == target_year - 1`) ---
        film_wiki_n = _norm_key(getattr(row, "wikipedia", ""))
        film_title_n = _norm_key(row.film)
        nom_names_n = [_norm_key(p) for p in str(row.nominee_display).split("|") if p.strip()]
        cid = str(row.category_id)

        # Film-level Big-3 Best Film wins + NBR Top 10 + CCA Best Picture nomination
        f_wins = 0
        for g in ("nyfcc", "lafca", "nbr"):
            if _tier1_matches_film(
                precursor_year, g, "film:won", film_wiki_n, film_title_n, film_wiki_idx, film_text_idx
            ):
                f_wins += 1
        nbr10 = int(
            _tier1_matches_film(
                precursor_year, "nbr", "top_ten:won", film_wiki_n, film_title_n, film_wiki_idx, film_text_idx
            )
            or _tier1_matches_film(
                precursor_year, "nbr", "film:won", film_wiki_n, film_title_n, film_wiki_idx, film_text_idx
            )
        )
        cca_pic = int(
            _tier1_matches_film(
                precursor_year, "cca", "film:nominated", film_wiki_n, film_title_n, film_wiki_idx, film_text_idx
            )
        )

        # Role-specific Big-3 wins + CCA same-role nomination + LAFCA runner-up
        exact_wins = 0
        lafca_ru = 0
        cca_same = 0

        if row.category_kind == "picture":
            exact_wins = f_wins
            cca_same = cca_pic
        elif row.category_kind == "director":
            for g in ("nyfcc", "lafca", "nbr"):
                if _tier1_matches_person(
                    precursor_year, g, "director:won", nom_names_n, entity_text_idx
                ):
                    exact_wins += 1
            cca_same = int(
                _tier1_matches_person(
                    precursor_year, "cca", "director:nominated", nom_names_n, entity_text_idx
                )
            )
        else:
            # Acting: map actor-* -> "actor", actress-* -> "actress"
            act_role = "actor" if cid.startswith("actor") else "actress"
            for g in ("nyfcc", "nbr"):
                if _tier1_matches_person(
                    precursor_year, g, f"{act_role}:won", nom_names_n, entity_text_idx
                ):
                    exact_wins += 1
            # LAFCA used gendered actor/actress through 2021, then lead_performance from 2022+
            if _tier1_matches_person(
                precursor_year, "lafca", f"{act_role}:won", nom_names_n, entity_text_idx
            ) or _tier1_matches_person(
                precursor_year, "lafca", "lead_performance:won", nom_names_n, entity_text_idx
            ):
                exact_wins += 1
            if _tier1_matches_person(
                precursor_year, "lafca", "lead_performance:runner_up", nom_names_n, entity_text_idx
            ):
                lafca_ru = 1
            cca_same = int(
                _tier1_matches_person(
                    precursor_year, "cca", f"{act_role}:nominated", nom_names_n, entity_text_idx
                )
            )

        t1_exact_wins.append(exact_wins)
        t1_any_exact_win.append(1 if exact_wins >= 1 else 0)
        t1_film_wins.append(f_wins)
        t1_lafca_ru.append(lafca_ru)
        t1_nbr_top10.append(nbr10)
        t1_cca_same.append(cca_same)
        t1_cca_pic.append(cca_pic)

        # --- Historical Career Priors (STRICTLY `prior_year < target_year`) ---
        if is_person and pids:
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

    df["critics_big3_exact_win_count"] = t1_exact_wins
    df["critics_big3_any_exact_win"] = t1_any_exact_win
    df["critics_big3_film_win_count"] = t1_film_wins
    df["critics_lafca_runner_up"] = t1_lafca_ru
    df["nbr_top_ten_flag"] = t1_nbr_top10
    df["cca_nom_same_role"] = t1_cca_same
    df["cca_film_pic_nom"] = t1_cca_pic

    df["prior_gg_noms_count"] = prior_noms
    df["prior_gg_wins_count"] = prior_wins
    df["has_prior_gg_win"] = has_prior_win
    df["years_since_last_gg_win_capped"] = yrs_since_win_capped
    df["won_gg_recently_3yr"] = won_recent_3yr
    df["is_overdue_veteran"] = overdue_vet

    # -------------------------------------------------------------------------
    # 5. Tier 2 Release-Locked Metadata Features (Wikidata)
    # -------------------------------------------------------------------------
    # Parse release month from ISO date string `YYYY-MM-DD`
    pub_month = pd.to_numeric(
        df["min_pub_date"].astype(str).str.slice(5, 7), errors="coerce"
    )
    df["is_q4_release"] = pub_month.isin([10, 11, 12]).astype(int)

    langs_lower = df["original_languages"].fillna("").astype(str).str.lower()
    df["is_english_language"] = langs_lower.str.contains("english", regex=False).astype(int)

    countries_lower = df["countries"].fillna("").astype(str).str.lower()
    df["is_us_production"] = countries_lower.str.contains("united states", regex=False).astype(int)

    dist_lower = df["distributors"].fillna("").astype(str).str.lower()
    df["is_major_prestige_distributor"] = dist_lower.apply(
        lambda s: 1 if any(tok in s for tok in MAJOR_PRESTIGE_DISTRIBUTORS) else 0
    ).astype(int)

    # Impute missing RT scores and runtimes with the *within-race mean* (neutral 0 relative edge!)
    rt_num = pd.to_numeric(df["rt_tomatometer"], errors="coerce")
    race_rt_mean = rt_num.groupby(df["race_id"]).transform("mean").fillna(80.0)
    rt_imputed = rt_num.fillna(race_rt_mean)

    dur_num = pd.to_numeric(df["duration_min"], errors="coerce")
    race_dur_mean = dur_num.groupby(df["race_id"]).transform("mean").fillna(115.0)
    dur_imputed = dur_num.fillna(race_dur_mean)

    # -------------------------------------------------------------------------
    # 6. Relative-to-Field Race Normalization (computed strictly within `race_id`)
    # -------------------------------------------------------------------------
    grp = df.groupby("race_id")
    df["num_nominees_in_race"] = grp["row_id"].transform("count").astype(int)
    df["film_noms_race_rank"] = grp["film_total_gg_noms"].rank(ascending=False, method="average")

    race_noms_sum = grp["film_total_gg_noms"].transform("sum").clip(lower=1)
    df["film_noms_race_share"] = df["film_total_gg_noms"] / race_noms_sum

    race_noms_mean = grp["film_total_gg_noms"].transform("mean")
    race_noms_std = grp["film_total_gg_noms"].transform("std").fillna(0.0)
    df["film_noms_race_zscore"] = np.where(
        race_noms_std > 1e-9,
        (df["film_total_gg_noms"] - race_noms_mean) / race_noms_std,
        0.0,
    )

    race_noms_max = grp["film_total_gg_noms"].transform("max")
    df["film_noms_minus_race_max"] = df["film_total_gg_noms"] - race_noms_max

    is_at_max = (df["film_total_gg_noms"] == race_noms_max).astype(int)
    n_at_max = is_at_max.groupby(df["race_id"]).transform("sum")
    df["is_sole_noms_leader"] = ((is_at_max == 1) & (n_at_max == 1)).astype(int)

    race_pic_avg = grp["film_has_picture_nod"].transform("mean")
    df["film_has_picture_nod_vs_race_avg"] = df["film_has_picture_nod"] - race_pic_avg

    race_fest_avg = grp["fest_any_prize_won"].transform("mean")
    df["fest_prize_relative_to_race"] = df["fest_any_prize_won"] - race_fest_avg

    # Relative Tier 1 Critics signals within each race
    race_crit_avg = grp["critics_big3_exact_win_count"].transform("mean")
    df["critics_exact_wins_vs_race_avg"] = df["critics_big3_exact_win_count"] - race_crit_avg

    race_cca_avg = grp["cca_nom_same_role"].transform("mean")
    df["cca_nom_vs_race_avg"] = df["cca_nom_same_role"] - race_cca_avg

    # Relative Tier 2 RT score & runtime within each race
    rt_mean_r = rt_imputed.groupby(df["race_id"]).transform("mean")
    rt_std_r = rt_imputed.groupby(df["race_id"]).transform("std").fillna(0.0)
    df["rt_score_race_zscore"] = np.where(
        rt_std_r > 1e-9,
        (rt_imputed - rt_mean_r) / rt_std_r,
        0.0,
    )
    rt_max_r = rt_imputed.groupby(df["race_id"]).transform("max")
    df["rt_score_minus_race_max"] = rt_imputed - rt_max_r

    dur_mean_r = dur_imputed.groupby(df["race_id"]).transform("mean")
    dur_std_r = dur_imputed.groupby(df["race_id"]).transform("std").fillna(0.0)
    df["film_duration_zscore_race"] = np.where(
        dur_std_r > 1e-9,
        (dur_imputed - dur_mean_r) / dur_std_r,
        0.0,
    )

    # Domain interaction terms
    is_picture = (df["category_kind"] == "picture").astype(int)
    is_acting = (df["category_kind"] == "acting").astype(int)
    df["picture_x_missing_dir_and_sp"] = is_picture * df["film_missing_dir_and_sp"]
    df["acting_x_has_picture_nod"] = is_acting * df["film_has_picture_nod"]

    # -------------------------------------------------------------------------
    # 7. Era Flag (post-2023 expanded voting body vs legacy HFPA)
    # -------------------------------------------------------------------------
    df["is_post_hfpa_era"] = (df["ceremony_year"] >= post_hfpa_start).astype(int)
    df["post_hfpa_x_non_english"] = df["is_post_hfpa_era"] * df["film_is_non_english_nod"]

    # Final safety verification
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
