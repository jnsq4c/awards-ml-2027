"""Automated zero-leakage and point-in-time firewall tests.

These tests intentionally inject synthetic future-ceremony wins, same-season
BAFTA/Oscar wins, and same-year Golden Globe win mutations into the raw dataset
and assert that the feature matrix for target year Y is 100% INVARIANT to them.
If any feature ever leaks future or post-ballot-lock information, these tests fail loudly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import FEATURE_COLUMNS, build_feature_table
from src.ingest.fetch_data import fetch_all_raw_data, load_config
from src.ingest.normalize import load_and_normalize_awards
from src.ingest.tier1_critics import fetch_or_load_tier1_critics
from src.ingest.tier2_metadata import fetch_or_load_tier2_metadata


@pytest.fixture(scope="module")
def pipeline_data():
    cfg = load_config("configs/globes_2027.yaml")
    paths = fetch_all_raw_data(cfg)
    main_df, core7_df, audit = load_and_normalize_awards(
        paths["awards_db"], paths["category_map"], cfg
    )
    tier1_df = fetch_or_load_tier1_critics(cfg["paths"]["tier1_critics_csv"])
    tier2_df = fetch_or_load_tier2_metadata(
        core7_df["wikidata"].dropna().unique().tolist(),
        cfg["paths"]["tier2_metadata_csv"],
    )
    features_df = build_feature_table(
        main_df, core7_df, cfg, tier1_critics_df=tier1_df, tier2_metadata_df=tier2_df
    )
    return cfg, main_df, core7_df, features_df, tier1_df, tier2_df


def test_no_forbidden_baseline_or_target_columns_in_features(pipeline_data):
    """Firewall Rule 1: Swarm, Kalshi, Polymarket, and target columns never enter X."""
    cfg, _, _, features_df, _, _ = pipeline_data
    forbidden = {c.lower() for c in cfg["firewall"]["forbidden_baseline_columns"]}

    for col in FEATURE_COLUMNS:
        low = col.lower()
        assert low not in forbidden, f"Forbidden column '{col}' found in FEATURE_COLUMNS!"
        for bad_tok in ("kalshi", "polymarket", "swarm", "market", "odds", "bafta", "oscar"):
            assert bad_tok not in low, f"Suspicious token '{bad_tok}' in feature name '{col}'!"

    # Also verify no NaNs in features across all years including 2027
    assert not features_df[FEATURE_COLUMNS].isna().any().any()


def test_features_invariant_to_same_year_gg_results(pipeline_data):
    """Point-in-time test: flipping same-year Golden Globes winners must NOT change any feature."""
    cfg, main_df, core7_df, baseline_feats, tier1_df, tier2_df = pipeline_data

    # Flip all 2026 Golden Globes results (nominated <-> won)
    mutated_main = main_df.copy()
    mask_2026 = (mutated_main["award"] == "Golden Globes") & (mutated_main["ceremony_year"] == 2026)
    mutated_main.loc[mask_2026, "result"] = np.where(
        mutated_main.loc[mask_2026, "result"] == "won", "nominated", "won"
    )

    mutated_feats = build_feature_table(
        mutated_main, core7_df, cfg, tier1_critics_df=tier1_df, tier2_metadata_df=tier2_df
    )

    # Every 2026 feature MUST be bit-for-bit identical (because 2026 winners are unknown before Jan 2026 ceremony!)
    b26 = baseline_feats[baseline_feats["ceremony_year"] == 2026][FEATURE_COLUMNS].reset_index(drop=True)
    m26 = mutated_feats[mutated_feats["ceremony_year"] == 2026][FEATURE_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(b26, m26, check_exact=True)


def test_features_invariant_to_future_ceremonies(pipeline_data):
    """Firewall Rule 2: Adding/mutating ceremonies > Y must NOT affect features for year <= Y."""
    cfg, main_df, core7_df, baseline_feats, tier1_df, tier2_df = pipeline_data

    # Inject a fake 2028 Golden Globe win and 2027 Cannes Palme d'Or for a 2027 nominee ('The Odyssey')
    fake_rows = pd.DataFrame(
        [
            {
                "row_id": 9999991,
                "award": "Golden Globes",
                "ceremony_year": 2028,
                "ceremony": "85th Golden Globe Awards",
                "category": "Best Director",
                "category_label": "Best Director",
                "result": "won",
                "film": "The Odyssey",
                "imdb": "tt33764258",
                "nominees": "Christopher Nolan",
                "nominee_imdb": "nm0634240",
                "scope": "main",
                "category_group": "Best Director",
            },
            {
                "row_id": 9999992,
                "award": "Cannes",
                "ceremony_year": 2027,
                "ceremony": "2027 Cannes Film Festival",
                "category": "Palme d'Or",
                "category_label": "Palme d'Or",
                "result": "won",
                "film": "The Odyssey",
                "imdb": "tt33764258",
                "nominees": "Christopher Nolan",
                "nominee_imdb": "nm0634240",
                "scope": "main",
                "category_group": "Top Prize",
            },
        ]
    )
    mutated_main = pd.concat([main_df, fake_rows], ignore_index=True)
    mutated_feats = build_feature_table(
        mutated_main, core7_df, cfg, tier1_critics_df=tier1_df, tier2_metadata_df=tier2_df
    )

    # All features for <= 2027 must be 100% unchanged!
    b27 = baseline_feats[baseline_feats["ceremony_year"] <= 2027][FEATURE_COLUMNS].reset_index(drop=True)
    m27 = mutated_feats[mutated_feats["ceremony_year"] <= 2027][FEATURE_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(b27, m27, check_exact=True)


def test_features_strictly_exclude_bafta_and_oscars(pipeline_data):
    """Firewall Rule 3: Same-season or historical BAFTA/Oscar rows must NOT affect GG features."""
    cfg, main_df, core7_df, baseline_feats, tier1_df, tier2_df = pipeline_data

    # Drop ALL BAFTA rows AND inject fake 2026/2027 BAFTA & Oscars wins for 2027 nominees
    no_bafta_main = main_df[main_df["award"] != "BAFTA"].copy()
    feats_no_bafta = build_feature_table(
        no_bafta_main, core7_df, cfg, tier1_critics_df=tier1_df, tier2_metadata_df=tier2_df
    )
    pd.testing.assert_frame_equal(
        baseline_feats[FEATURE_COLUMNS].reset_index(drop=True),
        feats_no_bafta[FEATURE_COLUMNS].reset_index(drop=True),
        check_exact=True,
    )

    fake_post_globes = pd.DataFrame(
        [
            {
                "row_id": 9999993,
                "award": "BAFTA",
                "ceremony_year": 2026,
                "ceremony": "79th BAFTA",
                "category": "Best Film",
                "category_label": "Best Film",
                "result": "won",
                "film": "The Odyssey",
                "imdb": "tt33764258",
                "nominees": "Christopher Nolan",
                "nominee_imdb": "nm0634240",
                "scope": "main",
                "category_group": "Top Prize",
            },
            {
                "row_id": 9999994,
                "award": "Oscars",
                "ceremony_year": 2026,
                "ceremony": "98th Academy Awards",
                "category": "Best Picture",
                "category_label": "Best Picture",
                "result": "won",
                "film": "La bola negra",
                "imdb": "tt35511966",
                "nominees": "Javier Ambrossi|Javier Calvo",
                "nominee_imdb": "nm1982169|nm2566876",
                "scope": "main",
                "category_group": "Top Prize",
            },
        ]
    )
    mutated_main = pd.concat([main_df, fake_post_globes], ignore_index=True)
    feats_with_fake = build_feature_table(
        mutated_main, core7_df, cfg, tier1_critics_df=tier1_df, tier2_metadata_df=tier2_df
    )
    pd.testing.assert_frame_equal(
        baseline_feats[FEATURE_COLUMNS].reset_index(drop=True),
        feats_with_fake[FEATURE_COLUMNS].reset_index(drop=True),
        check_exact=True,
    )


def test_tier1_critics_firewall_blocks_cca_winners_and_future_years(pipeline_data):
    """Tier 1 Firewall: Reject CCA winners (Jan 3+ post-lock) & ignore future-year critics awards."""
    cfg, main_df, core7_df, baseline_feats, tier1_df, tier2_df = pipeline_data

    # 1. Injecting a CCA winner row must immediately raise ValueError
    bad_tier1 = pd.concat(
        [
            tier1_df,
            pd.DataFrame(
                [
                    {
                        "award_group": "cca",
                        "award_role": "film",
                        "award_year": 2026,
                        "status": "won",
                        "entity_text": "The Odyssey",
                        "entity_wiki": "The Odyssey (2026 film)",
                        "film_text": "The Odyssey",
                        "film_wiki": "The Odyssey (2026 film)",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="LEAKAGE DETECTED"):
        build_feature_table(
            main_df, core7_df, cfg, tier1_critics_df=bad_tier1, tier2_metadata_df=tier2_df
        )

    # 2. Injecting a Dec 2027 NYFCC win (award_year=2027) must NOT change 2027 Globes features
    future_tier1 = pd.concat(
        [
            tier1_df,
            pd.DataFrame(
                [
                    {
                        "award_group": "nyfcc",
                        "award_role": "film",
                        "award_year": 2027,
                        "status": "won",
                        "entity_text": "Club Kid",
                        "entity_wiki": "Club Kid (film)",
                        "film_text": "Club Kid",
                        "film_wiki": "Club Kid (film)",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    mutated_feats = build_feature_table(
        main_df, core7_df, cfg, tier1_critics_df=future_tier1, tier2_metadata_df=tier2_df
    )
    pd.testing.assert_frame_equal(
        baseline_feats[FEATURE_COLUMNS].reset_index(drop=True),
        mutated_feats[FEATURE_COLUMNS].reset_index(drop=True),
        check_exact=True,
    )


def test_2027_known_structural_features_spot_check(pipeline_data):
    """Sanity-check concrete 2027 domain facts (festival prizes, Tier 1 critics, double noms)."""
    _, _, _, feats, _, _ = pipeline_data
    f27 = feats[feats["ceremony_year"] == 2027].copy()
    assert len(f27) == 42  # 7 categories x 6 nominees

    # Fjord won Palme d'Or at Cannes 2026 (< 2027) and missed both Director & Screenplay
    fjord_pic = f27[(f27["category_id"] == "picture-drama") & (f27["film"] == "Fjord")].iloc[0]
    assert fjord_pic["fest_top_prize_won"] == 1
    assert fjord_pic["film_missing_dir_and_sp"] == 1
    assert fjord_pic["picture_x_missing_dir_and_sp"] == 1

    # John Malkovich won Volpi Cup (Venice 2026) + NBR Best Actor (Dec 2026) + CCA nod
    malk = f27[(f27["category_id"] == "actor-comedy") & (f27["nominee_display"] == "John Malkovich")].iloc[0]
    assert malk["fest_acting_prize_won"] == 1
    assert malk["critics_big3_exact_win_count"] == 1
    assert malk["cca_nom_same_role"] == 1

    # Jeon Do-yeon swept NYFCC + LAFCA (2 Big-3 wins) + CCA nod in Dec 2026
    jeon = f27[(f27["category_id"] == "actress-drama") & (f27["nominee_display"] == "Jeon Do-yeon")].iloc[0]
    assert jeon["critics_big3_exact_win_count"] == 2
    assert jeon["cca_nom_same_role"] == 1

    # Andrew Scott won LAFCA Lead Performance + CCA nod in Dec 2026
    scott = f27[(f27["category_id"] == "actor-drama") & (f27["nominee_display"] == "Andrew Scott")].iloc[0]
    assert scott["critics_big3_exact_win_count"] == 1
    assert scott["cca_nom_same_role"] == 1

    # Sandra Huller is double-nominated + Berlin Silver Bear + NBR Best Actress
    huller = f27[(f27["category_id"] == "actress-drama") & (f27["nominee_display"] == "Sandra Hüller")].iloc[0]
    assert huller["person_double_nom_flag"] == 1
    assert huller["person_other_acting_or_dir_nom_flag"] == 1
    assert huller["fest_acting_prize_won"] == 1
    assert huller["critics_big3_exact_win_count"] == 1

    # Olivia Wilde is double-nominated in Lead Actress M/C + Best Director
    wilde_act = f27[(f27["category_id"] == "actress-comedy") & (f27["nominee_display"] == "Olivia Wilde")].iloc[0]
    assert wilde_act["person_double_nom_flag"] == 1
    assert wilde_act["person_other_acting_or_dir_nom_flag"] == 1

    # The Odyssey has 9 nominations, Director nod, NO Screenplay nod, NBR Top 10
    odyssey = f27[(f27["category_id"] == "picture-drama") & (f27["film"] == "The Odyssey")].iloc[0]
    assert odyssey["film_total_gg_noms"] == 9
    assert odyssey["film_has_director_nod"] == 1
    assert odyssey["film_has_screenplay_nod"] == 0
    assert odyssey["film_missing_dir_and_sp"] == 0
    assert odyssey["nbr_top_ten_flag"] == 1


def test_expanding_window_cv_never_leaks_eval_year_targets(pipeline_data):
    """Firewall Rule 4: Flipping labels in eval year Y must NOT change predictions for year Y."""
    from src.models.logistic import ConditionalLogitModel

    cfg, _, _, feats, _, _ = pipeline_data
    eval_year = 2026

    train_a = feats[feats["ceremony_year"] < eval_year].copy()
    test_a = feats[feats["ceremony_year"] == eval_year].copy()

    # Mutate 2026 targets inside a copy of test_a
    test_b = test_a.copy()
    test_b["won"] = 1.0 - test_b["won"]

    model = ConditionalLogitModel(c_grid=[0.1, 0.5], inner_val_years=5).fit(train_a)
    probs_a = model.predict_proba(test_a)
    probs_b = model.predict_proba(test_b)

    np.testing.assert_allclose(probs_a, probs_b, atol=1e-12)

    # Every race in 2026 must sum cleanly to 1.0
    race_sums = pd.Series(probs_a).groupby(test_a["race_id"].to_numpy()).sum()
    np.testing.assert_allclose(race_sums.to_numpy(), 1.0, atol=1e-9)


def test_baseline_alignment_is_100_percent_and_strict(pipeline_data):
    """Verify 42/42 alignment across all 7 categories and ensure mismatches raise ValueError."""
    from src.ingest.baselines import load_and_align_2027_baselines
    from src.ingest.fetch_data import fetch_all_raw_data

    cfg, _, core7_df, _, _, _ = pipeline_data
    paths = fetch_all_raw_data(cfg)
    core7_2027 = core7_df[core7_df["ceremony_year"] == 2027].copy()

    aligned = load_and_align_2027_baselines(
        paths["ground_truth"], paths["sweep_v1_2_n100"], core7_2027, cfg
    )
    assert len(aligned) == 42
    assert aligned["category_id"].nunique() == 7

    # Dropping one 2027 DB row must fail loudly instead of silently dropping
    with pytest.raises(ValueError, match="Baseline alignment failed"):
        load_and_align_2027_baselines(
            paths["ground_truth"],
            paths["sweep_v1_2_n100"],
            core7_2027.iloc[1:].copy(),
            cfg,
        )

