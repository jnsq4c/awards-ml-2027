#!/usr/bin/env python3
"""End-to-end reproducible ML pipeline for the 84th Golden Globes (2027).

Stages:
1. Fetch/verify immutable raw datasets (`fluzao/film-awards-db`, Tier 1 December critics'
   precursors from Wikipedia, Tier 2 release-locked metadata & RT scores from Wikidata,
   plus read-only Swarm/Kalshi/Polymarket comparison baselines).
2. Filter to `scope == 'main'`, map categories via `category-map.csv`, audit quality.
3. Engineer strictly point-in-time, leak-free per-nominee features (`data/processed/`).
4. Run strict expanding-window CV (2010-2026 & 2024-2026 post-HFPA slice) across:
   - Model 0A: Uniform (1 / N)
   - Model 0B: Noms-Proportional Heuristic
   - Model 1: Regularized Logistic Regression (Conditional Logit + GelmanScaler + Softmax)
   - Model 2: Conservative LightGBM (Shallow Trees + Softmax)
5. Fit final models on all historical data through 2026 and predict all 7 categories
   for 2027, then join read-only Swarm v1.2.0 / Kalshi / Polymarket baselines strictly
   post-prediction to write `outputs/globes_2027_ml_predictions.json` and
   `outputs/GLOBES_2027_HEAD_TO_HEAD.md`.
"""

from __future__ import annotations

import os

# Prevent OpenBLAS/OMP thread-pool contention on small (~2,500x49) tabular matrices (~20x faster)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from pathlib import Path

from src.eval.backtest import run_expanding_window_cv
from src.eval.head_to_head import build_2027_head_to_head, save_outputs
from src.features.build_features import build_feature_table
from src.ingest.baselines import load_and_align_2027_baselines
from src.ingest.fetch_data import fetch_all_raw_data, load_config
from src.ingest.normalize import load_and_normalize_awards
from src.ingest.tier1_critics import fetch_or_load_tier1_critics
from src.ingest.tier2_metadata import fetch_or_load_tier2_metadata
from src.models.gbm import LightGBMRaceModel
from src.models.logistic import ConditionalLogitModel


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the leak-free 2027 Golden Globes tabular ML pipeline."
    )
    parser.add_argument(
        "--config",
        default="configs/globes_2027.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download raw upstream CSV/JSON/Wikipedia/Wikidata caches even if present locally.",
    )
    args = parser.parse_args()

    root_dir = Path(__file__).resolve().parent.parent
    config_path = root_dir / args.config
    config = load_config(config_path)

    print("[1/5] Fetching / verifying raw datasets...")
    paths = fetch_all_raw_data(config, root_dir=root_dir, force=args.force_download)

    print("[2/5] Normalizing film-awards-db (scope == 'main') & loading Tier 1 + Tier 2 data...")
    main_df, core7_df, audit = load_and_normalize_awards(
        paths["awards_db"], paths["category_map"], config
    )
    tier1_df = fetch_or_load_tier1_critics(
        cache_path=root_dir / config["paths"]["tier1_critics_csv"],
        force=args.force_download,
    )
    tier2_df = fetch_or_load_tier2_metadata(
        qids=core7_df["wikidata"].dropna().unique().tolist(),
        cache_path=root_dir / config["paths"]["tier2_metadata_csv"],
        force=args.force_download,
    )
    print(
        f"      Main scope rows: {audit.main_scope_rows:,} | "
        f"Core-7 modeling panel: {audit.gg_core7_modeling_rows:,} rows across "
        f"{audit.gg_core7_modeling_races} races ({audit.gg_core7_year_min}-{audit.gg_core7_year_max})"
    )
    print(
        f"      Tier 1 December critics rows: {len(tier1_df):,} | "
        f"Tier 2 Wikidata film metadata rows: {len(tier2_df):,}"
    )

    print("[3/5] Building strictly point-in-time feature matrix (49 features)...")
    features_df = build_feature_table(
        main_df,
        core7_df,
        config,
        tier1_critics_df=tier1_df,
        tier2_metadata_df=tier2_df,
    )
    processed_dir = root_dir / config["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    features_path = processed_dir / "globes_core7_features.csv"
    features_df.to_csv(features_path, index=False)
    print(f"      Saved clean feature table -> {features_path.relative_to(root_dir)}")

    print("[4/5] Running strict expanding-window CV (2010-2026 & 2024-2026 post-HFPA)...")
    oof_df, cv_summary = run_expanding_window_cv(features_df, config)
    oof_path = processed_dir / "cv_oof_predictions_2010_2026.csv"
    oof_df.to_csv(oof_path, index=False)

    print("\n--- OUT-OF-SAMPLE BACKTEST SCORECARD (2010-2026, 119 races) ---")
    for mkey, label in cv_summary["model_labels"].items():
        m = cv_summary["overall_2010_2026"][mkey]
        print(
            f"  {label:<58s} | LogLoss={m['log_loss_race']:.4f} | "
            f"Brier={m['brier_nominee']:.5f} | Top1={m['top1_accuracy']*100:5.1f}% | ECE={m['ece']:.4f}"
        )

    print("\n--- POST-HFPA SLICE (2024-2026, 21 races) ---")
    for mkey, label in cv_summary["model_labels"].items():
        m = cv_summary["post_hfpa_2024_2026"][mkey]
        print(
            f"  {label:<58s} | LogLoss={m['log_loss_race']:.4f} | "
            f"Brier={m['brier_nominee']:.5f} | Top1={m['top1_accuracy']*100:5.1f}% | ECE={m['ece']:.4f}"
        )

    primary_key = cv_summary["best_ml_model_key"]
    print(f"\n  Selected Primary ML Model: {cv_summary['model_labels'][primary_key]}")

    print("\n[5/5] Training final models on 1957-2026 & predicting 84th Golden Globes (2027)...")
    predict_year = int(config["event"]["predict_year"])
    train_all_df = features_df[features_df["ceremony_year"] < predict_year].copy()
    pred_2027_df = features_df[features_df["ceremony_year"] == predict_year].copy()

    lr_cfg = config["models"]["logistic_regression"]
    gbm_cfg = config["models"]["lightgbm"]

    model_1 = ConditionalLogitModel(
        c_grid=lr_cfg["c_grid"],
        temperature_bounds=tuple(lr_cfg["temperature_bounds"]),
    ).fit(train_all_df)

    model_2 = LightGBMRaceModel(
        params=gbm_cfg,
        temperature_bounds=tuple(gbm_cfg["temperature_bounds"]),
    ).fit(train_all_df)

    pred_2027_df["prob_model_1_logistic"] = model_1.predict_proba(pred_2027_df)
    pred_2027_df["prob_model_2_lightgbm"] = model_2.predict_proba(pred_2027_df)

    print(
        f"      Model 1 final hyperparams: C={model_1.best_c_}, Softmax T={model_1.temperature_:.3f}"
    )
    print(f"      Model 2 final hyperparams: Softmax T={model_2.temperature_:.3f}")

    primary_model = model_1 if primary_key == "model_1_logistic" else model_2
    drivers_list = primary_model.explain_nominee_drivers(pred_2027_df, top_k=3)
    drivers_by_row_id = {
        int(rid): drv for rid, drv in zip(pred_2027_df["row_id"], drivers_list)
    }

    # POST-PREDICTION ONLY: Load & align read-only 2027 Swarm / Kalshi / Polymarket baselines
    core7_2027 = core7_df[core7_df["ceremony_year"] == predict_year].copy()
    baselines_2027 = load_and_align_2027_baselines(
        paths["ground_truth"], paths["sweep_v1_2_n100"], core7_2027, config
    )
    baselines_2027.to_csv(processed_dir / "baselines_2027_aligned_readonly.csv", index=False)

    payload, md_report = build_2027_head_to_head(
        pred_2027_df=pred_2027_df,
        baselines_2027_df=baselines_2027,
        primary_model_key=primary_key,
        drivers_by_row_id=drivers_by_row_id,
        cv_summary=cv_summary,
        model_weights_df=model_1.get_feature_weights(),
        gbm_importances_df=model_2.get_feature_importances(),
        audit_dict=audit.to_dict(),
        config=config,
    )

    json_path, md_path = save_outputs(
        payload, md_report, outputs_dir=root_dir / config["paths"]["outputs_dir"]
    )
    print(f"      Wrote JSON predictions -> {json_path.relative_to(root_dir)}")
    print(f"      Wrote Head-to-Head MD  -> {md_path.relative_to(root_dir)}")
    print("\nPipeline completed cleanly.")


if __name__ == "__main__":
    main()
