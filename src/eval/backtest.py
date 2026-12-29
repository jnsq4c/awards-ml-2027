"""Expanding-window time-series cross-validation backtester.

Why expanding-window CV instead of random k-fold CV?
Random train/test splits leak the future into the past: a model trained on 2024-2026
would "predict" 2015 while already knowing modern voting shifts, career arcs, and
same-decade film trends. Expanding-window CV enforces strict time travel rules:
for every ceremony year Y in 2010..2026, models train ONLY on ceremonies `< Y`
(including hyperparameter & temperature tuning!) and predict ceremony `Y` blind.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.eval.metrics import evaluate_predictions
from src.models.baselines import NomsProportionalBaseline, UniformBaseline
from src.models.gbm import LightGBMRaceModel
from src.models.logistic import ConditionalLogitModel


MODEL_KEYS = {
    "model_0a_uniform": "Model 0A: Uniform (1/N)",
    "model_0b_noms_heuristic": "Model 0B: Noms-Proportional Heuristic",
    "model_1_logistic": "Model 1: Regularized Logistic Regression (Conditional Logit)",
    "model_2_lightgbm": "Model 2: LightGBM (Shallow Trees + Softmax)",
}


def _make_models(config: dict[str, Any]) -> dict[str, Any]:
    lr_cfg = config["models"]["logistic_regression"]
    gbm_cfg = config["models"]["lightgbm"]
    return {
        "model_0a_uniform": UniformBaseline(),
        "model_0b_noms_heuristic": NomsProportionalBaseline(),
        "model_1_logistic": ConditionalLogitModel(
            c_grid=lr_cfg["c_grid"],
            temperature_bounds=tuple(lr_cfg["temperature_bounds"]),
        ),
        "model_2_lightgbm": LightGBMRaceModel(
            params=gbm_cfg,
            temperature_bounds=tuple(gbm_cfg["temperature_bounds"]),
        ),
    }


def run_expanding_window_cv(
    features_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run strict expanding-window CV over `cv_start_year..cv_end_year`.

    Returns:
        (oof_df, summary_dict)
        - `oof_df`: Out-of-sample predictions for every nominee in `2010..2026`.
        - `summary_dict`: Full metrics for 2010-2026, 2024-2026 post-HFPA slice,
          per-category breakdown, and fold-level hyperparameter diagnostics.
    """
    cv_start = int(config["evaluation"]["cv_start_year"])
    cv_end = int(config["evaluation"]["cv_end_year"])
    post_hfpa_start = int(config["evaluation"]["post_hfpa_start_year"])

    hist_df = features_df[features_df["ceremony_year"] <= cv_end].copy()
    if hist_df["won"].isna().any():
        raise ValueError("Historical training/eval data contains NaN targets!")

    fold_frames: list[pd.DataFrame] = []
    fold_diagnostics: list[dict[str, Any]] = []

    for eval_year in range(cv_start, cv_end + 1):
        train_df = hist_df[hist_df["ceremony_year"] < eval_year].copy()
        test_df = hist_df[hist_df["ceremony_year"] == eval_year].copy()

        # Hard temporal guardrail
        assert int(train_df["ceremony_year"].max()) < eval_year
        assert int(test_df["ceremony_year"].min()) == eval_year
        assert len(test_df) > 0, f"No test rows found for ceremony_year={eval_year}"

        models = _make_models(config)
        out = test_df[
            [
                "row_id",
                "race_id",
                "ceremony_year",
                "category_id",
                "category_display",
                "film",
                "nominee_display",
                "won",
            ]
        ].copy()

        diag: dict[str, Any] = {
            "eval_year": eval_year,
            "train_rows": int(len(train_df)),
            "train_years_max": int(train_df["ceremony_year"].max()),
        }

        for mkey, model in models.items():
            model.fit(train_df)
            out[f"prob_{mkey}"] = model.predict_proba(test_df)
            if mkey == "model_1_logistic":
                diag["lr_best_c"] = round(model.best_c_, 4)
                diag["lr_temperature"] = round(model.temperature_, 4)
            elif mkey == "model_2_lightgbm":
                diag["gbm_temperature"] = round(model.temperature_, 4)

        fold_frames.append(out)
        fold_diagnostics.append(diag)

    oof_df = pd.concat(fold_frames, ignore_index=True)
    post_hfpa_df = oof_df[oof_df["ceremony_year"] >= post_hfpa_start].copy()

    overall_metrics: dict[str, Any] = {}
    post_hfpa_metrics: dict[str, Any] = {}
    by_category_metrics: dict[str, dict[str, Any]] = {}

    for mkey in MODEL_KEYS:
        pcol = f"prob_{mkey}"
        overall_metrics[mkey] = evaluate_predictions(oof_df, pcol)
        post_hfpa_metrics[mkey] = evaluate_predictions(post_hfpa_df, pcol)

        cat_scores: dict[str, Any] = {}
        for cid, grp in oof_df.groupby("category_id"):
            cat_scores[str(cid)] = evaluate_predictions(grp, pcol)
        by_category_metrics[mkey] = cat_scores

    # Select best ML model automatically based on out-of-sample Race Log Loss (tie-break Brier)
    ml_candidates = ["model_1_logistic", "model_2_lightgbm"]
    best_model_key = min(
        ml_candidates,
        key=lambda k: (
            overall_metrics[k]["log_loss_race"],
            overall_metrics[k]["brier_nominee"],
        ),
    )

    summary = {
        "cv_window": f"{cv_start}-{cv_end}",
        "post_hfpa_window": f"{post_hfpa_start}-{cv_end}",
        "model_labels": MODEL_KEYS,
        "best_ml_model_key": best_model_key,
        "overall_2010_2026": overall_metrics,
        "post_hfpa_2024_2026": post_hfpa_metrics,
        "by_category_2010_2026": by_category_metrics,
        "fold_diagnostics": fold_diagnostics,
    }
    return oof_df, summary
