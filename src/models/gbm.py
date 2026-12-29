"""Model 2: Conservative LightGBM with per-race Softmax calibration.

Why conservative hyperparameters?
Historical awards datasets are small (~2,500 rows across 70 years). Default gradient-boosted
trees (31+ leaves, deep trees, hundreds of rounds) rapidly memorize historical quirks
and overfit out-of-sample. By constraining depth (`max_depth=3`, `num_leaves=7`),
enforcing large leaf minimums (`min_child_samples=35`), and adding strong L1/L2 penalties,
we give LightGBM a fair chance to capture real nonlinear interactions (e.g., festival prizes
x non-English x post-HFPA era) without memorizing noise.

Just like Model 1, we tune LightGBM's per-race Softmax temperature strictly on inner
expanding-window out-of-fold raw margins (`raw_score=True`) inside the training history (`< Y`).
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.build_features import FEATURE_COLUMNS
from src.models.calibration import fit_softmax_temperature, race_softmax


class LightGBMRaceModel:
    """Model 2: Regularized LightGBM Classifier + per-race Softmax temperature calibration."""

    name = "Model 2: LightGBM (Shallow Trees + Softmax Calibration)"

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
        temperature_bounds: tuple[float, float] = (0.25, 4.0),
        inner_val_years: int = 12,
    ) -> None:
        self.feature_cols = feature_cols or list(FEATURE_COLUMNS)
        default_params: dict[str, Any] = {
            "n_estimators": 120,
            "learning_rate": 0.03,
            "num_leaves": 7,
            "max_depth": 3,
            "min_child_samples": 35,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "random_state": 42,
            "verbosity": -1,
            "n_jobs": 1,
        }
        if params:
            for k, v in params.items():
                if k != "temperature_bounds":
                    default_params[k] = v
        self.params = default_params
        self.temperature_bounds = temperature_bounds
        self.inner_val_years = inner_val_years

        self.model_: lgb.LGBMClassifier | None = None
        self.temperature_: float = 1.0

    def _fit_estimator(self, train_df: pd.DataFrame) -> lgb.LGBMClassifier:
        clf = lgb.LGBMClassifier(**self.params)
        X = train_df[self.feature_cols]
        y = train_df["won"].to_numpy(dtype=int)
        clf.fit(X, y)
        return clf

    def fit(self, train_df: pd.DataFrame) -> "LightGBMRaceModel":
        """Fit conservative LightGBM and calibrate Softmax temperature on inner OOF margins."""
        years = sorted(train_df["ceremony_year"].unique().tolist())
        min_inner_train_years = min(20, max(5, len(years) // 2))
        val_years = years[min_inner_train_years:]
        if len(val_years) > self.inner_val_years:
            val_years = val_years[-self.inner_val_years :]

        if len(val_years) >= 3:
            oof_scores_list = []
            oof_y_list = []
            oof_rids_list = []
            for vy in val_years:
                tr_sub = train_df[train_df["ceremony_year"] < vy]
                va_sub = train_df[train_df["ceremony_year"] == vy]
                est = self._fit_estimator(tr_sub)
                margins = est.predict(va_sub[self.feature_cols], raw_score=True)
                oof_scores_list.append(np.asarray(margins, dtype=float))
                oof_y_list.append(va_sub["won"].to_numpy(dtype=float))
                oof_rids_list.append(va_sub["race_id"].to_numpy())

            self.temperature_ = fit_softmax_temperature(
                np.concatenate(oof_scores_list),
                np.concatenate(oof_y_list),
                np.concatenate(oof_rids_list),
                bounds=self.temperature_bounds,
            )
        else:
            self.temperature_ = 1.0

        self.model_ = self._fit_estimator(train_df)
        return self

    def predict_raw_scores(self, df: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        margins = self.model_.predict(df[self.feature_cols], raw_score=True)
        return np.asarray(margins, dtype=float)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw_scores(df)
        return race_softmax(raw, df["race_id"].to_numpy(), temperature=self.temperature_)

    def get_feature_importances(self) -> pd.DataFrame:
        """Return gain-based LightGBM feature importances sorted descending."""
        if self.model_ is None:
            raise RuntimeError("Model must be fitted before inspecting importances.")
        gains = self.model_.booster_.feature_importance(importance_type="gain")
        splits = self.model_.booster_.feature_importance(importance_type="split")
        total_gain = float(np.sum(gains)) or 1.0
        df = pd.DataFrame(
            {
                "feature": self.feature_cols,
                "gain": gains,
                "gain_share_pct": 100.0 * gains / total_gain,
                "splits": splits,
            }
        )
        return df.sort_values("gain", ascending=False).reset_index(drop=True)

    def explain_nominee_drivers(
        self, df: pd.DataFrame, top_k: int = 3
    ) -> list[list[dict[str, Any]]]:
        """Compute exact TreeSHAP contributions centered within each race."""
        if self.model_ is None:
            raise RuntimeError("Model must be fitted before explaining predictions.")

        X = df[self.feature_cols]
        # pred_contrib returns shape (n_samples, n_features + 1); last col is bias term
        shap_full = np.asarray(self.model_.predict(X, pred_contrib=True), dtype=float)
        shap_vals = shap_full[:, :-1] / self.temperature_

        centered = np.zeros_like(shap_vals)
        rids = df["race_id"].to_numpy()
        unique_races, inverse = np.unique(rids, return_inverse=True)
        for r_idx in range(len(unique_races)):
            mask = inverse == r_idx
            centered[mask] = shap_vals[mask] - np.mean(shap_vals[mask], axis=0, keepdims=True)

        X_raw = X.to_numpy(dtype=float)
        explanations: list[list[dict[str, Any]]] = []
        for i in range(len(df)):
            row_c = centered[i]
            order = np.argsort(np.abs(row_c))[::-1][:top_k]
            drivers = [
                {
                    "feature": self.feature_cols[j],
                    "value": float(X_raw[i, j]),
                    "contribution": float(row_c[j]),
                }
                for j in order
            ]
            explanations.append(drivers)
        return explanations
