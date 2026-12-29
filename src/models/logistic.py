"""Model 1: Regularized Conditional Logit (Per-Race Softmax Logistic Regression).

How it works in plain English:
Each nominee `i` in race `r` gets a linear utility score:
    score_i = w_1 * x_{i,1} + w_2 * x_{i,2} + ... + w_p * x_{i,p}
Inside each race `r`, we apply Softmax to convert scores into probabilities summing to 1:
    P(i wins race r) = exp(score_i / T) / sum_{j in race r} exp(score_j / T)

Why Gelman Scaling instead of naive StandardScaler?
If you divide a rare binary 0/1 flag (e.g., `fest_director_prize_won`, occurring in ~1%
of rows so `std ≈ 0.10`) by its standard deviation, flipping 0 -> 1 becomes a +10 sigma
jump. Under L2 regularization (which penalizes `||w||^2`), that makes the penalty 100x
weaker on rare binary flags than on common features—causing tiny 3-example historical
events to swing predictions wildly!
Following Andrew Gelman (2008), `GelmanScaler` scales continuous features by `2 * std`
(so a 1-unit change equals a 2-SD swing) and keeps binary 0/1 flags at scale `1.0`
(mean-centered only). That puts binary and continuous predictors on the same footing
under L2 regularization AND makes every weight `w_j` directly readable as a log-odds shift!

Why Conditional Logit instead of ordinary binary Logistic Regression?
Ordinary logistic regression treats every nominee as an independent coin flip.
Conditional Logit directly optimizes the exact per-race softmax probability of who
beats whom inside the same category, handling 5-nominee vs 6-nominee races natively.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.features.build_features import FEATURE_COLUMNS
from src.models.calibration import fit_softmax_temperature, race_cross_entropy, race_softmax


class GelmanScaler:
    """Scale continuous features by 2*std and keep binary 0/1 flags at unit scale (1.0)."""

    def __init__(self) -> None:
        self.means_: np.ndarray | None = None
        self.scales_: np.ndarray | None = None
        self.is_binary_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "GelmanScaler":
        arr = np.asarray(X, dtype=float)
        n_features = arr.shape[1]
        means = np.mean(arr, axis=0)
        scales = np.ones(n_features, dtype=float)
        is_binary = np.zeros(n_features, dtype=bool)

        for j in range(n_features):
            col_vals = arr[:, j]
            uniq = np.unique(col_vals)
            if len(uniq) <= 2 and set(uniq.tolist()).issubset({0.0, 1.0}):
                is_binary[j] = True
                scales[j] = 1.0
            else:
                sd = float(np.std(col_vals))
                scales[j] = 2.0 * sd if sd > 1e-9 else 1.0

        self.means_ = means
        self.scales_ = scales
        self.is_binary_ = is_binary
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.means_ is None or self.scales_ is None:
            raise RuntimeError("GelmanScaler must be fitted before calling transform.")
        arr = np.asarray(X, dtype=float)
        return (arr - self.means_) / self.scales_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def _fit_conditional_logit_weights(
    X_scaled: np.ndarray,
    y: np.ndarray,
    race_ids: np.ndarray,
    c_reg: float,
) -> np.ndarray:
    """Solve L2-regularized Conditional Logit via L-BFGS-B with vectorized exact gradient."""
    # Sort rows by race_id once so each race is a contiguous slice for np.add.reduceat
    order = np.argsort(race_ids, kind="mergesort")
    X_s = np.ascontiguousarray(X_scaled[order], dtype=float)
    y_s = np.asarray(y[order], dtype=float)
    r_s = race_ids[order]

    # Contiguous race boundaries
    change = np.empty(len(r_s), dtype=bool)
    change[0] = True
    change[1:] = r_s[1:] != r_s[:-1]
    starts = np.flatnonzero(change)
    counts = np.diff(np.append(starts, len(r_s)))

    # Normalize race targets (handles rare multi-winner ties cleanly)
    y_race_sums = np.add.reduceat(y_s, starts)
    valid_mask = y_race_sums > 0
    if not np.all(valid_mask):
        row_valid = np.repeat(valid_mask, counts)
        return _fit_conditional_logit_weights(X_s[row_valid], y_s[row_valid], r_s[row_valid], c_reg)

    y_norm = y_s / np.repeat(y_race_sums, counts)
    n_races = float(len(starts))
    n_features = X_s.shape[1]
    l2_strength = 1.0 / (c_reg * n_races)

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        scores = X_s @ w
        # Per-race max subtraction for numerical stability
        race_max = np.maximum.reduceat(scores, starts)
        exps = np.exp(scores - np.repeat(race_max, counts))
        race_denom = np.add.reduceat(exps, starts)
        probs = exps / np.repeat(race_denom, counts)

        total_loss = -float(np.dot(y_norm, np.log(np.clip(probs, 1e-12, 1.0))))
        grad = X_s.T @ (probs - y_norm)

        mean_loss = total_loss / n_races + 0.5 * l2_strength * float(np.dot(w, w))
        mean_grad = grad / n_races + l2_strength * w
        return mean_loss, mean_grad

    res = minimize(
        _loss_and_grad,
        x0=np.zeros(n_features, dtype=float),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 200, "ftol": 1e-7, "gtol": 1e-5},
    )
    return res.x


class ConditionalLogitModel:
    """Model 1: L2-Regularized Conditional Logit with inner-CV `C` & temperature calibration."""

    name = "Model 1: Regularized Logistic Regression (Conditional Logit)"

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        c_grid: list[float] | None = None,
        temperature_bounds: tuple[float, float] = (0.25, 4.0),
        inner_val_years: int = 12,
    ) -> None:
        self.feature_cols = feature_cols or list(FEATURE_COLUMNS)
        self.c_grid = c_grid or [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
        self.temperature_bounds = temperature_bounds
        self.inner_val_years = inner_val_years

        self.scaler_: GelmanScaler | None = None
        self.weights_: np.ndarray | None = None
        self.best_c_: float = 0.5
        self.temperature_: float = 1.0

    def _fit_fixed_c(
        self, train_df: pd.DataFrame, c_reg: float
    ) -> tuple[GelmanScaler, np.ndarray]:
        scaler = GelmanScaler()
        X_scaled = scaler.fit_transform(train_df[self.feature_cols].to_numpy(dtype=float))
        y = train_df["won"].to_numpy(dtype=float)
        rids = train_df["race_id"].to_numpy()
        weights = _fit_conditional_logit_weights(X_scaled, y, rids, c_reg=c_reg)
        return scaler, weights

    def fit(self, train_df: pd.DataFrame) -> "ConditionalLogitModel":
        """Tune `C` and Softmax temperature strictly via inner expanding-window CV on `train_df`."""
        years = sorted(train_df["ceremony_year"].unique().tolist())
        min_inner_train_years = min(20, max(5, len(years) // 2))
        val_years = years[min_inner_train_years:]
        if len(val_years) > self.inner_val_years:
            val_years = val_years[-self.inner_val_years :]

        best_c = self.c_grid[0]
        best_loss = float("inf")
        best_oof_scores: np.ndarray | None = None
        best_oof_y: np.ndarray | None = None
        best_oof_rids: np.ndarray | None = None

        if len(val_years) >= 3:
            for c_val in self.c_grid:
                oof_scores_list = []
                oof_y_list = []
                oof_rids_list = []

                for vy in val_years:
                    tr_sub = train_df[train_df["ceremony_year"] < vy]
                    va_sub = train_df[train_df["ceremony_year"] == vy]
                    sc, w = self._fit_fixed_c(tr_sub, c_reg=c_val)
                    X_va = sc.transform(va_sub[self.feature_cols].to_numpy(dtype=float))
                    oof_scores_list.append(X_va @ w)
                    oof_y_list.append(va_sub["won"].to_numpy(dtype=float))
                    oof_rids_list.append(va_sub["race_id"].to_numpy())

                oof_scores = np.concatenate(oof_scores_list)
                oof_y = np.concatenate(oof_y_list)
                oof_rids = np.concatenate(oof_rids_list)

                probs = race_softmax(oof_scores, oof_rids, temperature=1.0)
                loss = race_cross_entropy(probs, oof_y, oof_rids)
                if loss < best_loss:
                    best_loss = loss
                    best_c = c_val
                    best_oof_scores = oof_scores
                    best_oof_y = oof_y
                    best_oof_rids = oof_rids

            self.best_c_ = float(best_c)
            if best_oof_scores is not None and best_oof_y is not None and best_oof_rids is not None:
                self.temperature_ = fit_softmax_temperature(
                    best_oof_scores,
                    best_oof_y,
                    best_oof_rids,
                    bounds=self.temperature_bounds,
                )
        else:
            self.best_c_ = 0.5
            self.temperature_ = 1.0

        # Refit on 100% of `train_df` using the chosen `C`
        self.scaler_, self.weights_ = self._fit_fixed_c(train_df, c_reg=self.best_c_)
        return self

    def predict_raw_scores(self, df: pd.DataFrame) -> np.ndarray:
        if self.scaler_ is None or self.weights_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        X_scaled = self.scaler_.transform(df[self.feature_cols].to_numpy(dtype=float))
        return X_scaled @ self.weights_

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw_scores(df)
        return race_softmax(raw, df["race_id"].to_numpy(), temperature=self.temperature_)

    def get_feature_weights(self) -> pd.DataFrame:
        """Return Gelman-scaled weights sorted by absolute magnitude for human inspection."""
        if self.weights_ is None or self.scaler_ is None or self.scaler_.is_binary_ is None:
            raise RuntimeError("Model must be fitted before inspecting feature weights.")
        df = pd.DataFrame(
            {
                "feature": self.feature_cols,
                "scale_type": [
                    "binary (0->1)" if b else "continuous (2 SD)"
                    for b in self.scaler_.is_binary_
                ],
                "weight": self.weights_,
                "effective_weight": self.weights_ / self.temperature_,
                "abs_effective_weight": np.abs(self.weights_ / self.temperature_),
            }
        )
        return df.sort_values("abs_effective_weight", ascending=False).reset_index(drop=True)

    def explain_nominee_drivers(
        self, df: pd.DataFrame, top_k: int = 3
    ) -> list[list[dict[str, Any]]]:
        """Compute exact per-nominee linear log-odds drivers relative to their race average.

        Inside a race softmax, shifting all nominees by a constant does nothing.
        The exact reason Nominee A beats or trails rivals in Race R is:
            driver_{i,j} = (w_j / T) * (x_scaled_{i,j} - mean_{k in race R}(x_scaled_{k,j}))
        Summing `driver_{i,j}` over all features `j` equals Nominee A's exact
        temperature-scaled log-odds advantage over the average competitor in that race.
        """
        if self.scaler_ is None or self.weights_ is None:
            raise RuntimeError("Model must be fitted before explaining predictions.")

        X_raw = df[self.feature_cols].to_numpy(dtype=float)
        X_scaled = self.scaler_.transform(X_raw)
        eff_w = self.weights_ / self.temperature_

        contrib = X_scaled * eff_w[None, :]

        centered = np.zeros_like(contrib)
        rids = df["race_id"].to_numpy()
        unique_races, inverse = np.unique(rids, return_inverse=True)
        for r_idx in range(len(unique_races)):
            mask = inverse == r_idx
            centered[mask] = contrib[mask] - np.mean(contrib[mask], axis=0, keepdims=True)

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
