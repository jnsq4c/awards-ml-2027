"""Proper scoring rules and calibration metrics for awards race prediction.

Why Brier Score and Log Loss instead of Accuracy alone?
Top-1 accuracy only checks whether your #1 pick won. It cannot distinguish a model
that gave the true winner 55% from one that gave the true winner 99%, nor does it
punish a model that gave an actual upset winner 0.1% instead of 15%.
Brier Score and Log Loss are *strictly proper scoring rules*: the only way to
minimize them in expectation is to output true, well-calibrated probabilities.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.models.calibration import race_cross_entropy


def compute_brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Nominee-level Brier score: mean((p_i - y_i)^2). Lower is better (0.0 = perfect)."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(y_true, dtype=float)
    return float(np.mean((p - y) ** 2))


def compute_race_brier_score(
    probs: np.ndarray, y_true: np.ndarray, race_ids: pd.Series | np.ndarray
) -> float:
    """Race-level multiclass Brier score: mean_races(sum_{i in race} (p_i - y_i)^2)."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(y_true, dtype=float)
    rids = np.asarray(race_ids)
    vals = []
    unique_races, inverse = np.unique(rids, return_inverse=True)
    for idx in range(len(unique_races)):
        mask = inverse == idx
        vals.append(float(np.sum((p[mask] - y[mask]) ** 2)))
    return float(np.mean(vals)) if vals else float("nan")


def compute_nominee_log_loss(
    probs: np.ndarray, y_true: np.ndarray, eps: float = 1e-12
) -> float:
    """Binary cross-entropy averaged across all nominees."""
    p = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
    y = np.asarray(y_true, dtype=float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def compute_top1_accuracy(
    probs: np.ndarray, y_true: np.ndarray, race_ids: pd.Series | np.ndarray
) -> float:
    """Tie-aware Top-1 Winner Accuracy across races.

    If `k` nominees tie for the highest predicted probability inside a race (e.g., all
    nominees in the Uniform baseline) and `m` of those tied leaders won, the race earns
    expected accuracy `m / k` instead of depending on arbitrary row ordering.
    """
    p = np.asarray(probs, dtype=float)
    y = np.asarray(y_true, dtype=float)
    rids = np.asarray(race_ids)

    hits = []
    unique_races, inverse = np.unique(rids, return_inverse=True)
    for idx in range(len(unique_races)):
        mask = inverse == idx
        p_r = p[mask]
        y_r = y[mask]
        max_p = np.max(p_r)
        leaders = np.isclose(p_r, max_p, atol=1e-12)
        n_leaders = int(np.sum(leaders))
        n_winner_leaders = float(np.sum(y_r[leaders] > 0.5))
        hits.append(min(1.0, n_winner_leaders / max(n_leaders, 1)))
    return float(np.mean(hits)) if hits else float("nan")


def compute_calibration_table(
    probs: np.ndarray,
    y_true: np.ndarray,
    bin_edges: list[float] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Bucket predicted probabilities and compare mean predicted % vs. actual win %.

    Returns:
        (rows, ece) where `rows` is a list of calibration bucket dicts and `ece` is
        Expected Calibration Error: weighted average of |pred_pct - actual_pct|.
    """
    edges = bin_edges or [0.0, 0.10, 0.20, 0.35, 0.50, 1.0001]
    p = np.asarray(probs, dtype=float)
    y = np.asarray(y_true, dtype=float)
    n_total = len(p)

    rows: list[dict[str, Any]] = []
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        hi_label = min(hi, 1.0)
        label = f"{int(round(lo * 100))}%–{int(round(hi_label * 100))}%"
        if cnt == 0:
            rows.append(
                {
                    "bucket": label,
                    "count": 0,
                    "mean_pred_pct": None,
                    "actual_win_pct": None,
                    "gap_pp": None,
                }
            )
            continue
        mean_p = float(np.mean(p[mask]))
        actual_w = float(np.mean(y[mask]))
        ece += (cnt / n_total) * abs(mean_p - actual_w)
        rows.append(
            {
                "bucket": label,
                "count": cnt,
                "mean_pred_pct": round(100.0 * mean_p, 1),
                "actual_win_pct": round(100.0 * actual_w, 1),
                "gap_pp": round(100.0 * (actual_w - mean_p), 1),
            }
        )

    return rows, float(ece)


def evaluate_predictions(
    df: pd.DataFrame, prob_col: str
) -> dict[str, Any]:
    """Compute the full evaluation suite for a prediction column on historical races."""
    probs = df[prob_col].to_numpy(dtype=float)
    y = df["won"].to_numpy(dtype=float)
    rids = df["race_id"].to_numpy()

    # Verify per-race probabilities sum cleanly to 1.0
    race_sums = df.groupby("race_id")[prob_col].sum()
    if not np.allclose(race_sums.to_numpy(), 1.0, atol=1e-6):
        bad = race_sums[~np.isclose(race_sums, 1.0, atol=1e-6)]
        raise ValueError(f"Probabilities in `{prob_col}` do not sum to 1.0 for races: {bad.to_dict()}")

    cal_rows, ece = compute_calibration_table(probs, y)
    return {
        "n_races": int(df["race_id"].nunique()),
        "n_nominees": int(len(df)),
        "brier_nominee": round(compute_brier_score(probs, y), 5),
        "brier_race": round(compute_race_brier_score(probs, y, rids), 5),
        "log_loss_race": round(race_cross_entropy(probs, y, rids), 5),
        "log_loss_nominee": round(compute_nominee_log_loss(probs, y), 5),
        "top1_accuracy": round(compute_top1_accuracy(probs, y, rids), 4),
        "ece": round(ece, 5),
        "calibration_bins": cal_rows,
    }
