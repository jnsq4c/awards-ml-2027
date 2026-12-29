"""Per-race Softmax normalization and out-of-fold temperature calibration.

Why per-race Softmax?
Awards races are mutually exclusive: exactly one nominee wins each category
(ignoring extremely rare historical ties). A standard binary classifier predicts
each nominee independently, so 6 nominees in one race might sum to 45% or 165%.
Applying Softmax *within each race*:

    P(i wins race r) = exp(score_i / T) / sum_{j in race r} exp(score_j / T)

guarantees every race's win probabilities sum cleanly to 100.0%, and tuning the
single scalar temperature `T` on out-of-fold validation data adjusts sharpness
(overconfidence vs. underconfidence) without overfitting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def race_softmax(
    raw_scores: np.ndarray,
    race_ids: pd.Series | np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """Convert raw nominee scores into within-race win probabilities summing to 1.0."""
    scores = np.asarray(raw_scores, dtype=float)
    rids = np.asarray(race_ids)
    if temperature <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature}")

    probs = np.zeros_like(scores, dtype=float)
    # Process each race independently with max-subtraction for numerical stability
    unique_races, inverse = np.unique(rids, return_inverse=True)
    for idx in range(len(unique_races)):
        mask = inverse == idx
        scaled = scores[mask] / temperature
        shifted = scaled - np.max(scaled)
        exps = np.exp(shifted)
        probs[mask] = exps / np.sum(exps)

    return probs


def race_cross_entropy(
    probs: np.ndarray,
    y_true: np.ndarray,
    race_ids: pd.Series | np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Compute average per-race cross-entropy (multiclass log loss).

    For a normal 1-winner race, this is simply `-log(p_winner)`.
    For rare historical ties (e.g., 2 winners), targets are normalized so each
    co-winner has weight `1 / n_winners`, keeping race weights equal.
    """
    p = np.clip(np.asarray(probs, dtype=float), eps, 1.0)
    y = np.asarray(y_true, dtype=float)
    rids = np.asarray(race_ids)

    losses = []
    unique_races, inverse = np.unique(rids, return_inverse=True)
    for idx in range(len(unique_races)):
        mask = inverse == idx
        y_race = y[mask]
        y_sum = np.sum(y_race)
        if y_sum <= 0:
            continue
        y_norm = y_race / y_sum
        losses.append(-float(np.sum(y_norm * np.log(p[mask]))))

    return float(np.mean(losses)) if losses else float("nan")


def fit_softmax_temperature(
    oof_scores: np.ndarray,
    y_true: np.ndarray,
    race_ids: pd.Series | np.ndarray,
    bounds: tuple[float, float] = (0.25, 4.0),
) -> float:
    """Find the scalar temperature `T` minimizing race cross-entropy on out-of-fold scores.

    CRITICAL ANTI-LEAKAGE NOTE:
    Always pass *out-of-fold* validation scores (never in-sample training scores),
    because in-sample scores are systematically more confident than out-of-sample scores.
    """
    def _objective(temp: float) -> float:
        probs = race_softmax(oof_scores, race_ids, temperature=temp)
        return race_cross_entropy(probs, y_true, race_ids)

    result = minimize_scalar(_objective, bounds=bounds, method="bounded")
    return float(result.x)
