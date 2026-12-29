"""Model 0: Simple, parameter-free baselines.

Why build dumb baselines first?
Every ML model must prove it actually beats simple heuristics out-of-sample.
If a fancy model cannot beat "1 / N uniform" or "bet proportional to total
Golden Globe nominations", the complexity is not earning its keep.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class UniformBaseline:
    """Model 0A: Predicts equal win probability `1 / N` for every nominee in a race."""

    name = "Model 0A: Uniform (1/N)"

    def fit(self, train_df: pd.DataFrame) -> "UniformBaseline":
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        sizes = df.groupby("race_id")["row_id"].transform("count").to_numpy(dtype=float)
        return 1.0 / sizes


class NomsProportionalBaseline:
    """Model 0B: Predicts win probability strictly proportional to `film_total_gg_noms`.

    Example: In a race where films have [9, 7, 5, 4, 4, 1] nominations (sum = 30),
    the 9-nomination film gets 9/30 = 30.0% and the 1-nomination film gets 1/30 = 3.3%.
    """

    name = "Model 0B: Noms-Proportional Heuristic"

    def fit(self, train_df: pd.DataFrame) -> "NomsProportionalBaseline":
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        noms = df["film_total_gg_noms"].to_numpy(dtype=float).clip(min=1.0)
        race_sums = (
            pd.Series(noms, index=df.index)
            .groupby(df["race_id"])
            .transform("sum")
            .to_numpy(dtype=float)
        )
        return noms / race_sums
