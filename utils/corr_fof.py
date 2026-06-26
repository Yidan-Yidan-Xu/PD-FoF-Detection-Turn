"""Shared Spearman correlation vs FoF score utilities."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compute_turn_correlations_core(
    df_turn: pd.DataFrame,
    exclude_cols: Sequence[str],
    alpha: float = 0.05,
    feature_cols: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, float, List[str]]:
    """
    Spearman correlation and p-value for each feature vs FoF score.
    Returns (corr_df, alpha_corr, feature_cols).
    """
    exclude_set = set(exclude_cols)
    if feature_cols is None:
        feature_cols = [c for c in df_turn.columns if c not in exclude_set]
    else:
        feature_cols = list(feature_cols)

    m = len(feature_cols)
    alpha_corr = alpha / m if m > 0 else alpha

    rows = []
    y = pd.to_numeric(df_turn["fof_score"], errors="coerce").values
    for feature in feature_cols:
        x = pd.to_numeric(df_turn[feature], errors="coerce").values
        mask = ~np.isnan(x) & ~np.isnan(y)
        if mask.sum() > 1:
            rho, pval = spearmanr(x[mask], y[mask])
        else:
            rho, pval = np.nan, np.nan
        rows.append((feature, rho, pval))

    corr_df = pd.DataFrame(rows, columns=["Feature", "Spearman_coeff", "p_value"])
    corr_df["Is_significant_0.05"] = corr_df["p_value"] < alpha
    corr_df[f"Is_significant_{alpha_corr:.3g}"] = corr_df["p_value"] < alpha_corr
    corr_df.sort_values(
        by="Spearman_coeff",
        key=lambda s: np.abs(s),
        ascending=False,
        inplace=True,
    )
    return corr_df, alpha_corr, feature_cols
