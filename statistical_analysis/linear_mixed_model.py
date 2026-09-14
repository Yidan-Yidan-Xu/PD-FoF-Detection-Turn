# -*- coding: utf-8 -*-
"""
Linear mixed models for session-level feature-vs-FoF association (current-only window).

Adapted from PD_emotional_distress_detection ``FA_linear_mixed_model.py``.

Session-level LMM (default):
    fof_score ~ z(session {mean|median} feature) + (1 | participant)

Turn-level models are kept behind ``RUN_TURN_LEVEL`` (off by default). Remaining NaNs
are true missing and are dropped pairwise per feature (no imputation).
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.tools.sm_exceptions import ConvergenceWarning

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.feature_fill import (  # noqa: E402
    load_current_only_turn_features_for_stats,
    numeric_feature_columns,
)

STATS_OUT_DIR = PROJECT_ROOT / "outputs" / "statistical_analysis"
OUTPUT_DIR = STATS_OUT_DIR / "lmm_results"

_AGG_PATH = Path(__file__).with_name("aggregate_turn_features_session_mean.py")
_AGG_SPEC = importlib.util.spec_from_file_location(
    "aggregate_turn_features_session_mean", _AGG_PATH
)
_agg = importlib.util.module_from_spec(_AGG_SPEC)
assert _AGG_SPEC.loader is not None
_AGG_SPEC.loader.exec_module(_agg)

# ==== Output toggles ====
RUN_TURN_LEVEL = False
# Which turn-level random-effect structures to run (edit this list):
# - "participant_plus_session": (1|participant) + participant_session VC
# - "participant_only": (1|participant)
# - "session_only": (1|participant_session)
RUN_TURN_MODELS = [
    "participant_only",
    "session_only",
]

RUN_SESSION_MEAN_LEVEL = True
RUN_SESSION_MEDIAN_LEVEL = True
MAKE_FOREST_PLOTS = True

EXCLUDE_COLS_TURN = ["participant", "session", "fof_score", "fof_group", "turn_id"]


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _zscore(x: pd.Series) -> pd.Series:
    mu = np.nanmean(x)
    sd = np.nanstd(x, ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.nan, index=x.index)
    return (x - mu) / sd


def _select_feature_cols(df: pd.DataFrame, exclude_cols: list[str]) -> list[str]:
    num_cols = [c for c in df.columns if _is_numeric(df[c])]
    return [c for c in num_cols if c not in set(exclude_cols)]


def _load_session_mean_median_table() -> tuple[pd.DataFrame, list[str]]:
    """Load the session mean/median table, or build it from current_only turns."""
    if _agg.OUT_MEAN_MEDIAN_CSV.is_file():
        session_df = pd.read_csv(_agg.OUT_MEAN_MEDIAN_CSV)
        feature_cols = _agg._feature_cols_from_mean_median_columns(session_df.columns)
        if not feature_cols:
            raise SystemExit(f"No feature columns found in {_agg.OUT_MEAN_MEDIAN_CSV}")
        print(f"[INFO] Loaded session mean/median table: {_agg.OUT_MEAN_MEDIAN_CSV}")
        return session_df, feature_cols

    in_csv, turn_df = load_current_only_turn_features_for_stats()
    print(f"[INFO] Session table missing; building from {in_csv}")
    required = {"participant", "session", "fof_score"}
    missing = required - set(turn_df.columns)
    if missing:
        raise SystemExit(f"current_only CSV missing columns: {missing}")
    feature_cols = numeric_feature_columns(turn_df)
    if not feature_cols:
        raise SystemExit("No numeric feature columns found to aggregate.")
    session_df = _agg._build_session_mean_median_table(
        turn_df, ["participant", "session"], feature_cols
    )
    return session_df, feature_cols


def _session_stat_view(
    session_df: pd.DataFrame,
    feature_cols: list[str],
    stat: str,
) -> pd.DataFrame:
    """Rename ``{feat}_{stat}`` columns back to base feature names for LMM."""
    meta = [
        c
        for c in ["participant", "session", "fof_score", "fof_group", "n_turns"]
        if c in session_df.columns
    ]
    stat_cols = [f"{feat}_{stat}" for feat in feature_cols]
    missing = [c for c in stat_cols if c not in session_df.columns]
    if missing:
        raise SystemExit(
            f"Session table missing {stat} columns (e.g. {missing[:3]}). "
            "Re-run statistical_analysis/aggregate_turn_features_session_mean.py"
        )
    view = session_df[meta + stat_cols].copy()
    return view.rename(columns={f"{feat}_{stat}": feat for feat in feature_cols})


def _fit_mixedlm_turn_with_session_vc(df: pd.DataFrame, feat: str) -> dict:
    """
    Turn-level model:
        fof_score ~ z(feature)
        random intercept for participant +
        variance component for participant_session.
    """
    cols = ["fof_score", "participant", "session", feat]
    sub = df[cols].copy()
    sub = sub.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["fof_score", feat, "participant", "session"]
    )

    if sub[feat].nunique(dropna=True) < 3:
        return {"feature": feat, "note": "skip: <3 unique values"}

    sub["_z"] = _zscore(sub[feat])
    sub = sub.dropna(subset=["_z", "fof_score"])
    if len(sub) < 10:
        return {"feature": feat, "note": "skip: <10 rows after cleaning"}

    sub["participant"] = sub["participant"].astype(str)
    sub["session"] = sub["session"].astype(str)
    sub["participant_session"] = (
        sub["participant"].astype(str) + "_S" + sub["session"].astype(str)
    )
    if sub["participant_session"].nunique() < 3:
        return {"feature": feat, "note": "skip: <3 participant_session groups"}

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        try:
            md = smf.mixedlm(
                "fof_score ~ _z",
                sub,
                groups=sub["participant"],
                re_formula="~1",
                vc_formula={"participant_session": "0 + C(participant_session)"},
            )
            try:
                res = md.fit(method="lbfgs", reml=True, maxiter=300)
            except Exception:
                res = md.fit(method="powell", reml=True, maxiter=300)
        except Exception as e:
            return {"feature": feat, "note": f"fit_error: {type(e).__name__}: {e}"}

    if "_z" not in res.params.index:
        return {"feature": feat, "note": "param_missing"}

    beta = res.params["_z"]
    se = res.bse["_z"]
    zval = beta / se if np.isfinite(se) and se != 0 else np.nan
    pval = 2 * stats.norm.sf(abs(zval)) if np.isfinite(zval) else np.nan
    try:
        ci_low, ci_high = res.conf_int().loc["_z"].tolist()
    except Exception:
        ci_low = ci_high = np.nan

    return {
        "feature": feat,
        "level": "turn",
        "random_structure": "participant_intercept + participant_session_vc",
        "n_obs": int(len(sub)),
        "n_participants": int(sub["participant"].nunique()),
        "n_participant_session": int(sub["participant_session"].nunique()),
        "beta_per_SD": float(beta),
        "se": float(se),
        "z": float(zval) if np.isfinite(zval) else np.nan,
        "pvalue": float(pval) if np.isfinite(pval) else np.nan,
        "ci_low": float(ci_low) if np.isfinite(ci_low) else np.nan,
        "ci_high": float(ci_high) if np.isfinite(ci_high) else np.nan,
        "converged": bool(getattr(res, "converged", False)),
        "method": getattr(res, "method", "unknown"),
        "note": "",
    }


def _fit_mixedlm_turn_participant_only(df: pd.DataFrame, feat: str) -> dict:
    """
    Turn-level model:
        fof_score ~ z(feature)
        random intercept for participant only.
    """
    cols = ["fof_score", "participant", feat]
    sub = df[cols].copy()
    sub = sub.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["fof_score", feat, "participant"]
    )

    if sub[feat].nunique(dropna=True) < 3:
        return {"feature": feat, "note": "skip: <3 unique values"}

    sub["_z"] = _zscore(sub[feat])
    sub = sub.dropna(subset=["_z", "fof_score"])
    if len(sub) < 10:
        return {"feature": feat, "note": "skip: <10 rows after cleaning"}

    sub["participant"] = sub["participant"].astype(str)
    if sub["participant"].nunique() < 3:
        return {"feature": feat, "note": "skip: <3 participant groups"}

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        try:
            md = smf.mixedlm(
                "fof_score ~ _z",
                sub,
                groups=sub["participant"],
                re_formula="~1",
            )
            try:
                res = md.fit(method="lbfgs", reml=True, maxiter=300)
            except Exception:
                res = md.fit(method="powell", reml=True, maxiter=300)
        except Exception as e:
            return {"feature": feat, "note": f"fit_error: {type(e).__name__}: {e}"}

    if "_z" not in res.params.index:
        return {"feature": feat, "note": "param_missing"}

    beta = res.params["_z"]
    se = res.bse["_z"]
    zval = beta / se if np.isfinite(se) and se != 0 else np.nan
    pval = 2 * stats.norm.sf(abs(zval)) if np.isfinite(zval) else np.nan
    try:
        ci_low, ci_high = res.conf_int().loc["_z"].tolist()
    except Exception:
        ci_low = ci_high = np.nan

    return {
        "feature": feat,
        "level": "turn",
        "random_structure": "participant_intercept_only",
        "n_obs": int(len(sub)),
        "n_participants": int(sub["participant"].nunique()),
        "n_participant_session": np.nan,
        "beta_per_SD": float(beta),
        "se": float(se),
        "z": float(zval) if np.isfinite(zval) else np.nan,
        "pvalue": float(pval) if np.isfinite(pval) else np.nan,
        "ci_low": float(ci_low) if np.isfinite(ci_low) else np.nan,
        "ci_high": float(ci_high) if np.isfinite(ci_high) else np.nan,
        "converged": bool(getattr(res, "converged", False)),
        "method": getattr(res, "method", "unknown"),
        "note": "",
    }


def _fit_mixedlm_turn_session_only(df: pd.DataFrame, feat: str) -> dict:
    """
    Turn-level model:
        fof_score ~ z(feature)
        random intercept for participant_session only.
    """
    cols = ["fof_score", "participant", "session", feat]
    sub = df[cols].copy()
    sub = sub.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["fof_score", feat, "participant", "session"]
    )

    if sub[feat].nunique(dropna=True) < 3:
        return {"feature": feat, "note": "skip: <3 unique values"}

    sub["_z"] = _zscore(sub[feat])
    sub = sub.dropna(subset=["_z", "fof_score"])
    if len(sub) < 10:
        return {"feature": feat, "note": "skip: <10 rows after cleaning"}

    sub["participant"] = sub["participant"].astype(str)
    sub["session"] = sub["session"].astype(str)
    sub["participant_session"] = (
        sub["participant"].astype(str) + "_S" + sub["session"].astype(str)
    )
    if sub["participant_session"].nunique() < 3:
        return {"feature": feat, "note": "skip: <3 participant_session groups"}

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        try:
            md = smf.mixedlm(
                "fof_score ~ _z",
                sub,
                groups=sub["participant_session"],
                re_formula="~1",
            )
            try:
                res = md.fit(method="lbfgs", reml=True, maxiter=300)
            except Exception:
                res = md.fit(method="powell", reml=True, maxiter=300)
        except Exception as e:
            return {"feature": feat, "note": f"fit_error: {type(e).__name__}: {e}"}

    if "_z" not in res.params.index:
        return {"feature": feat, "note": "param_missing"}

    beta = res.params["_z"]
    se = res.bse["_z"]
    zval = beta / se if np.isfinite(se) and se != 0 else np.nan
    pval = 2 * stats.norm.sf(abs(zval)) if np.isfinite(zval) else np.nan
    try:
        ci_low, ci_high = res.conf_int().loc["_z"].tolist()
    except Exception:
        ci_low = ci_high = np.nan

    return {
        "feature": feat,
        "level": "turn",
        "random_structure": "participant_session_intercept_only",
        "n_obs": int(len(sub)),
        "n_participants": int(sub["participant"].nunique()),
        "n_participant_session": int(sub["participant_session"].nunique()),
        "beta_per_SD": float(beta),
        "se": float(se),
        "z": float(zval) if np.isfinite(zval) else np.nan,
        "pvalue": float(pval) if np.isfinite(pval) else np.nan,
        "ci_low": float(ci_low) if np.isfinite(ci_low) else np.nan,
        "ci_high": float(ci_high) if np.isfinite(ci_high) else np.nan,
        "converged": bool(getattr(res, "converged", False)),
        "method": getattr(res, "method", "unknown"),
        "note": "",
    }


def _fit_mixedlm_session_participant_only(
    df: pd.DataFrame, feat: str, *, level: str
) -> dict:
    """
    Session-level model:
        fof_score ~ z(feature)
        random intercept for participant only.
    """
    cols = ["fof_score", "participant", feat]
    sub = df[cols].copy()
    sub = sub.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["fof_score", feat, "participant"]
    )

    if sub[feat].nunique(dropna=True) < 3:
        return {"feature": feat, "note": "skip: <3 unique values"}

    sub["_z"] = _zscore(sub[feat])
    sub = sub.dropna(subset=["_z", "fof_score"])
    if len(sub) < 10:
        return {"feature": feat, "note": "skip: <10 rows after cleaning"}

    sub["participant"] = sub["participant"].astype(str)
    if sub["participant"].nunique() < 3:
        return {"feature": feat, "note": "skip: <3 participant groups"}

    n_participant_session = np.nan
    if "session" in df.columns:
        sess = df.loc[sub.index, "session"].astype(str)
        n_participant_session = int((sub["participant"] + "_S" + sess).nunique())

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        try:
            md = smf.mixedlm(
                "fof_score ~ _z",
                sub,
                groups=sub["participant"],
                re_formula="~1",
            )
            try:
                res = md.fit(method="lbfgs", reml=True, maxiter=300)
            except Exception:
                res = md.fit(method="powell", reml=True, maxiter=300)
        except Exception as e:
            return {"feature": feat, "note": f"fit_error: {type(e).__name__}: {e}"}

    if "_z" not in res.params.index:
        return {"feature": feat, "note": "param_missing"}

    beta = res.params["_z"]
    se = res.bse["_z"]
    zval = beta / se if np.isfinite(se) and se != 0 else np.nan
    pval = 2 * stats.norm.sf(abs(zval)) if np.isfinite(zval) else np.nan
    try:
        ci_low, ci_high = res.conf_int().loc["_z"].tolist()
    except Exception:
        ci_low = ci_high = np.nan

    return {
        "feature": feat,
        "level": level,
        "random_structure": "participant_intercept_only",
        "n_obs": int(len(sub)),
        "n_participants": int(sub["participant"].nunique()),
        "n_participant_session": n_participant_session,
        "beta_per_SD": float(beta),
        "se": float(se),
        "z": float(zval) if np.isfinite(zval) else np.nan,
        "pvalue": float(pval) if np.isfinite(pval) else np.nan,
        "ci_low": float(ci_low) if np.isfinite(ci_low) else np.nan,
        "ci_high": float(ci_high) if np.isfinite(ci_high) else np.nan,
        "converged": bool(getattr(res, "converged", False)),
        "method": getattr(res, "method", "unknown"),
        "note": "",
    }


def _add_bonferroni_significance(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "pvalue" not in df.columns:
        return df
    p = pd.to_numeric(df["pvalue"], errors="coerce").to_numpy()
    mask = np.isfinite(p)
    if int(mask.sum()) == 0:
        df["Is_significant_nan"] = False
        return df
    m = int(mask.sum())
    bonf_thr = 0.05 / m
    thr_txt = f"{bonf_thr:.3g}"
    sig_col = f"Is_significant_{thr_txt}"
    df[sig_col] = False
    df.loc[mask, sig_col] = p[mask] < bonf_thr
    return df


def _save_results(df: pd.DataFrame, out_path: Path) -> None:
    df.to_csv(out_path, index=False)
    print(f"[SAVED] {out_path}")


def _any_significant(df: pd.DataFrame) -> bool:
    if df.empty:
        return False
    sig_cols = [c for c in df.columns if c.startswith("Is_significant_")]
    if sig_cols:
        for c in sig_cols:
            if df[c].fillna(False).astype(bool).any():
                return True
    if "pvalue" in df.columns and np.any(np.isfinite(df["pvalue"])):
        if (df["pvalue"] < 0.05).any():
            return True
    return False


def _pick_rows_for_forest(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    dfc = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["beta_per_SD", "ci_low", "ci_high", "pvalue"]
    )
    if dfc.empty:
        return dfc, "no valid rows"
    sig_cols = [c for c in dfc.columns if c.startswith("Is_significant_")]
    if sig_cols:
        sig_bonf = dfc[dfc[sig_cols].any(axis=1)]
        if len(sig_bonf) > 0:
            thr = sig_cols[0].replace("Is_significant_", "")
            return (
                sig_bonf.sort_values(["pvalue", "beta_per_SD"], ascending=[True, False]),
                f"Bonferroni p<{thr}",
            )
    sig_raw = dfc[dfc["pvalue"] < 0.05]
    if len(sig_raw) > 0:
        return (
            sig_raw.sort_values(["pvalue", "beta_per_SD"], ascending=[True, False]),
            "raw p<0.05",
        )
    return dfc.iloc[0:0], "no significant rows"


def _forest_plot(df: pd.DataFrame, title: str, outfile_prefix: Path) -> None:
    sel = df.sort_values(["pvalue", "beta_per_SD"], ascending=[True, False]).reset_index(
        drop=True
    )
    features = sel["feature"].astype(str).tolist()
    betas = sel["beta_per_SD"].values
    ci_l = sel["ci_low"].values
    ci_u = sel["ci_high"].values

    y = np.arange(len(features))[::-1]
    h_per_row, min_h, max_h, fig_w = 0.7, 4.0, 25.0, 8.0
    fig_h = max(min_h, min(max_h, len(features) * h_per_row + 1.5))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    for yi, lo, hi in zip(y, ci_l, ci_u):
        ax.plot([lo, hi], [yi, yi], linewidth=1.5, color="black")

    ax.scatter(betas[y[::-1]], y[::-1], color="blue", zorder=3)
    ax.axvline(0.0, linestyle="--", linewidth=1, color="gray")
    ax.set_yticks(y)
    ax.set_yticklabels(features[::-1], fontsize=10)
    ax.set_xlabel(r"Effect size ($\beta$ per 1 SD)", fontsize=11)
    ax.set_title(title, fontsize=13, pad=10)
    ax.grid(axis="x", linewidth=0.4, linestyle="--", color="lightgray")
    fig.tight_layout()

    png_path = outfile_prefix.with_suffix(".png")
    svg_path = outfile_prefix.with_suffix(".svg")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {png_path}")
    print(f"[SAVED] {svg_path}")


def _run_level(
    df: pd.DataFrame,
    features: list[str],
    fit_func,
    out_csv: Path,
) -> pd.DataFrame:
    rows = []
    for feat in features:
        res = fit_func(df, feat)
        if "note" not in res:
            res["note"] = ""
        rows.append(res)
    out = pd.DataFrame(rows)
    out = _add_bonferroni_significance(out)
    if "pvalue" in out.columns:
        out = out.sort_values(["pvalue"], na_position="last").reset_index(drop=True)
    _save_results(out, out_csv)
    return out


def _maybe_forest(
    results: pd.DataFrame,
    title: str,
    prefix: Path,
    empty_msg: str,
) -> None:
    if _any_significant(results):
        sig, thr_note = _pick_rows_for_forest(results)
        if len(sig) > 0:
            _forest_plot(
                sig,
                title=f"{title}\nSelection: {thr_note}",
                outfile_prefix=prefix,
            )
            return
    print(empty_msg)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model_specs = {
        "participant_plus_session": {
            "fit_func": _fit_mixedlm_turn_with_session_vc,
            "csv_name": "lmm_turn_results_participant_plus_sessionRE.csv",
            "forest_prefix": "forest_turn_lmm_participant_plus_sessionRE",
            "forest_title": (
                "Turn-level LMM: FoF vs Features "
                "(participant RE + participant_session VC, beta +/- 95% CI)"
            ),
        },
        "participant_only": {
            "fit_func": _fit_mixedlm_turn_participant_only,
            "csv_name": "lmm_turn_results_participant_onlyRE.csv",
            "forest_prefix": "forest_turn_lmm_participant_onlyRE",
            "forest_title": (
                "Turn-level LMM: FoF vs Features "
                "(participant RE only, beta +/- 95% CI)"
            ),
        },
        "session_only": {
            "fit_func": _fit_mixedlm_turn_session_only,
            "csv_name": "lmm_turn_results_session_onlyRE.csv",
            "forest_prefix": "forest_turn_lmm_session_onlyRE",
            "forest_title": (
                "Turn-level LMM: FoF vs Features "
                "(participant_session RE only, beta +/- 95% CI)"
            ),
        },
    }
    bad_modes = [m for m in RUN_TURN_MODELS if m not in model_specs]
    if bad_modes:
        raise ValueError(f"Unknown RUN_TURN_MODELS entries: {bad_modes}")

    turn_results_by_mode: dict[str, pd.DataFrame] = {}
    session_mean_results = pd.DataFrame()
    session_median_results = pd.DataFrame()

    if RUN_TURN_LEVEL:
        turn_csv_path, turn_df = load_current_only_turn_features_for_stats()
        missing_turn = {"participant", "session", "fof_score"} - set(turn_df.columns)
        if missing_turn:
            raise ValueError(f"turn CSV missing columns: {missing_turn}")
        turn_features = _select_feature_cols(turn_df, EXCLUDE_COLS_TURN)
        print(f"[INFO] Turn table: {turn_csv_path}")
        print(f"[INFO] #turn features: {len(turn_features)}")
        for mode in RUN_TURN_MODELS:
            spec = model_specs[mode]
            turn_out_path = OUTPUT_DIR / spec["csv_name"]
            print(f"[INFO] Running turn-level LMM mode: {mode}")
            turn_results_by_mode[mode] = _run_level(
                turn_df,
                turn_features,
                spec["fit_func"],
                turn_out_path,
            )

    if RUN_SESSION_MEAN_LEVEL or RUN_SESSION_MEDIAN_LEVEL:
        session_df, feature_cols = _load_session_mean_median_table()
        missing_session = {"participant", "session", "fof_score"} - set(session_df.columns)
        if missing_session:
            raise ValueError(f"session table missing columns: {missing_session}")
        print(f"[INFO] #session features: {len(feature_cols)}")

        if RUN_SESSION_MEAN_LEVEL:
            mean_df = _session_stat_view(session_df, feature_cols, "mean")
            session_out_path = OUTPUT_DIR / "lmm_session_mean_results_participantRE.csv"
            print("[INFO] Running session-mean LMM mode: participant_only")
            session_mean_results = _run_level(
                mean_df,
                feature_cols,
                lambda d, f: _fit_mixedlm_session_participant_only(
                    d, f, level="session_mean"
                ),
                session_out_path,
            )

        if RUN_SESSION_MEDIAN_LEVEL:
            median_df = _session_stat_view(session_df, feature_cols, "median")
            session_out_path = OUTPUT_DIR / "lmm_session_median_results_participantRE.csv"
            print("[INFO] Running session-median LMM mode: participant_only")
            session_median_results = _run_level(
                median_df,
                feature_cols,
                lambda d, f: _fit_mixedlm_session_participant_only(
                    d, f, level="session_median"
                ),
                session_out_path,
            )

    if not MAKE_FOREST_PLOTS:
        return

    if RUN_TURN_LEVEL:
        for mode in RUN_TURN_MODELS:
            spec = model_specs[mode]
            turn_results = turn_results_by_mode.get(mode, pd.DataFrame())
            _maybe_forest(
                turn_results,
                spec["forest_title"],
                OUTPUT_DIR / spec["forest_prefix"],
                (
                    f"[INFO] No significant turn-level effects for mode={mode} "
                    "(Bonferroni<.05 or p<.05). No forest plot generated."
                ),
            )

    if RUN_SESSION_MEAN_LEVEL:
        _maybe_forest(
            session_mean_results,
            "Session-mean LMM: FoF vs Features (participant RE only, beta +/- 95% CI)",
            OUTPUT_DIR / "forest_session_mean_lmm_participant_onlyRE",
            (
                "[INFO] No significant session-mean effects (Bonferroni<.05 or p<.05). "
                "No forest plot generated."
            ),
        )

    if RUN_SESSION_MEDIAN_LEVEL:
        _maybe_forest(
            session_median_results,
            "Session-median LMM: FoF vs Features (participant RE only, beta +/- 95% CI)",
            OUTPUT_DIR / "forest_session_median_lmm_participant_onlyRE",
            (
                "[INFO] No significant session-median effects (Bonferroni<.05 or p<.05). "
                "No forest plot generated."
            ),
        )


if __name__ == "__main__":
    main()
