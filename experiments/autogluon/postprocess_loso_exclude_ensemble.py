"""
Post-process existing LOSO CSV outputs: optionally drop WeightedEnsemble rows, rebuild per-fold
``best model`` from argmax robust macro-F1 on the (filtered) leaderboard, save tables + two figures
under ``<setup_dir>/<out_subdir>/``.

Requires the same CSV layout as ``training_LOSO_autogluon.py``:
  - ``loso_fold_leaderboard_test.csv`` (``model``, ``model_type``, ``fold_idx``; robust macro-F1
    from ``test_f1_macro_robust`` if present, else reconstructed from ``test_cm_*``)
  - ``loso_fold_best_model_metrics.csv`` (fold metadata)

By default ensemble rows are excluded. Set ``KEEP_ENSEMBLE = True`` below to keep ensemble rows.

After scanning all setup subfolders under the root, writes at the root:

- ``loso_accuracy_mean_std_by_setup.csv`` — columns ``window_setup``, ``model_type``, ``mean``, ``std``
  (test accuracy: best row per fold per type by robust macro-F1, then mean/std of ``test_accuracy`` across folds).
- ``loso_f1_class_mean_std_by_setup.csv`` — columns ``window_setup``, ``model_type``,
  ``f1_class0_mean``, ``f1_class0_std``, ``f1_class1_mean``, ``f1_class1_std`` (per-class F1 mean/std
  across folds from ``test_cm_tn/fp/fn/tp`` via :func:`utils.binary_classification_metrics.binary_f1_per_class_or_nan`;
  undefined class on a fold → NaN; mean/std across folds use only finite values). Macro F1 is not in this table.

If ``KEEP_ENSEMBLE`` is True, leaderboard / fold-metrics CSVs are **not** copied into the output subfolder (only figures + README).

Edit ``POSTPROCESS_ROOT``, ``KEEP_ENSEMBLE``, and ``OUTPUT_SUBDIR_NAME_OVERRIDE`` in this file, then run::

    python postprocess_loso_exclude_ensemble.py
"""

from __future__ import annotations

import sys
from pathlib import Path

def _find_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "requirements.txt").is_file() and (candidate / "experiments").is_dir():
            return candidate
    raise RuntimeError(f"Could not locate repository root from {start}")

_REPO_ROOT = _find_repo_root(Path(__file__).resolve())
_AUTOGLUON_DIR = _REPO_ROOT / "experiments" / "autogluon"
for _p in (_REPO_ROOT, _AUTOGLUON_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.binary_classification_metrics import binary_f1_per_class_or_nan, binary_f1_macro_robust

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MULTI_WINDOW_ROOT = (
    PROJECT_ROOT / "outputs" / "FoG_dataset_outputs" / "autogluon_loso_multi_window_v3_nanmap"
)
OUTPUT_SUBDIR_NO_ENSEMBLE = "loso_no_ensemble"
OUTPUT_SUBDIR_WITH_ENSEMBLE = "loso_postprocess"
# Backward-compatible default for ``process_setup_dir(..., out_subdir_name=...)``.
OUTPUT_SUBDIR_NAME = OUTPUT_SUBDIR_NO_ENSEMBLE

# ---- Run configuration (edit here) ----
POSTPROCESS_ROOT: Path = DEFAULT_MULTI_WINDOW_ROOT
# True: keep WeightedEnsemble / Ensemble leaderboard rows; False: filter them out.
KEEP_ENSEMBLE: bool = True
# None: use ``loso_postprocess`` if KEEP_ENSEMBLE else ``loso_no_ensemble``; else set a folder name string.
OUTPUT_SUBDIR_NAME_OVERRIDE: Optional[str] = None

COL_MODEL_TYPE = "model_type"
ROBUST_MACRO_COL = "test_f1_macro_robust"

# Grouped bar / legend: high-contrast, evenly spaced hues (~similar chroma); unknown → gray.
MODEL_TYPE_BAR_COLORS: Dict[str, str] = {
    "XGBoost": "darkgrey",       # blue
    "LightGBM": "navajowhite",      # orange (vs blue)
    "CatBoost": "cornflowerblue",      # emerald
    "Random Forest": "orchid", # red
    "Extra Trees": "pink",   # pink
    "NNFastAI": "tomato", 
    "NNTorch": "lightgreen",
    "RealMLP": "paleturquoise",
    "Ensemble": "cornflowerblue",      # near-black
}

LB_NAME = "loso_fold_leaderboard_test.csv"


def _fold_x_axis_label(test_subject_val) -> str:
    """Tick text: only the subject id as a plain number (e.g. ``01`` → ``1``), no ``F``/parens."""
    s = str(test_subject_val).strip()
    if s.isdigit():
        return str(int(s))
    return s
FOLD_METRICS_NAME = "loso_fold_best_model_metrics.csv"


def plot_leaderboard_f1_scatter_by_fold(
    leaderboard_df: pd.DataFrame,
    out_png: str,
    score_col: str = ROBUST_MACRO_COL,
) -> None:
    """
    Grouped bar chart: per LOSO fold, one bar per model type (best robust macro-F1 per type).
    Wide figure scales with fold count; white background; large fonts (tick/axis ~140, legend ~125).
    Output filename remains ``loso_leaderboard_f1_macro_scatter_by_fold.png`` for compatibility.
    """
    if leaderboard_df.empty or score_col not in leaderboard_df.columns:
        return
    if COL_MODEL_TYPE not in leaderboard_df.columns:
        return

    df = leaderboard_df.dropna(subset=[score_col, "model", "fold_idx"]).copy()
    _best_idx = df.groupby(["fold_idx", COL_MODEL_TYPE], sort=False)[score_col].idxmax()
    df = df.loc[_best_idx].copy()

    fold_ids = sorted(df["fold_idx"].unique())
    n_folds = len(fold_ids)
    if n_folds == 0:
        return

    types = sorted(df[COL_MODEL_TYPE].unique())
    n_types = len(types)
    type_to_color = {
        t: MODEL_TYPE_BAR_COLORS.get(str(t), "#7f7f7f") for t in types
    }

    # Large fonts: tick/axis bumped further; legend matches
    FS_TICK = 120
    FS_LEGEND = 100
    FS_AXIS = 120

    x = np.arange(n_folds, dtype=float)
    width = 0.8 / max(n_types, 1)

    # Width scales with fold count so grouped bars stay inside the axes (avoid right-edge clip).
    fig_w = max(22.0, float(n_folds) * 3.5)
    fig_h = max(36.0, 18.0 + float(n_folds) * 0.12)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for i, t in enumerate(types):
        heights: List[float] = []
        for fid in fold_ids:
            sub = df[(df["fold_idx"] == fid) & (df[COL_MODEL_TYPE] == t)]
            if len(sub) > 0:
                heights.append(float(sub[score_col].iloc[0]))
            else:
                heights.append(0.0)
        offset = (i - (n_types - 1) / 2.0) * width
        ax.bar(
            x + offset,
            heights,
            width * 0.95,
            label=str(t),
            color=type_to_color.get(t, "gray"),
            edgecolor="k",
            linewidth=0.8,
        )

    ax.set_xticks(x)
    subj = df.groupby("fold_idx")["test_subject"].first()
    labels = [_fold_x_axis_label(subj.get(k, "")) for k in fold_ids]
    ax.set_xticklabels(labels, fontsize=FS_TICK)
    ax.set_xlabel("LOSO fold (test subject)", fontsize=FS_AXIS)
    ax.set_ylabel("Test F1 macro (robust)", fontsize=FS_AXIS)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlim(-0.6, float(n_folds) - 0.4)

    ax.legend(
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
        fontsize=FS_LEGEND,
        frameon=True,
    )

    # Leave room for y-labels, x tick digits, and legend (tight_layout clips outside legend).
    fig.subplots_adjust(left=0.07, right=0.82, bottom=0.10, top=0.96)
    plt.savefig(
        out_png,
        dpi=200,
        bbox_inches="tight",
        pad_inches=1.2,
        facecolor="white",
        edgecolor="none",
    )
    plt.close()


def plot_f1_macro_errorbar_by_model_type(
    leaderboard_df: pd.DataFrame,
    out_png: str,
    score_col: str = ROBUST_MACRO_COL,
) -> None:
    """
    Per model type: mean test F1 macro across folds ± sample std (after best-per-fold-per-type).
    Vertical error bars with a marker at the mean.
    """
    if leaderboard_df.empty or score_col not in leaderboard_df.columns:
        return
    if COL_MODEL_TYPE not in leaderboard_df.columns:
        return
    if "fold_idx" not in leaderboard_df.columns:
        return

    df = leaderboard_df.dropna(subset=[score_col, COL_MODEL_TYPE, "fold_idx"]).copy()
    _best_idx = df.groupby(["fold_idx", COL_MODEL_TYPE], sort=False)[score_col].idxmax()
    df = df.loc[_best_idx].copy()

    types = sorted(df[COL_MODEL_TYPE].astype(str).unique())
    if not types:
        return

    n_types = len(types)
    type_to_color = {
        t: MODEL_TYPE_BAR_COLORS.get(str(t), "#7f7f7f") for t in types
    }

    means: List[float] = []
    stds: List[float] = []
    for t in types:
        vals = df.loc[df[COL_MODEL_TYPE] == t, score_col].astype(float)
        means.append(float(vals.mean()))
        stds.append(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)

    x = np.arange(n_types, dtype=float)
    FS_TICK = 22
    FS_AXIS = 24

    fig_w = max(12.0, float(n_types) * 1.8)
    fig_h = 8.5
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for i, t in enumerate(types):
        ax.errorbar(
            x[i],
            means[i],
            yerr=stds[i],
            fmt="o",
            color=type_to_color.get(t, "gray"),
            ecolor=type_to_color.get(t, "gray"),
            elinewidth=2.0,
            capsize=8.0,
            capthick=2.0,
            markersize=12,
            markeredgecolor="k",
            markeredgewidth=0.6,
            label=None,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(types, fontsize=FS_TICK)
    ax.set_xlabel("Model type", fontsize=FS_AXIS)
    ax.set_ylabel("Test F1 macro robust (mean ± std across folds)", fontsize=FS_AXIS)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(-0.02, 1.05)
    fig.subplots_adjust(bottom=0.22, left=0.10, right=0.98, top=0.94)
    plt.savefig(
        out_png,
        dpi=200,
        bbox_inches="tight",
        pad_inches=0.6,
        facecolor="white",
        edgecolor="none",
    )
    plt.close()


def is_ensemble_mask(df: pd.DataFrame) -> pd.Series:
    if "model" not in df.columns:
        raise ValueError("leaderboard CSV must have a 'model' column")
    m = df["model"].astype(str)
    mask_name = m.str.startswith("WeightedEnsemble")
    if "model_type" in df.columns:
        mask_name = mask_name | (df["model_type"].astype(str) == "Ensemble")
    return mask_name


def filter_leaderboard_no_ensemble(lb: pd.DataFrame) -> pd.DataFrame:
    return lb.loc[~is_ensemble_mask(lb)].copy()


def ensure_robust_macro_col(leaderboard_df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure ``ROBUST_MACRO_COL`` exists.

    Priority:
    1) Existing ``test_f1_macro_robust`` column
    2) Recompute from ``test_cm_tn/fp/fn/tp`` via robust class-aware averaging
    """
    df = leaderboard_df.copy()
    if ROBUST_MACRO_COL in df.columns:
        df[ROBUST_MACRO_COL] = pd.to_numeric(df[ROBUST_MACRO_COL], errors="coerce")
        return df

    cm_cols = ("test_cm_tn", "test_cm_fp", "test_cm_fn", "test_cm_tp")
    if not all(c in df.columns for c in cm_cols):
        df[ROBUST_MACRO_COL] = np.nan
        return df

    vals: List[float] = []
    for _, row in df.iterrows():
        f0, f1c = f1_class0_class1_from_confusion_counts(
            row[cm_cols[0]], row[cm_cols[1]], row[cm_cols[2]], row[cm_cols[3]]
        )
        finite = [v for v in (f0, f1c) if np.isfinite(v)]
        vals.append(float(np.mean(finite)) if finite else float("nan"))
    df[ROBUST_MACRO_COL] = vals
    return df


def accuracy_mean_std_by_model_type(
    leaderboard_df: pd.DataFrame,
) -> Dict[str, Tuple[float, float]]:
    """
    Per model type: best robust macro-F1 per fold, then mean/std of ``test_accuracy`` across folds.

    Returns ``{model_type: (mean_accuracy, std)}``. Missing ``test_accuracy`` / empty → ``{}``.
    """
    out: Dict[str, Tuple[float, float]] = {}
    acc_col = "test_accuracy"
    if leaderboard_df.empty or acc_col not in leaderboard_df.columns:
        return out
    if COL_MODEL_TYPE not in leaderboard_df.columns:
        return out
    if "fold_idx" not in leaderboard_df.columns:
        return out

    df = ensure_robust_macro_col(leaderboard_df)
    df = df.dropna(subset=[ROBUST_MACRO_COL, "fold_idx", COL_MODEL_TYPE]).copy()
    if df.empty:
        return out

    _best_idx = df.groupby(["fold_idx", COL_MODEL_TYPE], sort=False)[ROBUST_MACRO_COL].idxmax()
    df_best = df.loc[_best_idx].copy()

    for t in sorted(df_best[COL_MODEL_TYPE].astype(str).unique()):
        vals = pd.to_numeric(
            df_best.loc[df_best[COL_MODEL_TYPE].astype(str) == t, acc_col],
            errors="coerce",
        ).dropna()
        if len(vals) == 0:
            out[t] = (float(np.nan), float(np.nan))
        else:
            m = float(vals.mean())
            s = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            out[t] = (m, s)
    return out


def f1_class0_class1_from_confusion_counts(
    tn: Any, fp: Any, fn: Any, tp: Any
) -> Tuple[float, float]:
    """
    Per-class F1 from sklearn-style counts (rows=true 0/1, cols=pred 0/1): ``[[tn, fp], [fn, tp]]``.

    Reconstructs ``y_true`` / ``y_pred`` and uses :func:`binary_f1_per_class_or_nan` so that if a
    class has **no support in y_true** on that fold, its F1 is **NaN** (not sklearn's placeholder 0).
    """
    try:
        tn = int(float(tn))
        fp = int(float(fp))
        fn = int(float(fn))
        tp = int(float(tp))
    except (TypeError, ValueError):
        return float("nan"), float("nan")
    if min(tn, fp, fn, tp) < 0:
        return float("nan"), float("nan")
    n = tn + fp + fn + tp
    if n == 0:
        return float("nan"), float("nan")
    # True 0: tn+fp rows; true 1: fn+tp rows. Pred order matches each block.
    y_true = [0] * (tn + fp) + [1] * (fn + tp)
    y_pred = [0] * tn + [1] * fp + [0] * fn + [1] * tp
    return binary_f1_per_class_or_nan(y_true, y_pred)


def _mean_std_finite(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return float(np.nan), float(np.nan)
    m = float(arr.mean())
    s = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return m, s


def f1_macro_mean_std_by_model_type(
    leaderboard_df: pd.DataFrame,
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """
    Per model type: best robust macro-F1 per fold, then across folds:

    - ``f1_macro``: mean and sample std of robust macro-F1.
    - ``f1_class0`` / ``f1_class1``: from CM counts on those same rows; **NaN** for a class if it has
      no true support on that fold (then mean/std across folds skip that fold for that metric).

    Returns ``{model_type: {"f1_macro": (m, s), "f1_class0": (m, s), "f1_class1": (m, s)}}``.
    Empty / missing columns → ``{}``.
    """
    out: Dict[str, Dict[str, Tuple[float, float]]] = {}
    score_col = ROBUST_MACRO_COL
    cm_cols = ("test_cm_tn", "test_cm_fp", "test_cm_fn", "test_cm_tp")
    if leaderboard_df.empty:
        return out
    if COL_MODEL_TYPE not in leaderboard_df.columns:
        return out
    if "fold_idx" not in leaderboard_df.columns:
        return out

    df = ensure_robust_macro_col(leaderboard_df)
    df = df.dropna(subset=[score_col, "fold_idx", COL_MODEL_TYPE]).copy()
    if df.empty:
        return out

    _best_idx = df.groupby(["fold_idx", COL_MODEL_TYPE], sort=False)[score_col].idxmax()
    df_best = df.loc[_best_idx].copy()

    has_cm = all(c in df_best.columns for c in cm_cols)

    for t in sorted(df_best[COL_MODEL_TYPE].astype(str).unique()):
        sub = df_best.loc[df_best[COL_MODEL_TYPE].astype(str) == t]
        macro = pd.to_numeric(sub[score_col], errors="coerce").dropna()
        if len(macro) == 0:
            m_macro, s_macro = float(np.nan), float(np.nan)
        else:
            m_macro = float(macro.mean())
            s_macro = float(macro.std(ddof=1)) if len(macro) > 1 else 0.0

        inner: Dict[str, Tuple[float, float]] = {
            "f1_macro": (m_macro, s_macro),
        }

        if has_cm:
            c0_list: List[float] = []
            c1_list: List[float] = []
            for _, row in sub.iterrows():
                f0, f1c = f1_class0_class1_from_confusion_counts(
                    row[cm_cols[0]],
                    row[cm_cols[1]],
                    row[cm_cols[2]],
                    row[cm_cols[3]],
                )
                c0_list.append(f0)
                c1_list.append(f1c)
            inner["f1_class0"] = _mean_std_finite(c0_list)
            inner["f1_class1"] = _mean_std_finite(c1_list)
        else:
            nan2 = (float(np.nan), float(np.nan))
            inner["f1_class0"] = nan2
            inner["f1_class1"] = nan2

        out[t] = inner
    return out


def per_fold_f1_detail(
    leaderboard_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Per model type, per fold: F1 class 0, F1 class 1, F1 macro (robust).

    Best row per (fold, model_type) by robust macro-F1. Per-class F1 from CM counts via
    :func:`binary_f1_per_class_or_nan`; macro = mean of **only present** classes' F1 (single-class
    fold → macro equals that class's F1, not ``(0 + F1)/2``).

    Returns a DataFrame with columns:
        ``fold_idx``, ``test_subject``, ``model_type``, ``model``,
        ``f1_class0``, ``f1_class1``, ``f1_macro_robust``.
    """
    score_col = ROBUST_MACRO_COL
    cm_cols = ("test_cm_tn", "test_cm_fp", "test_cm_fn", "test_cm_tp")
    out_cols = [
        "fold_idx", "test_subject", "model_type", "model",
        "f1_class0", "f1_class1", "f1_macro_robust",
    ]
    if leaderboard_df.empty:
        return pd.DataFrame(columns=out_cols)
    if COL_MODEL_TYPE not in leaderboard_df.columns or "fold_idx" not in leaderboard_df.columns:
        return pd.DataFrame(columns=out_cols)

    df = ensure_robust_macro_col(leaderboard_df)
    df = df.dropna(subset=[score_col, "fold_idx", COL_MODEL_TYPE]).copy()
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    has_cm = all(c in df.columns for c in cm_cols)
    if not has_cm:
        return pd.DataFrame(columns=out_cols)

    _best_idx = df.groupby(["fold_idx", COL_MODEL_TYPE], sort=False)[score_col].idxmax()
    df_best = df.loc[_best_idx].copy()

    rows: List[Dict[str, Any]] = []
    for _, r in df_best.iterrows():
        f0, f1c = f1_class0_class1_from_confusion_counts(
            r[cm_cols[0]], r[cm_cols[1]], r[cm_cols[2]], r[cm_cols[3]],
        )
        finite = [v for v in (f0, f1c) if np.isfinite(v)]
        macro_robust = float(np.mean(finite)) if finite else float("nan")
        rows.append({
            "fold_idx": r["fold_idx"],
            "test_subject": r.get("test_subject", ""),
            "model_type": r[COL_MODEL_TYPE],
            "model": r.get("model", ""),
            "f1_class0": f0,
            "f1_class1": f1c,
            "f1_macro_robust": macro_robust,
        })

    return pd.DataFrame(rows).sort_values(
        ["model_type", "fold_idx"], kind="stable",
    ).reset_index(drop=True)


def build_fold_best_metrics_no_ensemble(
    orig_fold: pd.DataFrame,
    lb_no_ens: pd.DataFrame,
) -> pd.DataFrame:
    lb_no_ens = ensure_robust_macro_col(lb_no_ens)
    meta_candidates = [
        "fold_idx",
        "test_subject",
        "val_subject",
        "n_train",
        "n_val",
        "n_test",
        "window_setup_id",
    ]
    meta_cols = [c for c in meta_candidates if c in orig_fold.columns]

    metric_cols_to_clear = [
        "accuracy",
        "recall_class1",
        "f1_class0",
        "f1_class1",
        "cm_tn",
        "cm_fp",
        "cm_fn",
        "cm_tp",
        "confusion_matrix_str",
    ]

    rows: List[dict] = []
    for fold_idx in sorted(orig_fold["fold_idx"].unique()):
        o = orig_fold.loc[orig_fold["fold_idx"] == fold_idx]
        if o.empty:
            continue
        orig_row = o.iloc[0]
        g = lb_no_ens.loc[lb_no_ens["fold_idx"] == fold_idx]
        if g.empty:
            row = {c: orig_row[c] for c in meta_cols}
            row["best_model"] = ""
            row["model_type"] = ""
            row["f1_macro"] = np.nan
            for c in metric_cols_to_clear:
                if c in orig_fold.columns:
                    row[c] = np.nan
            rows.append(row)
            continue

        g = g.dropna(subset=[ROBUST_MACRO_COL])
        if g.empty:
            row = {c: orig_row[c] for c in meta_cols}
            row["best_model"] = ""
            row["model_type"] = ""
            row["f1_macro"] = np.nan
            for c in metric_cols_to_clear:
                if c in orig_fold.columns:
                    row[c] = np.nan
            rows.append(row)
            continue
        best_idx = g[ROBUST_MACRO_COL].idxmax()
        best = g.loc[best_idx]
        row = {c: orig_row[c] for c in meta_cols}
        row["best_model"] = best["model"]
        row["model_type"] = str(best[COL_MODEL_TYPE]) if COL_MODEL_TYPE in best.index else ""
        row["f1_macro"] = float(best[ROBUST_MACRO_COL])
        for c in metric_cols_to_clear:
            if c in orig_fold.columns:
                row[c] = np.nan
        rows.append(row)

    return pd.DataFrame(rows)


def process_setup_dir(
    setup_dir: Path,
    out_subdir_name: str = OUTPUT_SUBDIR_NAME,
    *,
    exclude_ensemble: bool = True,
) -> tuple[
    bool,
    Optional[Dict[str, Tuple[float, float]]],
    Optional[Dict[str, Dict[str, Tuple[float, float]]]],
]:
    lb_path = setup_dir / LB_NAME
    fold_path = setup_dir / FOLD_METRICS_NAME
    if not lb_path.is_file() or not fold_path.is_file():
        print(f"[skip] missing CSVs under {setup_dir}")
        return False, None, None

    lb = pd.read_csv(lb_path)
    orig_fold = pd.read_csv(fold_path)

    lb = ensure_robust_macro_col(lb)
    if ROBUST_MACRO_COL not in lb.columns or not pd.to_numeric(lb[ROBUST_MACRO_COL], errors="coerce").notna().any():
        print(f"[skip] no usable {ROBUST_MACRO_COL} in {lb_path}")
        return False, None, None

    if exclude_ensemble:
        lb_work = filter_leaderboard_no_ensemble(lb)
        if lb_work.empty:
            print(f"[skip] no non-ensemble rows after filter: {setup_dir}")
            return False, None, None
    else:
        lb_work = lb.copy()
        if lb_work.empty:
            print(f"[skip] empty leaderboard: {setup_dir}")
            return False, None, None

    out_dir = setup_dir / out_subdir_name
    out_dir.mkdir(parents=True, exist_ok=True)

    if exclude_ensemble:
        lb_work.to_csv(out_dir / LB_NAME, index=False)
        fold_new = build_fold_best_metrics_no_ensemble(orig_fold, lb_work)
        fold_new.to_csv(out_dir / FOLD_METRICS_NAME, index=False)

    plot_leaderboard_f1_scatter_by_fold(
        lb_work,
        str(out_dir / "loso_leaderboard_f1_macro_scatter_by_fold.png"),
        score_col=ROBUST_MACRO_COL,
    )
    plot_f1_macro_errorbar_by_model_type(
        lb_work,
        str(out_dir / "loso_leaderboard_f1_macro_errorbar_by_model_type.png"),
        score_col=ROBUST_MACRO_COL,
    )

    acc_stats = accuracy_mean_std_by_model_type(lb_work)
    f1_stats = f1_macro_mean_std_by_model_type(lb_work)
    if "test_accuracy" not in lb.columns:
        print(f"  [warn] no test_accuracy column in {lb_path}; accuracy summary will be empty.")
    cm_need = ("test_cm_tn", "test_cm_fp", "test_cm_fn", "test_cm_tp")
    if not all(c in lb_work.columns for c in cm_need):
        print(
            f"  [warn] missing test_cm_* columns in {lb_path}; "
            "f1_class0 / f1_class1 in summary will be NaN."
        )

    fold_f1_df = per_fold_f1_detail(lb_work)
    if not fold_f1_df.empty:
        fold_f1_path = out_dir / "loso_per_fold_f1_by_model_type.csv"
        fold_f1_df.to_csv(fold_f1_path, index=False, encoding="utf-8")
        print(f"  Wrote per-fold F1 detail: {fold_f1_path}")

    if exclude_ensemble:
        readme = (
            "Filtered out WeightedEnsemble* / model_type Ensemble from leaderboard.\n"
            "Saved loso_fold_leaderboard_test.csv and loso_fold_best_model_metrics.csv here.\n"
        )
    else:
        readme = (
            "Kept all leaderboard rows including WeightedEnsemble / Ensemble.\n"
            "Did not copy leaderboard or fold-metrics CSVs into this folder (only figures).\n"
        )
    readme += (
        "See root loso_accuracy_mean_std_by_setup.csv and "
        "loso_f1_class_mean_std_by_setup.csv for summary tables.\n"
    )
    (out_dir / "README_postprocess.txt").write_text(readme, encoding="utf-8")

    print(f"[ok] {setup_dir.name} -> {out_dir}")
    return True, acc_stats, f1_stats


def _accuracy_mean_std_long_by_setup(
    per_setup: List[Tuple[str, Dict[str, Tuple[float, float]]]],
) -> pd.DataFrame:
    """Columns: ``window_setup``, ``model_type``, ``mean``, ``std``."""
    rows: List[Dict[str, Any]] = []
    for window_setup, d in per_setup:
        for model_type, (mean_v, std_v) in sorted(d.items(), key=lambda x: str(x[0])):
            rows.append(
                {
                    "window_setup": window_setup,
                    "model_type": model_type,
                    "mean": mean_v,
                    "std": std_v,
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=["window_setup", "model_type", "mean", "std"],
        )
    return pd.DataFrame(rows).sort_values(
        ["window_setup", "model_type"], kind="stable"
    ).reset_index(drop=True)


def _f1_class_mean_std_by_setup(
    per_setup: List[Tuple[str, Dict[str, Dict[str, Tuple[float, float]]]]],
) -> pd.DataFrame:
    """Columns: ``window_setup``, ``model_type``, class-0/1 ``mean``/``std`` (four F1 columns)."""
    out_cols = [
        "window_setup",
        "model_type",
        "f1_class0_mean",
        "f1_class0_std",
        "f1_class1_mean",
        "f1_class1_std",
    ]
    rows: List[Dict[str, Any]] = []
    for window_setup, d in per_setup:
        for model_type in sorted(d.keys(), key=str):
            inner = d[model_type]
            m0, s0 = inner.get("f1_class0", (float("nan"), float("nan")))
            m1, s1 = inner.get("f1_class1", (float("nan"), float("nan")))
            rows.append(
                {
                    "window_setup": window_setup,
                    "model_type": model_type,
                    "f1_class0_mean": m0,
                    "f1_class0_std": s0,
                    "f1_class1_mean": m1,
                    "f1_class1_std": s1,
                }
            )
    if not rows:
        return pd.DataFrame(columns=out_cols)
    return pd.DataFrame(rows).sort_values(
        ["window_setup", "model_type"], kind="stable"
    ).reset_index(drop=True)


def main() -> None:
    root = Path(POSTPROCESS_ROOT).resolve()
    if not root.is_dir():
        raise SystemExit(f"Not a directory: {root}")

    exclude_ensemble = not KEEP_ENSEMBLE
    out_subdir = OUTPUT_SUBDIR_NAME_OVERRIDE
    if out_subdir is None:
        out_subdir = (
            OUTPUT_SUBDIR_WITH_ENSEMBLE if KEEP_ENSEMBLE else OUTPUT_SUBDIR_NO_ENSEMBLE
        )

    n_ok = 0
    acc_per_setup: List[Tuple[str, Dict[str, Tuple[float, float]]]] = []
    f1_per_setup: List[Tuple[str, Dict[str, Tuple[float, float]]]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        ok, acc_stats, f1_stats = process_setup_dir(
            child,
            out_subdir_name=out_subdir,
            exclude_ensemble=exclude_ensemble,
        )
        if ok:
            n_ok += 1
            if acc_stats is not None:
                acc_per_setup.append((child.name, acc_stats))
            if f1_stats is not None:
                f1_per_setup.append((child.name, f1_stats))

    if acc_per_setup:
        all_types_acc = sorted({m for _, d in acc_per_setup for m in d.keys()})
        if not all_types_acc:
            print(
                "[warn] No test_accuracy-derived stats (empty model types); "
                "skipped loso_accuracy_mean_std_by_setup.csv."
            )
        else:
            acc_df = _accuracy_mean_std_long_by_setup(acc_per_setup)
            out_acc = root / "loso_accuracy_mean_std_by_setup.csv"
            acc_df.to_csv(out_acc, index=False)
            print(
                f"Wrote test accuracy mean/std (cols=window_setup, model_type, mean, std): {out_acc}"
            )

    if f1_per_setup:
        all_types_f1 = sorted({m for _, d in f1_per_setup for m in d.keys()})
        if not all_types_f1:
            print(
                "[warn] No F1 stats (empty model types); "
                "skipped loso_f1_class_mean_std_by_setup.csv."
            )
        else:
            f1_df = _f1_class_mean_std_by_setup(f1_per_setup)
            out_f1 = root / "loso_f1_class_mean_std_by_setup.csv"
            f1_df.to_csv(out_f1, index=False)
            print(
                f"Wrote F1 macro / class0 / class1 mean±std "
                f"(cols=window_setup, model_type, metric, mean, std): {out_f1}"
            )

    print(f"Done. Processed {n_ok} setup folder(s) under {root}")


if __name__ == "__main__":
    main()
