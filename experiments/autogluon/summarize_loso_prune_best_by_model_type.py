"""
Summarize LOSO feature-prune outputs: per fold, per ``model_type``, pick the best model
by ``score_test`` (test F1 macro) with fallback to ``test_accuracy``.

**Paired mode** (preferred): if ``<proxy_name>_no_prune/`` exists alongside ``<proxy_name>/``,
no-prune metrics come from the dedicated baseline leaderboard and prune metrics from the
pruned experiment — all folds present in both contribute.

**Legacy mode** (fallback): when no ``_no_prune`` sibling exists, a single leaderboard is
split by ``_Prune`` model-name suffix; metrics use only intersection folds.

Metrics per variant: test accuracy, F1 class 0, F1 class 1, robust F1 macro (from
confusion matrix; single-class folds count only the present class), n_features.

Writes CSV under
``outputs/FoG_dataset_outputs/autogluon_loso_feature_prune/<WINDOW_SETUP_ID>/``:

- ``loso_best_prune_vs_no_prune_by_model_type.csv``
- ``loso_feature_frequency_best_prune_model.csv``
- ``loso_nfastai_feature_frequency_proportions.csv`` (if ``feature_mapping.csv`` exists)
- ``loso_best_prune_model_type_fold_export.csv``
- ``loso_nnfastai_best_prune_feature_heatmap.csv`` (same grid as the NNFastAI heatmap PNG)
- ``loso_nnfastai_best_prune_feature_heatmap_mapped.csv`` — rows = all ``variable_name`` rows
  from ``--heatmap-filter-mapping`` (default: window-setup ``feature_mapping.csv``), with
  ``paper_feature``, same ``fold_idx_*`` columns, ``fold_frequency``, and ``freq_ratio``.
- ``loso_paired_fold_prune_vs_no_prune_metrics.csv`` — per fold, per ``model_type``, the best
  ``no_prune_paired`` and ``prune`` models (paired mode) or intersection ``no_prune`` / ``prune``
  (legacy): accuracy, F1 per class, robust macro F1, confusion matrix, ``score_test``.

Usage (from project root)::

    python summarize_loso_prune_best_by_model_type.py

    python summarize_loso_prune_best_by_model_type.py --window-setup-id current_plus_40pct_before
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from utils.binary_classification_metrics import binary_f1_per_class_or_nan

# Match ``training_LOSO_autogluon.COL_MODEL_TYPE`` without importing AutoGluon.
COL_TYPE = "model_type"

# Suffix appended by training_LOSO_autogluon_feature_prune for no-prune baseline directories.
NO_PRUNE_SUFFIX = "_no_prune"
# ``WeightedEnsembleModel`` maps to paper label ``Ensemble`` in training_LOSO_autogluon.
EXCLUDE_MODEL_TYPES_FOR_TYPE_SUMMARY = frozenset({"Ensemble"})
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURE_PRUNE_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "FoG_dataset_outputs"
    / "autogluon_loso_feature_prune_nval2_no_time_limit_v2"
)

# NNFastAI proxy folder name (matches ``feature_prune_loso_window_setup.PROXY_EXPERIMENTS``).
NNFASTAI_PROXY_NAME = "proxy_FASTAI"
# ``paper_model_type`` label in ``training_LOSO_autogluon`` for NNFastAiTabularModel.
NNFASTAI_MODEL_TYPE = "NNFastAI"
TURN_CORR_COMBINED_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "FoG_dataset_outputs"
    / "ACII results"
    / "corr results"
    / "turn_feature_correlation_all_features_combined.csv"
)


def find_latest_loso_save_dir(experiment_dir: Path) -> Path:
    matches = list(experiment_dir.glob("autogluon_*_LOSO"))
    if not matches:
        raise FileNotFoundError(f"No autogluon_*_LOSO under {experiment_dir}")
    return max(matches, key=lambda p: p.stat().st_mtime)


def is_prune_model_name(model_name: str) -> bool:
    """AutoGluon pruned models use names like ``LightGBM/T1_Prune``."""
    return str(model_name).endswith("_Prune")


def resolve_fold_subject_dir(loso_save_dir: Path, test_subject: Any) -> Path:
    """
    Match ``fold_subject_<id>`` on disk. ``pd.read_csv`` often turns ``01`` into ``int(1)``;
    ``fold_subject_1`` then misses ``fold_subject_01``.
    """
    if test_subject is None:
        return loso_save_dir / "fold_subject_"
    if isinstance(test_subject, float) and np.isnan(test_subject):
        return loso_save_dir / "fold_subject_"
    if isinstance(test_subject, (int, np.integer)):
        s = str(int(test_subject))
    elif isinstance(test_subject, float):
        s = str(int(test_subject)) if test_subject == int(test_subject) else str(test_subject).strip()
    else:
        s = str(test_subject).strip()
        if s.endswith(".0") and s[:-2].isdigit():
            s = str(int(float(s)))
    candidates = [s]
    if s.isdigit():
        z2 = str(int(s)).zfill(2)
        if z2 != s:
            candidates.append(z2)
    for c in candidates:
        p = loso_save_dir / f"fold_subject_{c}"
        if p.is_dir():
            return p
    return loso_save_dir / f"fold_subject_{candidates[-1]}"


def load_features_list_for_model(
    fold_dir: Path,
    model_name: str,
) -> List[str]:
    jpath = fold_dir / "features_per_model.json"
    if not jpath.is_file():
        return []
    with open(jpath, encoding="utf-8") as f:
        fm = json.load(f)
    raw = fm.get(model_name)
    if raw is None:
        raw = fm.get(str(model_name))
    if isinstance(raw, list):
        return [str(x) for x in raw]
    return []


def load_n_features_for_model(
    fold_dir: Path,
    model_name: str,
) -> Optional[int]:
    feats = load_features_list_for_model(fold_dir, model_name)
    return len(feats) if feats else None


def collect_feature_universe_from_folds(loso_save_dir: Path) -> Set[str]:
    """
    Union of feature names from each fold's ``features_after_prune_*.csv`` (predictor-level pool
    after pruning), so rows with frequency 0 are features never used by any fold's best-prune model.
    """
    universe: Set[str] = set()
    for fold_dir in sorted(loso_save_dir.glob("fold_subject_*")):
        if not fold_dir.is_dir():
            continue
        for fp in fold_dir.glob("features_after_prune_*.csv"):
            try:
                df = pd.read_csv(fp)
            except Exception:
                continue
            col = "feature" if "feature" in df.columns else df.columns[0]
            universe.update(df[col].astype(str))
    return universe


def feature_frequency_best_prune_model(
    loso_save_dir: Path,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """
    Per ``model_type``, per fold: among that type's ``*_Prune`` rows only, pick best by
    ``score_test`` (else ``test_accuracy``) — same rule as ``summarize_one_loso_run`` ``per_fold_all``
    for prune. Count how often each feature appears in that model's ``features_per_model.json`` list.

    Returns columns: ``model_type``, ``feature_name``, ``fold_frequency``, ``n_folds_loso``,
    ``n_folds_prune_any`` (per-type prune fold count, matching the main summary). ``paper_feature``
    is added in :func:`attach_paper_feature_column` when a mapping file is present.
    """
    lb_path = loso_save_dir / "loso_fold_leaderboard_test.csv"
    if not lb_path.is_file():
        return pd.DataFrame(), f"missing {lb_path}"

    lb = pd.read_csv(lb_path)
    req = {"model", "fold_idx", COL_TYPE}
    if not req.issubset(lb.columns):
        return pd.DataFrame(), f"leaderboard missing columns (need {req})"

    if "score_test" not in lb.columns and "test_accuracy" not in lb.columns:
        return pd.DataFrame(), "leaderboard has neither score_test nor test_accuracy"

    lb = lb.copy()
    lb["model"] = lb["model"].astype(str)
    lb[COL_TYPE] = lb[COL_TYPE].astype(str)
    _ens = lb[COL_TYPE].str.strip().isin(EXCLUDE_MODEL_TYPES_FOR_TYPE_SUMMARY) | lb[
        "model"
    ].str.contains("WeightedEnsemble", case=False, na=False)
    lb = lb.loc[~_ens].copy()
    lb["is_prune"] = lb["model"].map(is_prune_model_name)

    fold_ids = sorted(lb["fold_idx"].unique())
    model_types = sorted(lb[COL_TYPE].unique())

    rows: List[Dict[str, Any]] = []
    for mt in model_types:
        counts: Counter[str] = Counter()
        n_prune_any = 0
        for fid in fold_ids:
            base = lb[(lb["fold_idx"] == fid) & (lb[COL_TYPE] == mt)]
            if base.empty:
                continue
            sub_p = base[base["is_prune"]]
            if sub_p.empty:
                continue
            row_p = pick_best_row(sub_p)
            if row_p is None:
                continue
            n_prune_any += 1
            ts = row_p.get("test_subject")
            mname = str(row_p["model"])
            fold_dir = resolve_fold_subject_dir(loso_save_dir, ts)
            feats = load_features_list_for_model(fold_dir, mname)
            for feat in feats:
                counts[feat] += 1

        if n_prune_any == 0:
            continue

        universe = collect_feature_universe_from_folds(loso_save_dir) | set(counts.keys())
        if not universe:
            continue

        for fname in sorted(universe):
            rows.append(
                {
                    "model_type": mt,
                    "feature_name": fname,
                    "fold_frequency": int(counts.get(fname, 0)),
                    "n_folds_loso": int(len(fold_ids)),
                    "n_folds_prune_any": int(n_prune_any),
                }
            )

    if not rows:
        return pd.DataFrame(), "no prune rows for any model type (or empty feature universe)"

    out = pd.DataFrame(rows)
    out = out.sort_values(
        ["model_type", "fold_frequency", "feature_name"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    return out, None


def load_feature_mapping_variable_names(feature_mapping_path: Path) -> Set[str]:
    """Column ``variable_name`` from ``feature_mapping.csv`` (trimmed strings)."""
    df = pd.read_csv(feature_mapping_path)
    if "variable_name" not in df.columns:
        raise ValueError(f"{feature_mapping_path} has no column 'variable_name'")
    return set(df["variable_name"].astype(str).str.strip())


def attach_paper_feature_column(
    df: pd.DataFrame,
    feature_mapping_path: Path,
) -> pd.DataFrame:
    """
    Left-map ``paper_feature`` from ``feature_mapping.csv`` using ``variable_name`` as key.
    The new column is inserted immediately **before** ``feature_name``. Unmapped names get NaN.
    If the file is missing or lacks ``paper_feature`` / ``variable_name``, returns ``df`` unchanged.
    """
    if df.empty or "feature_name" not in df.columns:
        return df
    if not feature_mapping_path.is_file():
        return df
    try:
        mmap = pd.read_csv(feature_mapping_path)
    except Exception:
        return df
    if "variable_name" not in mmap.columns or "paper_feature" not in mmap.columns:
        return df
    mmap = mmap[["variable_name", "paper_feature"]].drop_duplicates(
        subset=["variable_name"], keep="first"
    )
    mmap["variable_name"] = mmap["variable_name"].astype(str).str.strip()
    mdict = dict(zip(mmap["variable_name"], mmap["paper_feature"]))
    out = df.copy()
    key = out["feature_name"].astype(str).str.strip()
    out["paper_feature"] = key.map(mdict)
    cols = [c for c in out.columns if c != "paper_feature"]
    fi = cols.index("feature_name")
    cols.insert(fi, "paper_feature")
    return out[cols]


def build_nfastai_feature_proportions(
    freq_df: pd.DataFrame,
    variable_names: Set[str],
) -> pd.DataFrame:
    """
    **proxy_FASTAI** and ``model_type == NNFastAI`` rows only; keep ``feature_name`` in ``variable_names``.
    Adds ``fold_freq_over_n_folds_loso`` and ``fold_freq_over_n_folds_prune_any``.
    """
    if freq_df.empty or "proxy_experiment" not in freq_df.columns:
        return pd.DataFrame()
    if "model_type" not in freq_df.columns:
        return pd.DataFrame()
    sub = freq_df[freq_df["proxy_experiment"] == NNFASTAI_PROXY_NAME].copy()
    if sub.empty:
        return pd.DataFrame()
    sub = sub[sub["model_type"].astype(str) == NNFASTAI_MODEL_TYPE].copy()
    if sub.empty:
        return pd.DataFrame()
    sub["feature_name"] = sub["feature_name"].astype(str)
    sub = sub[sub["feature_name"].isin(variable_names)].copy()
    if sub.empty:
        return pd.DataFrame()
    nl = pd.to_numeric(sub["n_folds_loso"], errors="coerce")
    npr = pd.to_numeric(sub["n_folds_prune_any"], errors="coerce")
    ff = pd.to_numeric(sub["fold_frequency"], errors="coerce")
    sub["fold_freq_over_n_folds_loso"] = np.where(nl > 0, ff / nl, np.nan)
    sub["fold_freq_over_n_folds_prune_any"] = np.where(npr > 0, ff / npr, np.nan)
    sub = sub.sort_values(
        ["fold_frequency", "feature_name"],
        ascending=[False, True],
    ).reset_index(drop=True)
    return sub


def fold_winning_models_json_to_fold_indices_json(raw: Any) -> str:
    """``fold_winning_models_json`` cell -> compact ``[1,3,5]`` string; empty if invalid."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    try:
        d = json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return ""
    if not isinstance(d, dict):
        return ""
    try:
        keys = sorted(int(float(k)) for k in d.keys())
    except (ValueError, TypeError):
        return ""
    return json.dumps(keys, ensure_ascii=False, separators=(",", ":"))


def export_model_type_fold_summary(
    summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Columns: ``proxy_experiment``, ``model_type``, ``variant``, ``row_label``,
    ``n_features_mean``, ``n_features_min``, ``n_features_max``, ``n_folds_prune``,
    ``fold_indices_json`` (sorted keys from ``fold_winning_models_json``).
    """
    want = [
        "proxy_experiment",
        "model_type",
        "variant",
        "row_label",
        "n_features_mean",
        "n_features_min",
        "n_features_max",
        "n_folds_prune",
        "n_folds_prune_any",
        "fold_winning_models_json",
    ]
    cols = [c for c in want if c in summary_df.columns]
    if not cols:
        return pd.DataFrame()
    out = summary_df[cols].copy()
    if "fold_winning_models_json" in out.columns:
        out["fold_indices_json"] = out["fold_winning_models_json"].map(
            fold_winning_models_json_to_fold_indices_json
        )
        out = out.drop(columns=["fold_winning_models_json"])
    return out


def _robust_f1_from_cm_row(row: pd.Series) -> Tuple[float, float, float]:
    """
    Compute (f1_class0, f1_class1, f1_macro_robust) from leaderboard CM columns.
    Returns NaN for a class absent from y_true; macro is mean of finite per-class F1.
    """
    cm_cols = ("test_cm_tn", "test_cm_fp", "test_cm_fn", "test_cm_tp")
    try:
        tn = int(float(row[cm_cols[0]]))
        fp = int(float(row[cm_cols[1]]))
        fn = int(float(row[cm_cols[2]]))
        tp = int(float(row[cm_cols[3]]))
    except (TypeError, ValueError, KeyError):
        return float("nan"), float("nan"), float("nan")
    n = tn + fp + fn + tp
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    y_true = [0] * (tn + fp) + [1] * (fn + tp)
    y_pred = [0] * tn + [1] * fp + [0] * fn + [1] * tp
    f0, f1c = binary_f1_per_class_or_nan(y_true, y_pred)
    finite = [v for v in (f0, f1c) if np.isfinite(v)]
    macro = float(np.mean(finite)) if finite else float("nan")
    return f0, f1c, macro


def pick_best_row(sub: pd.DataFrame) -> Optional[pd.Series]:
    """Best by ``score_test`` (F1 macro), else max ``test_accuracy``."""
    if sub.empty:
        return None
    if "score_test" in sub.columns:
        s = pd.to_numeric(sub["score_test"], errors="coerce")
        if s.notna().any():
            return sub.loc[s.idxmax()]
    if "test_accuracy" in sub.columns:
        s = pd.to_numeric(sub["test_accuracy"], errors="coerce")
        if s.notna().any():
            return sub.loc[s.idxmax()]
    return sub.iloc[0]


def mean_std(vals: List[float]) -> Tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    a = np.asarray(vals, dtype=float)
    mu = float(np.mean(a))
    sig = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
    return mu, sig


def _load_and_filter_leaderboard(lb_path: Path) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Load leaderboard CSV, drop ensemble rows, return ``(df, warning)``."""
    if not lb_path.is_file():
        return None, f"missing {lb_path}"
    lb = pd.read_csv(lb_path)
    req = {"model", "fold_idx", COL_TYPE}
    if not req.issubset(lb.columns):
        return None, f"leaderboard missing columns (need {req})"
    if "score_test" not in lb.columns and "test_accuracy" not in lb.columns:
        return None, "leaderboard has neither score_test nor test_accuracy"
    lb = lb.copy()
    lb["model"] = lb["model"].astype(str)
    lb[COL_TYPE] = lb[COL_TYPE].astype(str)
    _ens = lb[COL_TYPE].str.strip().isin(EXCLUDE_MODEL_TYPES_FOR_TYPE_SUMMARY) | lb[
        "model"
    ].str.contains("WeightedEnsemble", case=False, na=False)
    return lb.loc[~_ens].copy(), None


def _cm_int_from_row(row: pd.Series, col: str) -> Any:
    if col not in row.index:
        return float("nan")
    try:
        return int(float(row[col]))
    except (TypeError, ValueError):
        return float("nan")


def _fold_record(
    fid: int,
    row: pd.Series,
    loso_save_dir: Path,
) -> Dict[str, Any]:
    """Build a per-fold record with accuracy, robust F1 metrics, and feature count."""
    ts = row.get("test_subject")
    mname = str(row["model"])
    fold_dir = resolve_fold_subject_dir(loso_save_dir, ts)
    n_feat = load_n_features_for_model(fold_dir, mname)
    acc = row.get("test_accuracy")
    f0, f1c, f1_macro_robust = _robust_f1_from_cm_row(row)
    return {
        "fold_idx": int(fid),
        "test_subject": str(ts) if ts is not None else "",
        "winning_model": mname,
        "test_accuracy": float(acc) if pd.notna(acc) else float("nan"),
        "f1_class0": f0,
        "f1_class1": f1c,
        "f1_macro_robust": f1_macro_robust,
        "n_features": float(n_feat) if n_feat is not None else float("nan"),
    }


def _fold_record_with_cm(
    fid: int,
    row: pd.Series,
    loso_save_dir: Path,
    variant: str,
) -> Dict[str, Any]:
    """
    Same picks as :func:`_fold_record`, plus confusion-matrix counts, ``score_test``,
    and ``variant`` (``no_prune_paired`` / ``prune`` / ``no_prune`` for legacy).
    """
    rec = _fold_record(fid, row, loso_save_dir)
    rec["variant"] = variant
    rec["test_cm_tn"] = _cm_int_from_row(row, "test_cm_tn")
    rec["test_cm_fp"] = _cm_int_from_row(row, "test_cm_fp")
    rec["test_cm_fn"] = _cm_int_from_row(row, "test_cm_fn")
    rec["test_cm_tp"] = _cm_int_from_row(row, "test_cm_tp")
    if "score_test" in row.index:
        st = row.get("score_test")
        rec["score_test"] = float(st) if pd.notna(st) else float("nan")
    else:
        rec["score_test"] = float("nan")
    if "val_subject" in row.index and pd.notna(row.get("val_subject")):
        rec["val_subject"] = str(row.get("val_subject"))
    return rec


def _paired_per_fold_prune_vs_no_prune_long(
    lb_prune: pd.DataFrame,
    prune_dir: Path,
    lb_no_prune: pd.DataFrame,
    no_prune_dir: Path,
    proxy_experiment: str,
) -> pd.DataFrame:
    """
    One row per (``model_type``, ``fold_idx``, ``variant``) for ``no_prune_paired`` and
    ``prune``, using the **same** ``pick_best_row`` rules as :func:`_summarize_paired`.
    """
    lb_prune = lb_prune.copy()
    lb_prune["is_prune"] = lb_prune["model"].map(is_prune_model_name)

    no_prune_folds = sorted(lb_no_prune["fold_idx"].unique())
    no_prune_types = set(lb_no_prune[COL_TYPE].unique())
    prune_types = set(lb_prune[COL_TYPE].unique())
    model_types = sorted(no_prune_types | prune_types)

    out_rows: List[Dict[str, Any]] = []
    for mt in model_types:
        # Mirror :func:`_summarize_paired`: prune rows for every fold with a winning *_Prune;
        # no_prune_paired only where baseline also has a winning row on that fold.
        prune_sub = lb_prune[(lb_prune[COL_TYPE] == mt) & lb_prune["is_prune"]]
        prune_fold_ids = sorted(prune_sub["fold_idx"].unique()) if not prune_sub.empty else []

        recs_prune_rows: List[Tuple[int, pd.Series]] = []
        for fid in prune_fold_ids:
            sub_p = prune_sub[prune_sub["fold_idx"] == fid]
            row_p = pick_best_row(sub_p)
            if row_p is None:
                continue
            recs_prune_rows.append((int(fid), row_p))

        prune_fold_set = {fid for fid, _ in recs_prune_rows}

        for fid, row_p in recs_prune_rows:
            r_pr = _fold_record_with_cm(fid, row_p, prune_dir, "prune")
            r_pr["proxy_experiment"] = proxy_experiment
            r_pr["model_type"] = mt
            out_rows.append(r_pr)

        for fid in no_prune_folds:
            if int(fid) not in prune_fold_set:
                continue
            base_np = lb_no_prune[
                (lb_no_prune["fold_idx"] == fid) & (lb_no_prune[COL_TYPE] == mt)
            ]
            if base_np.empty:
                continue
            row_np = pick_best_row(base_np)
            if row_np is None:
                continue
            r_np = _fold_record_with_cm(int(fid), row_np, no_prune_dir, "no_prune_paired")
            r_np["proxy_experiment"] = proxy_experiment
            r_np["model_type"] = mt
            out_rows.append(r_np)

    if not out_rows:
        return pd.DataFrame()
    df = pd.DataFrame(out_rows)
    cols = [
        "proxy_experiment",
        "model_type",
        "variant",
        "fold_idx",
        "test_subject",
        "val_subject",
        "winning_model",
        "score_test",
        "test_accuracy",
        "f1_class0",
        "f1_class1",
        "f1_macro_robust",
        "test_cm_tn",
        "test_cm_fp",
        "test_cm_fn",
        "test_cm_tp",
        "n_features",
    ]
    cols = [c for c in cols if c in df.columns]
    return df[cols].sort_values(["model_type", "fold_idx", "variant"]).reset_index(drop=True)


def _legacy_intersection_per_fold_prune_vs_no_prune_long(
    lb: pd.DataFrame,
    loso_save_dir: Path,
    proxy_experiment: str,
) -> pd.DataFrame:
    """
    Legacy leaderboard: same folds and picks as :func:`_summarize_legacy` when both
    prune and no-prune exist (intersection). Variants ``no_prune`` and ``prune`` match
    the aggregate summary row labels for that mode.
    """
    lb = lb.copy()
    lb["is_prune"] = lb["model"].map(is_prune_model_name)
    fold_ids = sorted(lb["fold_idx"].unique())
    model_types = sorted(lb[COL_TYPE].unique())

    folds_with_prune_by_type: Dict[str, set] = {}
    for mt in model_types:
        pr_sub = lb[(lb[COL_TYPE] == mt) & lb["is_prune"]]
        folds_with_prune_by_type[mt] = (
            set(pr_sub["fold_idx"].unique()) if not pr_sub.empty else set()
        )

    folds_with_no_prune_by_type: Dict[str, set] = {}
    for mt in model_types:
        np_sub = lb[(lb[COL_TYPE] == mt) & (~lb["is_prune"])]
        folds_with_no_prune_by_type[mt] = (
            set(np_sub["fold_idx"].unique()) if not np_sub.empty else set()
        )

    paired_folds_by_type: Dict[str, set] = {
        mt: folds_with_prune_by_type[mt] & folds_with_no_prune_by_type[mt]
        for mt in model_types
    }

    out_rows: List[Dict[str, Any]] = []
    for fid in fold_ids:
        for mt in model_types:
            base = lb[(lb["fold_idx"] == fid) & (lb[COL_TYPE] == mt)]
            if base.empty:
                continue
            fp = folds_with_prune_by_type[mt]
            fnp = folds_with_no_prune_by_type[mt]
            has_both = bool(fp) and bool(fnp)
            inter = paired_folds_by_type[mt]
            if not has_both or not inter or fid not in inter:
                continue
            row_np = pick_best_row(base[~base["is_prune"]])
            row_p = pick_best_row(base[base["is_prune"]])
            if row_np is None or row_p is None:
                continue
            r_np = _fold_record_with_cm(int(fid), row_np, loso_save_dir, "no_prune")
            r_pr = _fold_record_with_cm(int(fid), row_p, loso_save_dir, "prune")
            for r in (r_np, r_pr):
                r["proxy_experiment"] = proxy_experiment
                r["model_type"] = mt
                out_rows.append(r)

    if not out_rows:
        return pd.DataFrame()
    df = pd.DataFrame(out_rows)
    cols = [
        "proxy_experiment",
        "model_type",
        "variant",
        "fold_idx",
        "test_subject",
        "val_subject",
        "winning_model",
        "score_test",
        "test_accuracy",
        "f1_class0",
        "f1_class1",
        "f1_macro_robust",
        "test_cm_tn",
        "test_cm_fp",
        "test_cm_fn",
        "test_cm_tp",
        "n_features",
    ]
    cols = [c for c in cols if c in df.columns]
    return df[cols].sort_values(["model_type", "fold_idx", "variant"]).reset_index(drop=True)


def build_per_fold_prune_comparison_long_df(
    prune_save_dir: Path,
    no_prune_save_dir: Optional[Path],
    proxy_experiment: str,
) -> pd.DataFrame:
    """Paired or legacy per-fold detail for ``loso_best_prune_vs_no_prune_by_model_type``."""
    lb_path = prune_save_dir / "loso_fold_leaderboard_test.csv"
    lb_p, err = _load_and_filter_leaderboard(lb_path)
    if lb_p is None:
        return pd.DataFrame()

    if no_prune_save_dir is not None:
        lb_np, err2 = _load_and_filter_leaderboard(
            no_prune_save_dir / "loso_fold_leaderboard_test.csv"
        )
        if lb_np is None:
            return pd.DataFrame()
        return _paired_per_fold_prune_vs_no_prune_long(
            lb_p, prune_save_dir, lb_np, no_prune_save_dir, proxy_experiment
        )
    return _legacy_intersection_per_fold_prune_vs_no_prune_long(
        lb_p, prune_save_dir, proxy_experiment
    )


def _aggregate_variant_metrics(
    recs_metric: List[Dict[str, Any]],
    recs_all: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute mean/std for accuracy, F1 class0/1, robust F1 macro, and n_features stats."""
    accs = [r["test_accuracy"] for r in recs_metric if not np.isnan(r["test_accuracy"])]
    f0s = [r["f1_class0"] for r in recs_metric if not np.isnan(r["f1_class0"])]
    f1s = [r["f1_class1"] for r in recs_metric if not np.isnan(r["f1_class1"])]
    fms = [r["f1_macro_robust"] for r in recs_metric if not np.isnan(r["f1_macro_robust"])]
    nfs = [r["n_features"] for r in recs_all if not np.isnan(r["n_features"])]

    am, astd = mean_std(accs)
    f0m, f0std = mean_std(f0s)
    f1m, f1std = mean_std(f1s)
    fmm, fmstd = mean_std(fms)
    nf_mean, _ = mean_std(nfs)
    nf_min = float(np.min(nfs)) if nfs else float("nan")
    nf_max = float(np.max(nfs)) if nfs else float("nan")
    return {
        "test_accuracy_mean": am,
        "test_accuracy_std": astd,
        "f1_class0_mean": f0m,
        "f1_class0_std": f0std,
        "f1_class1_mean": f1m,
        "f1_class1_std": f1std,
        "f1_macro_robust_mean": fmm,
        "f1_macro_robust_std": fmstd,
        "n_features_mean": nf_mean,
        "n_features_min": nf_min,
        "n_features_max": nf_max,
    }


def summarize_one_loso_run(
    loso_save_dir: Path,
    no_prune_loso_save_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """
    Returns ``(summary_df, warning)`` with one row per (model_type, variant).
    variant is ``no_prune`` or ``prune``.

    **Paired mode** (``no_prune_loso_save_dir`` is not None): no-prune metrics come from
    the dedicated baseline leaderboard; prune metrics from ``loso_save_dir``. All folds
    present in both leaderboards are used (full paired comparison).

    **Legacy mode** (``no_prune_loso_save_dir`` is None): falls back to splitting a single
    leaderboard by ``_Prune`` suffix (intersection-only folds when both exist).

    Metrics per variant: accuracy, F1 class 0/1, robust F1 macro (from confusion matrix),
    n_features.
    """
    # --- Load prune leaderboard (always required) ---
    lb_prune, err = _load_and_filter_leaderboard(
        loso_save_dir / "loso_fold_leaderboard_test.csv"
    )
    if lb_prune is None:
        return pd.DataFrame(), err

    # --- Paired mode: separate no-prune baseline leaderboard ---
    lb_no_prune: Optional[pd.DataFrame] = None
    no_prune_dir_for_features: Path = loso_save_dir
    if no_prune_loso_save_dir is not None:
        lb_no_prune, err_np = _load_and_filter_leaderboard(
            no_prune_loso_save_dir / "loso_fold_leaderboard_test.csv"
        )
        if lb_no_prune is None:
            return pd.DataFrame(), f"no-prune baseline: {err_np}"
        no_prune_dir_for_features = no_prune_loso_save_dir

    paired_mode = lb_no_prune is not None

    if paired_mode:
        return _summarize_paired(
            lb_prune, loso_save_dir, lb_no_prune, no_prune_dir_for_features
        )
    return _summarize_legacy(lb_prune, loso_save_dir)


def _summarize_paired(
    lb_prune: pd.DataFrame,
    prune_dir: Path,
    lb_no_prune: pd.DataFrame,
    no_prune_dir: Path,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """
    Paired comparison producing three rows per model_type:

    * **no_prune** — best no-prune model per fold from the baseline, across **all** folds.
    * **no_prune_paired** — same source, restricted to folds where ``_Prune`` models exist.
    * **prune** — best ``_Prune``-suffix model per fold, only folds where such models exist.
    """
    lb_prune = lb_prune.copy()
    lb_prune["is_prune"] = lb_prune["model"].map(is_prune_model_name)

    no_prune_folds = sorted(lb_no_prune["fold_idx"].unique())
    no_prune_types = set(lb_no_prune[COL_TYPE].unique())
    prune_types = set(lb_prune[COL_TYPE].unique())
    model_types = sorted(no_prune_types | prune_types)

    rows_out: List[Dict[str, Any]] = []
    for mt in model_types:
        # --- Prune: folds with actual _Prune suffix models ---
        prune_sub = lb_prune[(lb_prune[COL_TYPE] == mt) & lb_prune["is_prune"]]
        prune_fold_ids = sorted(prune_sub["fold_idx"].unique()) if not prune_sub.empty else []

        recs_prune: List[Dict[str, Any]] = []
        fold_map_prune: Dict[int, str] = {}
        for fid in prune_fold_ids:
            sub_p = prune_sub[prune_sub["fold_idx"] == fid]
            row_p = pick_best_row(sub_p)
            if row_p is None:
                continue
            rec = _fold_record(fid, row_p, prune_dir)
            recs_prune.append(rec)
            fold_map_prune[int(fid)] = rec["winning_model"]

        prune_fold_set = {int(r["fold_idx"]) for r in recs_prune}

        # --- No-prune: all folds ---
        recs_no_prune_all: List[Dict[str, Any]] = []
        fold_map_no_all: Dict[int, str] = {}
        # --- No-prune paired: only folds where _Prune models exist ---
        recs_no_prune_paired: List[Dict[str, Any]] = []
        fold_map_no_paired: Dict[int, str] = {}

        for fid in no_prune_folds:
            base_np = lb_no_prune[
                (lb_no_prune["fold_idx"] == fid) & (lb_no_prune[COL_TYPE] == mt)
            ]
            if base_np.empty:
                continue
            row_np = pick_best_row(base_np)
            if row_np is None:
                continue
            rec = _fold_record(fid, row_np, no_prune_dir)
            recs_no_prune_all.append(rec)
            fold_map_no_all[int(fid)] = rec["winning_model"]
            if int(fid) in prune_fold_set:
                recs_no_prune_paired.append(rec)
                fold_map_no_paired[int(fid)] = rec["winning_model"]

        n_folds_prune = len(recs_prune)
        n_folds_no_prune_all = len(recs_no_prune_all)
        prune_folds_json = (
            json.dumps(sorted(prune_fold_set), ensure_ascii=False, separators=(",", ":"))
            if prune_fold_set
            else ""
        )

        def _emit(
            variant: str,
            row_label: str,
            recs: List[Dict[str, Any]],
            fold_map: Dict[int, str],
        ) -> None:
            if not recs:
                return
            agg = _aggregate_variant_metrics(recs, recs)
            rows_out.append(
                {
                    "model_type": mt,
                    "variant": variant,
                    "row_label": row_label,
                    **agg,
                    "n_folds": len(recs),
                    "n_folds_no_prune_all": n_folds_no_prune_all,
                    "n_folds_prune": n_folds_prune,
                    "prune_fold_ids_json": prune_folds_json,
                    "fold_winning_models_json": json.dumps(
                        fold_map, ensure_ascii=False, sort_keys=True
                    ),
                }
            )

        _emit("no_prune", str(mt), recs_no_prune_all, fold_map_no_all)
        _emit("no_prune_paired", f"{mt}_on_prune_folds", recs_no_prune_paired, fold_map_no_paired)
        _emit("prune", f"{mt}_Prune", recs_prune, fold_map_prune)

    return pd.DataFrame(rows_out), None


def _summarize_legacy(
    lb: pd.DataFrame,
    loso_save_dir: Path,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """
    Legacy single-leaderboard mode: split by ``_Prune`` suffix; metrics on intersection
    folds when both variants exist for a type.
    """
    lb["is_prune"] = lb["model"].map(is_prune_model_name)

    fold_ids = sorted(lb["fold_idx"].unique())
    model_types = sorted(lb[COL_TYPE].unique())

    folds_with_prune_by_type: Dict[str, set] = {}
    for mt in model_types:
        pr_sub = lb[(lb[COL_TYPE] == mt) & lb["is_prune"]]
        folds_with_prune_by_type[mt] = (
            set(pr_sub["fold_idx"].unique()) if not pr_sub.empty else set()
        )

    folds_with_no_prune_by_type: Dict[str, set] = {}
    for mt in model_types:
        np_sub = lb[(lb[COL_TYPE] == mt) & (~lb["is_prune"])]
        folds_with_no_prune_by_type[mt] = (
            set(np_sub["fold_idx"].unique()) if not np_sub.empty else set()
        )

    paired_folds_by_type: Dict[str, set] = {
        mt: folds_with_prune_by_type[mt] & folds_with_no_prune_by_type[mt]
        for mt in model_types
    }

    per_fold_metric: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    per_fold_all: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    for fid in fold_ids:
        for mt in model_types:
            base = lb[(lb["fold_idx"] == fid) & (lb[COL_TYPE] == mt)]
            if base.empty:
                continue
            fp = folds_with_prune_by_type[mt]
            fnp = folds_with_no_prune_by_type[mt]
            has_both = bool(fp) and bool(fnp)
            inter = paired_folds_by_type[mt]

            if has_both:
                if not inter or fid not in inter:
                    continue
                row_np = pick_best_row(base[~base["is_prune"]])
                row_p = pick_best_row(base[base["is_prune"]])
                if row_np is None or row_p is None:
                    continue
                per_fold_metric.setdefault((mt, "no_prune"), []).append(
                    _fold_record(fid, row_np, loso_save_dir)
                )
                per_fold_metric.setdefault((mt, "prune"), []).append(
                    _fold_record(fid, row_p, loso_save_dir)
                )
            else:
                if fnp and not fp:
                    if fid in fnp:
                        row_np = pick_best_row(base[~base["is_prune"]])
                        if row_np is not None:
                            per_fold_metric.setdefault((mt, "no_prune"), []).append(
                                _fold_record(fid, row_np, loso_save_dir)
                            )
                elif fp and not fnp:
                    if fid in fp:
                        row_p = pick_best_row(base[base["is_prune"]])
                        if row_p is not None:
                            per_fold_metric.setdefault((mt, "prune"), []).append(
                                _fold_record(fid, row_p, loso_save_dir)
                            )

    for fid in fold_ids:
        for mt in model_types:
            base = lb[(lb["fold_idx"] == fid) & (lb[COL_TYPE] == mt)]
            if base.empty:
                continue
            sub_np = base[~base["is_prune"]]
            if not sub_np.empty:
                row_np = pick_best_row(sub_np)
                if row_np is not None:
                    per_fold_all.setdefault((mt, "no_prune"), []).append(
                        _fold_record(fid, row_np, loso_save_dir)
                    )
            sub_p = base[base["is_prune"]]
            if not sub_p.empty:
                row_p = pick_best_row(sub_p)
                if row_p is not None:
                    per_fold_all.setdefault((mt, "prune"), []).append(
                        _fold_record(fid, row_p, loso_save_dir)
                    )

    rows_out: List[Dict[str, Any]] = []
    for mt in model_types:
        fp = folds_with_prune_by_type[mt]
        fnp = folds_with_no_prune_by_type[mt]
        has_both = bool(fp) and bool(fnp)
        inter_sorted = sorted(int(x) for x in paired_folds_by_type[mt])
        fold_intersection_json = (
            json.dumps(inter_sorted, ensure_ascii=False, separators=(",", ":"))
            if has_both
            else ""
        )

        n_any_no = len(per_fold_all.get((mt, "no_prune"), []))
        n_any_pr = len(per_fold_all.get((mt, "prune"), []))
        for variant in ("no_prune", "prune"):
            if variant == "no_prune" and not fnp:
                continue
            if variant == "prune" and not fp:
                continue

            key = (mt, variant)
            recs_metric = per_fold_metric.get(key, [])
            if not has_both and not recs_metric:
                continue

            recs_all = per_fold_all.get(key, [])
            agg = _aggregate_variant_metrics(recs_metric, recs_all)

            fold_map = {
                r["fold_idx"]: r["winning_model"]
                for r in (recs_all if variant == "prune" else recs_metric)
            }
            row_label = f"{mt}_Prune" if variant == "prune" else str(mt)
            fold_ids_used = sorted({int(r["fold_idx"]) for r in recs_metric})
            paired_json = (
                json.dumps(fold_ids_used, ensure_ascii=False, separators=(",", ":"))
                if fold_ids_used
                else ""
            )

            rows_out.append(
                {
                    "model_type": mt,
                    "variant": variant,
                    "row_label": row_label,
                    **agg,
                    "n_folds": len(recs_metric),
                    "fold_intersection_json": fold_intersection_json,
                    "n_folds_no_prune_any": n_any_no,
                    "n_folds_prune_any": n_any_pr,
                    "paired_prune_fold_ids_json": paired_json,
                    "fold_winning_models_json": json.dumps(
                        fold_map, ensure_ascii=False, sort_keys=True
                    ),
                }
            )

    return pd.DataFrame(rows_out), None


def plot_nnfastai_best_prune_feature_heatmap(
    loso_save_dir: Path,
    out_path: Path,
    significant_feature_names: Optional[Set[str]] = None,
) -> None:
    """
    Blue-white heatmap: rows = feature names, columns = fold_idx.
    Blue = feature is in the best NNFastAI *_Prune model's feature set for that fold.

    Uses the **same** source as :func:`feature_frequency_best_prune_model`:
    ``features_per_model.json`` via :func:`load_features_list_for_model` (not
    ``features_per_model_long.csv``). Every fold with at least one NNFastAI
    ``*_Prune`` row gets a column; empty JSON lists yield an all-white column.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    lb_path = loso_save_dir / "loso_fold_leaderboard_test.csv"
    if not lb_path.is_file():
        print(f"[heatmap] missing leaderboard: {lb_path}")
        return
    lb = pd.read_csv(lb_path)
    lb["model"] = lb["model"].astype(str)
    lb[COL_TYPE] = lb[COL_TYPE].astype(str)
    lb = lb[lb[COL_TYPE] == NNFASTAI_MODEL_TYPE].copy()
    lb["is_prune"] = lb["model"].map(is_prune_model_name)
    lb = lb[lb["is_prune"]].copy()
    if lb.empty:
        print("[heatmap] no NNFastAI prune rows found")
        return

    fold_ids = sorted(lb["fold_idx"].unique())
    fold_features: Dict[int, Set[str]] = {}
    counts_union: Set[str] = set()

    for fid in fold_ids:
        sub = lb[lb["fold_idx"] == fid]
        best = pick_best_row(sub)
        if best is None:
            continue
        ts = best.get("test_subject")
        mname = str(best["model"])
        fold_dir = resolve_fold_subject_dir(loso_save_dir, ts)
        feats_list = load_features_list_for_model(fold_dir, mname)
        feats = set(feats_list)
        fold_features[int(fid)] = feats
        counts_union |= feats

    if not fold_features:
        print("[heatmap] no feature data collected (no per-fold best prune rows)")
        return

    universe = collect_feature_universe_from_folds(loso_save_dir) | counts_union
    all_features = sorted(universe)
    used_folds = sorted(fold_features.keys())

    matrix = np.zeros((len(all_features), len(used_folds)), dtype=int)
    for j, fid in enumerate(used_folds):
        for i, fname in enumerate(all_features):
            if fname in fold_features[fid]:
                matrix[i, j] = 1

    freq = matrix.sum(axis=1)
    order = np.argsort(-freq)
    matrix = matrix[order]
    all_features = [all_features[i] for i in order]
    significant_feature_names = significant_feature_names or set()
    ytick_labels = [
        (f"{f}*" if f in significant_feature_names else f) for f in all_features
    ]

    # Tabular copy of the heatmap (same row order & fold columns as the figure)
    csv_path = out_path.with_suffix(".csv")
    col_names = [f"fold_idx_{int(fid)}" for fid in used_folds]
    table = pd.DataFrame(matrix, columns=col_names, dtype=int)
    table.insert(0, "feature_name", all_features)
    table["significant_turn_FoF_corr"] = table["feature_name"].isin(significant_feature_names)
    table["fold_frequency"] = matrix.sum(axis=1).astype(int)
    table.to_csv(csv_path, index=False)
    print(f"Wrote heatmap table: {csv_path}")

    cmap = ListedColormap(["white", "#3274A1"])
    fig_h = max(8, len(all_features) * 0.18)
    fig_w = max(6, len(used_folds) * 0.55 + 3)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)

    ax.imshow(matrix, aspect="auto", cmap=cmap, interpolation="nearest")
    ax.set_xticks(range(len(used_folds)))
    ax.set_xticklabels([str(f) for f in used_folds], fontsize=7, rotation=90)
    ax.set_yticks(range(len(all_features)))
    ax.set_yticklabels(ytick_labels, fontsize=5)
    ax.set_xlabel("Fold ID (test subject)")
    ax.set_ylabel("Feature")
    ax.set_title("NNFastAI best-prune model: feature usage per fold")

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Wrote heatmap: {out_path}")


def load_significant_features_from_corr_csv(corr_csv_path: Path) -> Set[str]:
    """
    Load significant feature names from turn-feature correlation CSV.
    Accepts columns:
      - feature name: ``Feature`` (preferred) or ``feature_name``
      - significance: any column starting with ``Is_significant``
    """
    if not corr_csv_path.is_file():
        print(f"[heatmap] missing correlation CSV: {corr_csv_path}")
        return set()
    try:
        df = pd.read_csv(corr_csv_path)
    except Exception as e:
        print(f"[heatmap] failed to read correlation CSV: {e!r}")
        return set()

    feat_col = "Feature" if "Feature" in df.columns else ("feature_name" if "feature_name" in df.columns else None)
    if feat_col is None:
        print("[heatmap] correlation CSV missing feature-name column (Feature / feature_name)")
        return set()

    sig_cols = [c for c in df.columns if str(c).startswith("Is_significant")]
    if not sig_cols:
        print("[heatmap] correlation CSV missing Is_significant* column")
        return set()
    sig_col = sig_cols[0]

    sig_raw = df[sig_col].astype(str).str.strip().str.upper()
    mask = sig_raw.isin({"TRUE", "1", "T", "YES", "Y"})
    return set(df.loc[mask, feat_col].astype(str).str.strip())


def write_nnfastai_heatmap_mapped_subset_csv(
    out_base: Path,
    mapping_csv_path: Path,
    out_name: str = "loso_nnfastai_best_prune_feature_heatmap_mapped.csv",
) -> None:
    """
    From ``loso_nnfastai_best_prune_feature_heatmap.csv``, keep only rows whose
    ``feature_name`` appears in ``mapping_csv_path`` as ``variable_name``, and emit **one row
    per mapping row** (in mapping file order). Missing features get all-zero fold columns.

    Adds ``paper_feature`` and ``freq_ratio`` = ``fold_frequency`` / number of ``fold_idx_*`` columns.
    """
    heat_csv = out_base / "loso_nnfastai_best_prune_feature_heatmap.csv"
    if not heat_csv.is_file():
        print(f"[heatmap-mapped] skip: missing {heat_csv.name}")
        return
    if not mapping_csv_path.is_file():
        print(f"[heatmap-mapped] skip: missing mapping {mapping_csv_path}")
        return
    mmap = pd.read_csv(mapping_csv_path)
    if "variable_name" not in mmap.columns or "paper_feature" not in mmap.columns:
        print("[heatmap-mapped] mapping CSV needs columns: paper_feature, variable_name")
        return
    mmap = mmap[["paper_feature", "variable_name"]].drop_duplicates(
        subset=["variable_name"], keep="first"
    )

    full = pd.read_csv(heat_csv)
    fold_cols = sorted(
        [c for c in full.columns if c.startswith("fold_idx_")],
        key=lambda x: int(x.replace("fold_idx_", "")),
    )
    n_folds = len(fold_cols)
    name_to_row: Dict[str, pd.Series] = {}
    for _, r in full.iterrows():
        name_to_row[str(r["feature_name"]).strip()] = r

    def _csv_bool(val: Any) -> bool:
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        s = str(val).strip().lower()
        return s in ("true", "1", "t", "yes", "y")

    rows: List[Dict[str, Any]] = []
    for _, mr in mmap.iterrows():
        vn = str(mr["variable_name"]).strip()
        pap = mr["paper_feature"]
        if vn in name_to_row:
            r = name_to_row[vn]
            fold_vals = {c: int(pd.to_numeric(r.get(c, 0), errors="coerce") or 0) for c in fold_cols}
            sig = _csv_bool(r.get("significant_turn_FoF_corr", False))
            freq = int(pd.to_numeric(r.get("fold_frequency"), errors="coerce") or sum(fold_vals.values()))
        else:
            fold_vals = {c: 0 for c in fold_cols}
            sig = False
            freq = 0
        freq_ratio = float(freq) / float(n_folds) if n_folds else float("nan")
        row: Dict[str, Any] = {
            "paper_feature": pap,
            "feature_name": vn,
            **fold_vals,
            "significant_turn_FoF_corr": sig,
            "fold_frequency": freq,
            "freq_ratio": freq_ratio,
        }
        rows.append(row)

    out_path = out_base / out_name
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Wrote heatmap (feature_mapping rows only): {out_path} ({len(rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "LOSO prune vs no-prune summary. Paired mode: uses <proxy>_no_prune/ baseline "
            "when available (all folds). Legacy: intersection folds from _Prune suffix split."
        ),
    )
    ap.add_argument(
        "--window-setup-id",
        default="prev_and_current",
        help="Subfolder under autogluon_loso_feature_prune (default: current_plus_40pct_before).",
    )
    ap.add_argument(
        "--output-name",
        default="loso_best_prune_vs_no_prune_by_model_type.csv",
        help="Output filename written under the window-setup folder.",
    )
    ap.add_argument(
        "--proxies",
        nargs="*",
        default=None,
        help="If set, only these proxy run folder names (e.g. proxy_LGB_default).",
    )
    ap.add_argument(
        "--feature-freq-output-name",
        default="loso_feature_frequency_best_prune_model.csv",
        help="Per-feature fold counts for best *_Prune model per fold (under window-setup folder).",
    )
    ap.add_argument(
        "--feature-mapping",
        default="feature_mapping.csv",
        help="CSV with column variable_name (under window-setup folder). Used for NNFastAI proportions export.",
    )
    ap.add_argument(
        "--output-nfastai-proportions-name",
        default="loso_nfastai_feature_frequency_proportions.csv",
        help="NNFastAI-only feature frequencies with proportions (filtered by feature_mapping).",
    )
    ap.add_argument(
        "--output-model-type-export-name",
        default="loso_best_prune_model_type_fold_export.csv",
        help="Compact model-type rows + fold_indices_json from fold_winning_models_json.",
    )
    ap.add_argument(
        "--heatmap-filter-mapping",
        default=None,
        help=(
            "Path to feature_mapping.csv (paper_feature, variable_name) used to build "
            "loso_nnfastai_best_prune_feature_heatmap_mapped.csv. Default: "
            "<out_base>/<--feature-mapping>."
        ),
    )
    ap.add_argument(
        "--heatmap-mapped-output-name",
        default="loso_nnfastai_best_prune_feature_heatmap_mapped.csv",
        help="Output CSV: mapping rows only + paper_feature + freq_ratio.",
    )
    ap.add_argument(
        "--paired-fold-detail-output-name",
        default="loso_paired_fold_prune_vs_no_prune_metrics.csv",
        help=(
            "Per-fold metrics for best no-prune vs best prune (same picks as aggregate "
            "no_prune_paired / prune rows)."
        ),
    )
    args = ap.parse_args()

    out_base = FEATURE_PRUNE_ROOT / args.window_setup_id
    if not out_base.is_dir():
        raise SystemExit(f"Missing folder: {out_base}")

    proxy_dirs: List[Path] = []
    for p in sorted(out_base.iterdir()):
        if not p.is_dir():
            continue
        if not p.name.startswith("proxy_"):
            continue
        if p.name.endswith(NO_PRUNE_SUFFIX):
            continue
        if args.proxies and p.name not in args.proxies:
            continue
        proxy_dirs.append(p)

    if not proxy_dirs:
        raise SystemExit(f"No proxy_* directories under {out_base}")

    combined: List[pd.DataFrame] = []
    combined_freq: List[pd.DataFrame] = []
    combined_fold_detail: List[pd.DataFrame] = []
    all_df: Optional[pd.DataFrame] = None
    freq_full: Optional[pd.DataFrame] = None
    for exp_dir in proxy_dirs:
        try:
            save_dir = find_latest_loso_save_dir(exp_dir)
        except FileNotFoundError as e:
            print(f"[skip] {exp_dir.name}: {e}")
            continue

        no_prune_save_dir: Optional[Path] = None
        no_prune_exp_dir = out_base / f"{exp_dir.name}{NO_PRUNE_SUFFIX}"
        if no_prune_exp_dir.is_dir():
            try:
                no_prune_save_dir = find_latest_loso_save_dir(no_prune_exp_dir)
                print(f"[info] {exp_dir.name}: using paired no-prune baseline from {no_prune_exp_dir.name}")
            except FileNotFoundError:
                print(f"[info] {exp_dir.name}: {no_prune_exp_dir.name} has no LOSO output; using legacy mode")

        df, wmsg = summarize_one_loso_run(save_dir, no_prune_save_dir)
        if df.empty:
            print(f"[warn] {exp_dir.name}: empty summary ({wmsg})")
        else:
            if wmsg:
                print(f"[note] {exp_dir.name}: {wmsg}")
            df.insert(0, "proxy_experiment", exp_dir.name)
            df.insert(1, "loso_save_dir", str(save_dir))
            combined.append(df)
            mode_label = "paired" if no_prune_save_dir else "legacy"
            print(f"[ok] {exp_dir.name}: {len(df)} model-type rows ({mode_label} mode) from {save_dir.name}")

        df_freq, wfreq = feature_frequency_best_prune_model(save_dir)
        if df_freq.empty:
            print(f"[warn] {exp_dir.name}: feature frequency skipped ({wfreq})")
        else:
            df_freq.insert(0, "proxy_experiment", exp_dir.name)
            combined_freq.append(df_freq)
            print(
                f"[ok] {exp_dir.name}: {len(df_freq)} feature rows (best-prune frequency) "
                f"from {save_dir.name}"
            )

        fold_det = build_per_fold_prune_comparison_long_df(
            save_dir, no_prune_save_dir, exp_dir.name
        )
        if not fold_det.empty:
            combined_fold_detail.append(fold_det)
            print(
                f"[ok] {exp_dir.name}: {len(fold_det)} per-fold detail rows "
                f"({'paired' if no_prune_save_dir else 'legacy'} picks)"
            )

    if combined:
        all_df = pd.concat(combined, axis=0, ignore_index=True)
        out_path = out_base / args.output_name
        all_df.to_csv(out_path, index=False)
        print(f"\nWrote: {out_path}")
    else:
        print("[warn] No model-type summary rows written.")

    if combined_freq:
        freq_full = pd.concat(combined_freq, axis=0, ignore_index=True)
        mapping_path = out_base / args.feature_mapping
        freq_full = attach_paper_feature_column(freq_full, mapping_path)
        freq_path = out_base / args.feature_freq_output_name
        freq_full.to_csv(freq_path, index=False)
        print(f"Wrote: {freq_path}")
    else:
        print("[warn] No feature-frequency tables written (all proxy runs failed).")

    if not combined and not combined_freq and not combined_fold_detail:
        raise SystemExit("No outputs written.")

    if combined_fold_detail:
        fold_detail_path = out_base / args.paired_fold_detail_output_name
        pd.concat(combined_fold_detail, axis=0, ignore_index=True).to_csv(
            fold_detail_path, index=False
        )
        print(f"Wrote: {fold_detail_path}")

    # --- NNFastAI feature proportions (feature_mapping variable_name filter) ---
    mapping_path = out_base / args.feature_mapping
    if freq_full is not None and mapping_path.is_file():
        try:
            variables = load_feature_mapping_variable_names(mapping_path)
            nfastai_df = build_nfastai_feature_proportions(freq_full, variables)
            if not nfastai_df.empty:
                nfastai_path = out_base / args.output_nfastai_proportions_name
                nfastai_df.to_csv(nfastai_path, index=False)
                print(f"Wrote: {nfastai_path} ({len(nfastai_df)} rows)")
            else:
                print(
                    f"[warn] {NNFASTAI_PROXY_NAME!r} or no matching features in "
                    f"{mapping_path.name}; skipped {args.output_nfastai_proportions_name!r}."
                )
        except Exception as e:
            print(f"[warn] NNFastAI proportions export failed: {e!r}")
    elif freq_full is not None:
        print(f"[warn] Missing {mapping_path} — skip NNFastAI proportions export.")

    # --- Compact model-type rows + fold index list ---
    if all_df is not None and not all_df.empty:
        export_df = export_model_type_fold_summary(all_df)
        if not export_df.empty:
            export_path = out_base / args.output_model_type_export_name
            export_df.to_csv(export_path, index=False)
            print(f"Wrote: {export_path} ({len(export_df)} rows)")
        else:
            print(
                "[warn] export_model_type_fold_summary produced empty frame (missing columns?)."
            )

    # --- NNFastAI best-prune feature heatmap per fold ---
    fastai_prune_dir = out_base / NNFASTAI_PROXY_NAME
    if fastai_prune_dir.is_dir():
        try:
            fastai_save_dir = find_latest_loso_save_dir(fastai_prune_dir)
            heatmap_path = out_base / "loso_nnfastai_best_prune_feature_heatmap.png"
            sig_features = load_significant_features_from_corr_csv(TURN_CORR_COMBINED_CSV)
            plot_nnfastai_best_prune_feature_heatmap(
                fastai_save_dir,
                heatmap_path,
                significant_feature_names=sig_features,
            )
            map_heat = (
                Path(args.heatmap_filter_mapping).expanduser().resolve()
                if args.heatmap_filter_mapping
                else (out_base / args.feature_mapping)
            )
            write_nnfastai_heatmap_mapped_subset_csv(
                out_base,
                map_heat,
                out_name=args.heatmap_mapped_output_name,
            )
        except FileNotFoundError:
            print(f"[warn] No LOSO output under {fastai_prune_dir.name}; heatmap skipped.")


if __name__ == "__main__":
    main()
