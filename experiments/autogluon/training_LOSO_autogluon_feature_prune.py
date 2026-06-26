"""
LOSO + AutoGluon ``feature_prune_kwargs`` for window setup experiments.

For each proxy model class (see ``PROXY_EXPERIMENTS``), runs **two** LOSO experiments:

1. **No-prune baseline** (``<run_name>_no_prune/``) — same model family and HPO, no feature pruning.
2. **Prune experiment** (``<run_name>/``) — with ``feature_prune_kwargs``.

Each experiment writes to its own folder:
``outputs/.../autogluon_loso_feature_prune/<WINDOW_SETUP_ID>/<run_name>/``.

Per fold, under ``fold_subject_<id>/``:

- ``features_after_prune_<n>.csv`` — predictor-level features after prune (``n`` = feature count).
- ``features_per_model.json`` / ``features_per_model_long.csv`` — per-model feature lists.

After each experiment, writes ``loso_model_accuracy_feature_summary.csv`` (one row per
model per fold: ``test_accuracy``, per-class F1, robust macro F1, confusion matrix counts,
and feature count from ``features_per_model.json``) in the timestamped LOSO folder and a
copy next to ``<run_name>/``. For **prune** runs (not ``*_no_prune``), only models whose
name ends with ``_Prune`` are included so baseline HPO variants are not mixed in.

Each proxy run trains **only** the model family matching that run's ``proxy_model_class``
(when ``use_fixed_hps`` is True).

Validation uses ``N_VAL_SUBJECTS`` randomly chosen participants (default 4) as AutoGluon
``tuning_data``; CSV column ``val_subject`` lists them separated by ``|``.

Edit ``PROXY_EXPERIMENTS``, ``PROXY_EXPERIMENTS_TO_RUN``,
``BASE_FEATURE_PRUNE_KWARGS``, ``N_VAL_SUBJECTS``, and ``main()`` locals, then from project root::

    python training_LOSO_autogluon_feature_prune.py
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


import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

import numpy as np
import pandas as pd

import training_LOSO_autogluon as tls
from summarize_loso_prune_best_by_model_type import resolve_fold_subject_dir
from utils.binary_classification_metrics import binary_f1_per_class_or_nan

# AutoGluon model classes (proxy for feature pruning — each experiment trains only this family).
from autogluon.tabular.models.fastainn.tabular_nn_fastai import NNFastAiTabularModel
from autogluon.tabular.models.lgb.lgb_model import LGBModel
from autogluon.tabular.models.realmlp.realmlp_model import RealMLPModel
from autogluon.tabular.models.rf.rf_model import RFModel
from autogluon.tabular.models.tabular_nn.torch.tabular_nn_torch import TabularNeuralNetTorchModel
from autogluon.tabular.models.xgboost.xgboost_model import XGBoostModel


WINDOW_SETUP_ID = "prev_and_current"

# Validation pool: number of held-out **participant** IDs used as AutoGluon ``tuning_data`` (not test).
N_VAL_SUBJECTS = 2

# (output_subdir_name, proxy_model_class)
# Use ``LGBModel`` explicitly for the LightGBM proxy (same behavior as omitting the key was in older code).
PROXY_EXPERIMENTS: List[Tuple[str, Optional[Type[Any]]]] = [
    ("proxy_LGB_default", LGBModel),
    ("proxy_XGB", XGBoostModel),
    ("proxy_RF", RFModel),
    ("proxy_NN_TORCH", TabularNeuralNetTorchModel),
    ("proxy_FASTAI", NNFastAiTabularModel),
    ("proxy_REALMLP", RealMLPModel),
]

# If ``None``: train every proxy in ``PROXY_EXPERIMENTS``. If a list (e.g. only NN/FastAI/RealMLP),
# skip ``run_loso_autogluon`` for other names and load their summaries from ``out_base`` or
# ``FALLBACK_SUMMARY_ROOT`` (see below).
# PROXY_EXPERIMENTS_TO_RUN: Optional[List[str]] = None
# Example — continue after LGB/RF/XGB finished:
PROXY_EXPERIMENTS_TO_RUN = ["proxy_FASTAI"]

# When True and a proxy is in ``PROXY_EXPERIMENTS_TO_RUN`` (or all are run), skip training if
# ``<out_dir>/<run_name>/autogluon_*_LOSO/loso_model_accuracy_feature_summary.csv`` already exists.
SKIP_TRAINING_IF_LOSO_SUMMARY_EXISTS = True

# Suffix appended to proxy run name for the no-prune baseline directory.
NO_PRUNE_SUFFIX = "_no_prune"


# Shared kwargs for ``FeatureSelector.select_features`` / pruning (merged with proxy per run).
# Empty dict uses AutoGluon defaults; add e.g. ``k``: 2, ``force_prune``: True inside trainer path, etc.
BASE_FEATURE_PRUNE_KWARGS: Dict[str, Any] = {}


def fixed_hyperparameters_for_proxy(proxy_cls: Optional[Type[Any]]) -> Dict[str, Any]:
    """
    Single TabularPredictor model family per proxy run (same family as ``proxy_model_class``).

    ``proxy_model_class`` only selects the feature-pruning proxy; without this, ``fit`` would still
    train every family listed in ``FIXED_HYPERPARAMETERS_HPO``.
    """
    key = {
        None: "GBM",
        LGBModel: "GBM",
        XGBoostModel: "XGB",
        RFModel: "RF",
        TabularNeuralNetTorchModel: "NN_TORCH",
        NNFastAiTabularModel: "FASTAI",
        RealMLPModel: "REALMLP",
    }.get(proxy_cls)
    if key is None:
        raise ValueError(f"Unsupported proxy_model_class for single-family fit: {proxy_cls!r}")
    hp_all = tls.FIXED_HYPERPARAMETERS_HPO
    if key not in hp_all:
        raise ValueError(f"No FIXED_HYPERPARAMETERS_HPO entry for {key!r}")
    inner = hp_all[key]
    return {key: dict(inner) if isinstance(inner, dict) else inner}


def _feature_prune_kwargs_for_proxy(
    proxy_cls: Optional[Type[Any]],
    base: Dict[str, Any],
) -> Dict[str, Any]:
    out = dict(base)
    if proxy_cls is not None:
        out["proxy_model_class"] = proxy_cls
    return out


def find_latest_loso_save_dir(experiment_dir: Path) -> Path:
    """``run_loso_autogluon`` writes under ``experiment_dir/autogluon_<timestamp>_LOSO/``."""
    matches = list(experiment_dir.glob("autogluon_*_LOSO"))
    if not matches:
        raise FileNotFoundError(f"No autogluon_*_LOSO under {experiment_dir}")
    return max(matches, key=lambda p: p.stat().st_mtime)


def experiment_has_loso_summary(experiment_dir: Path) -> bool:
    try:
        sd = find_latest_loso_save_dir(experiment_dir)
        return (sd / "loso_model_accuracy_feature_summary.csv").is_file()
    except FileNotFoundError:
        return False


def _leaderboard_row_best_score_val(r: pd.DataFrame) -> pd.Series:
    """
    One row per (model, fold) when the leaderboard has duplicates: take ``score_val`` maximum.
    No fallback to test metrics.
    """
    if r.empty:
        raise ValueError("empty leaderboard slice")
    if "score_val" not in r.columns:
        raise ValueError("leaderboard slice missing score_val")
    s = pd.to_numeric(r["score_val"], errors="coerce")
    if not s.notna().any():
        raise ValueError("score_val has no finite values for leaderboard slice")
    return r.loc[s.idxmax()]


def _f1_class01_from_cm_row(row: pd.Series) -> Tuple[float, float]:
    """F1 class 0/1 from leaderboard CM columns; absent class -> NaN."""
    cm_cols = ("test_cm_tn", "test_cm_fp", "test_cm_fn", "test_cm_tp")
    try:
        tn = int(float(row[cm_cols[0]]))
        fp = int(float(row[cm_cols[1]]))
        fn = int(float(row[cm_cols[2]]))
        tp = int(float(row[cm_cols[3]]))
    except (TypeError, ValueError, KeyError):
        return float("nan"), float("nan")
    n = tn + fp + fn + tp
    if n == 0:
        return float("nan"), float("nan")
    y_true = [0] * (tn + fp) + [1] * (fn + tp)
    y_pred = [0] * tn + [1] * fp + [0] * fn + [1] * tp
    return binary_f1_per_class_or_nan(y_true, y_pred)


def summarize_models_accuracy_and_feature_counts(
    loso_save_dir: Path,
    *,
    prune_models_only: bool = False,
) -> pd.DataFrame:
    """
    One row per (model, fold): ``test_accuracy``, per-class F1, robust macro F1,
    confusion matrix counts, and feature count from ``features_per_model.json``.

    Per (model, fold), if multiple leaderboard rows exist, keeps the row with largest
    ``score_val`` (validation macro F1).

    Robust macro F1 = mean of per-class F1 only for classes present in that fold's
    ``y_true`` (single-class fold -> macro equals that class's F1, not ``(0 + F1)/2``).

    If ``prune_models_only=True`` (feature-prune experiment runs), keep only leaderboard
    rows whose model name ends with ``_Prune`` so no-prune HPO models are not mixed into
    the summary.
    """
    lb_path = loso_save_dir / "loso_fold_leaderboard_test.csv"
    if not lb_path.is_file():
        raise FileNotFoundError(lb_path)
    lb = pd.read_csv(lb_path)
    if prune_models_only:
        _m = lb["model"].astype(str)
        lb = lb[_m.str.endswith("_Prune")].copy()
        if lb.empty:
            print(
                f"[warn] prune_models_only: no *_Prune rows in {lb_path.name}; empty summary."
            )
            return pd.DataFrame()
    if "test_accuracy" not in lb.columns:
        print(f"[warn] no test_accuracy in {lb_path}; empty summary.")
        return pd.DataFrame()
    req = {"model", "fold_idx", "test_subject"}
    if not req.issubset(set(lb.columns)):
        print(f"[warn] leaderboard missing columns {req}; empty summary.")
        return pd.DataFrame()

    cm_cols = ("test_cm_tn", "test_cm_fp", "test_cm_fn", "test_cm_tp")
    has_cm = all(c in lb.columns for c in cm_cols)

    rows: List[Dict[str, Any]] = []
    for m in sorted(lb["model"].astype(str).unique()):
        sub = lb[lb["model"].astype(str) == m]
        for fid in sorted(sub["fold_idx"].unique()):
            r = sub[sub["fold_idx"] == fid]
            if r.empty:
                continue
            row0 = _leaderboard_row_best_score_val(r)
            acc = row0["test_accuracy"]
            ts = row0["test_subject"]

            acc_val = float("nan")
            if pd.notna(acc):
                try:
                    acc_val = float(acc)
                except (TypeError, ValueError):
                    pass

            f0, f1c, f1_macro_robust = float("nan"), float("nan"), float("nan")
            cm_tn, cm_fp, cm_fn, cm_tp = float("nan"), float("nan"), float("nan"), float("nan")
            if has_cm:
                f0, f1c = _f1_class01_from_cm_row(row0)
                finite = [v for v in (f0, f1c) if np.isfinite(v)]
                f1_macro_robust = float(np.mean(finite)) if finite else float("nan")
                try:
                    cm_tn = float(row0[cm_cols[0]])
                    cm_fp = float(row0[cm_cols[1]])
                    cm_fn = float(row0[cm_cols[2]])
                    cm_tp = float(row0[cm_cols[3]])
                except (TypeError, ValueError, KeyError):
                    pass

            n_features: Optional[int] = None
            fold_path = resolve_fold_subject_dir(loso_save_dir, ts)
            jpath = fold_path / "features_per_model.json"
            if jpath.is_file():
                with open(jpath, encoding="utf-8") as f:
                    fm = json.load(f)
                feats = fm.get(m)
                if feats is None:
                    feats = fm.get(str(m))
                if isinstance(feats, list):
                    n_features = len(feats)

            rows.append(
                {
                    "fold_idx": int(fid),
                    "test_subject": str(ts),
                    "model": m,
                    "test_accuracy": acc_val,
                    "f1_class0": f0,
                    "f1_class1": f1c,
                    "f1_macro_robust": f1_macro_robust,
                    "cm_tn": cm_tn,
                    "cm_fp": cm_fp,
                    "cm_fn": cm_fn,
                    "cm_tp": cm_tp,
                    "n_features": float(n_features) if n_features is not None else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def write_prune_only_leaderboard(experiment_dir: Path) -> Optional[Path]:
    """
    Read ``loso_fold_leaderboard_test.csv``, keep only ``_Prune`` suffix models,
    mark the best prune model per fold strictly by ``score_val``,
    and save as ``loso_fold_leaderboard_test_prune_only.csv``.
    """
    try:
        save_dir = find_latest_loso_save_dir(experiment_dir)
    except FileNotFoundError:
        return None
    lb_path = save_dir / "loso_fold_leaderboard_test.csv"
    if not lb_path.is_file():
        return None
    lb = pd.read_csv(lb_path)
    if "model" not in lb.columns or "fold_idx" not in lb.columns:
        return None

    prune_mask = lb["model"].astype(str).str.endswith("_Prune")
    prune_df = lb[prune_mask].copy()
    if prune_df.empty:
        print(f"  [info] no _Prune models in {lb_path.name}; skipping prune-only leaderboard.")
        return None

    prune_df["is_best_prune_in_fold"] = False
    for fid in prune_df["fold_idx"].unique():
        fold_mask = prune_df["fold_idx"] == fid
        sub = prune_df.loc[fold_mask]
        if "score_val" not in sub.columns:
            raise ValueError(
                f"Cannot choose prune best row for fold {fid}: missing score_val."
            )
        s = pd.to_numeric(sub["score_val"], errors="coerce")
        if not s.notna().any():
            raise ValueError(
                f"Cannot choose prune best row for fold {fid}: score_val has no finite values."
            )
        best_idx = s.idxmax()
        prune_df.loc[best_idx, "is_best_prune_in_fold"] = True

    out_name = "loso_fold_leaderboard_test_prune_only.csv"
    primary = save_dir / out_name
    prune_df.to_csv(primary, index=False)
    copy_path = experiment_dir / out_name
    prune_df.to_csv(copy_path, index=False)
    n_best = int(prune_df["is_best_prune_in_fold"].sum())
    print(
        f"  Wrote prune-only leaderboard ({len(prune_df)} rows, "
        f"{n_best} best-in-fold): {primary}"
    )
    return primary


def write_summary_for_experiment(
    experiment_dir: Path,
    *,
    prune_models_only: bool = False,
) -> Path:
    """
    Writes ``loso_model_accuracy_feature_summary.csv`` under the latest LOSO run and a copy under
    ``experiment_dir``. Returns path to the file inside the timestamped LOSO folder.

    For prune experiments (``prune_models_only=True``), only ``*_Prune`` leaderboard rows
    are summarized so no-prune models from the same run are excluded.
    """
    save_dir = find_latest_loso_save_dir(experiment_dir)
    df = summarize_models_accuracy_and_feature_counts(
        save_dir, prune_models_only=prune_models_only
    )
    out_name = "loso_model_accuracy_feature_summary.csv"
    primary = save_dir / out_name
    df.to_csv(primary, index=False)
    copy_path = experiment_dir / out_name
    df.to_csv(copy_path, index=False)
    print(f"  Wrote model summary ({len(df)} rows): {primary}")
    return primary


def main() -> None:
    output_root_parent: Path = (
        tls.PROJECT_ROOT
        / "outputs"
        / "FoG_dataset_outputs"
        / f"autogluon_loso_feature_prune_nval{N_VAL_SUBJECTS}_no_time_limit_v2"
    )
    # time_limit_per_fold: Optional[int] = 1200 # 600
    time_limit_per_fold: Optional[int] = None
    random_seed: int = 42
    oversample_train_minority: bool = True

    # True: train only the model family for this proxy (``fixed_hyperparameters_for_proxy``); False: full zeroshot+RF/XGB/REALMLP stack.
    use_fixed_hps: bool = True
    hyperparameter_tune_kwargs: Optional[Dict[str, Any]] = {
        "num_trials": 5,
        "scheduler": "local",
        "searcher": "random",
    }
    exclude_hyperparameter_families: List[str] = ["CAT", "XT"]

    setup_dir = tls.MULTI_WINDOW_FEATURES_ROOT / WINDOW_SETUP_ID
    if not setup_dir.is_dir():
        raise SystemExit(f"Missing window setup folder: {setup_dir}")

    csv_path = tls.find_turn_features_csv(setup_dir)
    raw_df = tls.load_multi_window_turn_features_csv(csv_path)
    meta_drop = ["participant", "session", "turn_id", "fof_score", "fof_group"]
    total_data, n_feats = tls.numeric_feature_frame(raw_df, tls.LABEL_BINARY, meta_drop)
    print(
        f"[{WINDOW_SETUP_ID}] {len(total_data)} rows, {n_feats} numeric features <- {csv_path.name}"
    )

    out_base = output_root_parent / WINDOW_SETUP_ID
    out_base.mkdir(parents=True, exist_ok=True)

    def _run_single_experiment(
        run_label: str,
        out_dir: Path,
        proxy_cls: Optional[Type[Any]],
        feature_prune_kw: Optional[Dict[str, Any]],
    ) -> None:
        """Train one LOSO experiment (no-prune baseline or prune) and write its summary."""
        run_training = (
            PROXY_EXPERIMENTS_TO_RUN is None
            or run_label.removesuffix(NO_PRUNE_SUFFIX) in PROXY_EXPERIMENTS_TO_RUN
        )
        if not run_training:
            print(
                f"\n========== {run_label} | skip training (not in PROXY_EXPERIMENTS_TO_RUN); "
                f"load summary from disk =========="
            )
            return
        proxy_desc = (
            proxy_cls.__name__
            if proxy_cls is not None
            else "default (AutoTrainer -> LGBModel filter)"
        )
        prune_tag = "WITH feature pruning" if feature_prune_kw else "NO feature pruning (baseline)"
        print(f"\n========== Experiment: {run_label} | {proxy_desc} | {prune_tag} ==========")
        if feature_prune_kw:
            print(f"feature_prune_kwargs keys: {list(feature_prune_kw.keys())}")

        out_dir.mkdir(parents=True, exist_ok=True)
        skip_due_to_existing = (
            SKIP_TRAINING_IF_LOSO_SUMMARY_EXISTS and experiment_has_loso_summary(out_dir)
        )
        if skip_due_to_existing:
            print(
                f"  [skip] {run_label}: LOSO summary already exists under {out_dir.name}; "
                "not re-running run_loso_autogluon."
            )
            return
        tls.run_loso_autogluon(
            total_data=total_data,
            label=tls.LABEL_BINARY,
            all_label_name=[],
            output_root_dir=str(out_dir),
            time_limit_per_fold=time_limit_per_fold,
            presets=tls.AUTOGLUON_FIT_PRESETS,
            random_seed=random_seed,
            setup_id=f"{WINDOW_SETUP_ID}_{run_label}",
            oversample_train_minority=oversample_train_minority,
            include_extra_models_rf_xgb_mlp=not use_fixed_hps,
            hyperparameter_base=tls.hyperparameter_base,
            hyperparameter_tune_kwargs=hyperparameter_tune_kwargs,
            exclude_hyperparameter_families=exclude_hyperparameter_families,
            fixed_hyperparameters=(
                fixed_hyperparameters_for_proxy(proxy_cls) if use_fixed_hps else None
            ),
            feature_prune_kwargs=feature_prune_kw,
            n_val_subjects=N_VAL_SUBJECTS,
        )
        try:
            write_summary_for_experiment(
                out_dir,
                prune_models_only=(feature_prune_kw is not None),
            )
        except Exception as e:
            print(f"  [warn] write_summary_for_experiment failed for {run_label}: {e!r}")

    for run_name, proxy_cls in PROXY_EXPERIMENTS:
        fp_kw = _feature_prune_kwargs_for_proxy(proxy_cls, BASE_FEATURE_PRUNE_KWARGS)
        out_dir = out_base / run_name
        no_prune_dir = out_base / f"{run_name}{NO_PRUNE_SUFFIX}"

        # --- No-prune baseline (same model family, same HPO, no feature pruning) ---
        _run_single_experiment(
            f"{run_name}{NO_PRUNE_SUFFIX}", no_prune_dir, proxy_cls, None,
        )

        # --- Prune experiment ---
        _run_single_experiment(run_name, out_dir, proxy_cls, fp_kw)

        # --- Prune-only leaderboard (only for the prune experiment) ---
        try:
            write_prune_only_leaderboard(out_dir)
        except Exception as e:
            print(f"  [warn] write_prune_only_leaderboard failed for {run_name}: {e!r}")

    print(f"\nDone. All runs under: {out_base}")


if __name__ == "__main__":
    main()
