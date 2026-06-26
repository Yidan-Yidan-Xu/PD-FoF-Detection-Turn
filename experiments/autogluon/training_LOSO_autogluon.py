import json
import os
import pprint
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix, classification_report
from sklearn.utils import resample

from utils.binary_classification_metrics import (
    binary_f1_macro_robust,
    binary_f1_per_class_or_nan,
)


G_TO_MS2 = 9.80665
# hyperparameter_base = "zeroshot"
hyperparameter_base = "default"

# TabularPredictor.fit ``presets`` when not using ``fixed_hyperparameters`` (then ``None`` — only listed families).
AUTOGLUON_FIT_PRESETS = "best_quality"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Must match ``WINDOW_SETUP_IDS`` in ``data analysis/FA_multi_window_turn_features.py``.
MULTI_WINDOW_SETUP_IDS: List[str] = [
    "current_only",
    "prev_and_current",
    "current_plus_2s_before",
    "current_plus_1s_before_after",
    "current_plus_40pct_before",
    "current_plus_20pct_before_after",
]

MULTI_WINDOW_FEATURES_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "FoG_dataset_outputs"
    / "analysis"
    / "multi_window_turn_features"
)

LABEL_BINARY = "FES-I 01"
FOF_CUTOFF = 23

# CSV column: paper-facing model family (after :func:`paper_model_type`).
COL_MODEL_TYPE = "model_type"

# Figures: bar / errorbar colors by paper ``model_type`` (unknown → gray); keep in sync with postprocess.
MODEL_TYPE_BAR_COLORS: Dict[str, str] = {
    "XGBoost": "paleturquoise",       # blue
    "LightGBM": "navajowhite",      # orange (vs blue)
    "CatBoost": "cornflowerblue",      # emerald
    "Random Forest": "tomato", # red
    "Extra Trees": "pink",   # pink
    "NNFastAI": "cornflowerblue",
    "NNTorch": "lightgreen",
    "RealMLP": "pink",
    "Ensemble": "silver",      # near-black
}

# TabularPredictor.fit: only these model families; ``{}`` = default search space per family.
# Use with ``presets=None`` at fit time and ``hyperparameter_tune_kwargs`` (e.g. random search).
FIXED_HYPERPARAMETERS_HPO: Dict[str, Any] = {
    "NN_TORCH": {},
    "GBM": {},
    "XGB": {},
    "FASTAI": {},
    "RF": {},
    "REALMLP": {},
}

# Raw class names in ``fit_summary_model_types.json`` -> names used in figures / tables.
MODEL_TYPE_RAW_TO_PAPER: Dict[str, str] = {
    "LGBModel": "LightGBM",
    "XGBoostModel": "XGBoost",
    "CatBoostModel": "CatBoost",
    "RFModel": "Random Forest",
    "XTModel": "Extra Trees",
    "NNFastAiTabularModel": "NNFastAI", 
    "TabularNeuralNetTorchModel": "NNTorch",
    "RealMLPModel": "RealMLP",
    "WeightedEnsembleModel": "Ensemble",
}


def paper_model_type(raw_type: str) -> str:
    """Map AutoGluon JSON model class string to paper label; unknown strings pass through."""
    r = str(raw_type).strip()
    return MODEL_TYPE_RAW_TO_PAPER.get(r, r)


def build_hyperparameters_with_extra_models(
    base_config_name: str = "zeroshot_2025_tabfm",
) -> Dict[str, Any]:
    """
    Start from an AutoGluon named hyperparameter portfolio (matches ``best_quality_v150`` →
    ``zeroshot_2025_12_18_cpu``) and ensure these are included:

    - **RF** — Random Forest (sklearn), from the ``default`` portfolio if missing.
    - **XGB** — XGBoost, from ``default`` if missing.
    - **NN_TORCH** — already present in the zeroshot CPU portfolio (PyTorch tabular MLP).
    - **REALMLP** — extra MLP family (``RealMLP``), one default config.

    **SVM:** AutoGluon Tabular in recent releases does not register a sklearn SVC/SVM model type,
    so it cannot be added via ``hyperparameters={'SVM': ...}`` like RF/XGB. Use sklearn
    ``SVC`` in a separate baseline script if you need a strict SVM benchmark.
    """
    from autogluon.tabular.configs.hyperparameter_configs import get_hyperparameter_config

    hps = get_hyperparameter_config(base_config_name)
    print(f'\n hps.keys()', hps.keys())
    defaults = get_hyperparameter_config("default")
    print('defaults.keys()', defaults.keys(),'\n')
    if "RF" not in hps:
        hps["RF"] = defaults["RF"]
    if "XGB" not in hps:
        hps["XGB"] = defaults["XGB"]
    if "REALMLP" not in hps:
        hps["REALMLP"] = [{}]
    
    print(f'\n hps.keys()', hps.keys())

    return hps


def apply_hyperparameter_exclusions(
    hps: Dict[str, Any],
    exclude_keys: List[str],
) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """
    Drop top-level keys from an AutoGluon ``hyperparameters`` dict (one key per model family).

    Returns ``(new_hps, removed_keys, exclude_keys_not_found)``.
    """
    if not exclude_keys:
        return dict(hps), [], []
    ex = set(exclude_keys)
    removed = sorted(k for k in hps if k in ex)
    absent = sorted(k for k in exclude_keys if k not in hps)
    new_hps = {k: v for k, v in hps.items() if k not in ex}
    return new_hps, removed, absent


def find_turn_features_csv(setup_dir: Path) -> Path:
    """Pick ``turn_features_<n>.csv`` with largest feature-count suffix if multiple exist."""
    files = sorted(setup_dir.glob("turn_features_*.csv"))
    if not files:
        raise FileNotFoundError(f"No turn_features_*.csv under {setup_dir}")

    def feat_count(p: Path) -> int:
        try:
            return int(p.stem.split("_")[-1])
        except ValueError:
            return -1

    return max(files, key=feat_count)


def load_multi_window_turn_features_csv(csv_path: Path) -> pd.DataFrame:
    """
    Load one setup CSV from ``FA_multi_window_turn_features`` pipeline.
    ACC is already m/s² in that pipeline — do not apply ``convert_acc_columns_to_ms2`` again.
    """
    df = pd.read_csv(csv_path)
    df = df.copy()
    df["subject_id"] = df["participant"].astype(str).str.strip().str.zfill(2)
    df["session_number"] = pd.to_numeric(df["session"], errors="coerce").astype("Int64")
    bad = df["session_number"].isna()
    if bad.any():
        df = df.loc[~bad].copy()
    df[LABEL_BINARY] = (pd.to_numeric(df["fof_score"], errors="coerce") >= FOF_CUTOFF).astype(int)
    df = df.reset_index(drop=True)
    return df


def numeric_feature_frame(df: pd.DataFrame, label: str, drop_cols: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """Keep only numeric feature columns (+ ids + label).

    ``±inf`` and non-numeric strings become NaN.  NaN values are **preserved** so that
    downstream per-fold preprocessing (``FeatureFillMapper``) can apply the correct
    fill strategy (0, sentinel, or training-set median) after scaling.
    """
    keep_meta = [c for c in ("subject_id", "session_number") if c in df.columns]
    feat_candidates = [c for c in df.columns if c not in drop_cols + [label] + keep_meta]
    numeric_cols: List[str] = []
    for c in feat_candidates:
        if pd.api.types.is_numeric_dtype(df[c]):
            numeric_cols.append(c)
    out = df[keep_meta + numeric_cols + [label]].copy()
    out = out.replace([np.inf, -np.inf], np.nan)
    for c in numeric_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out[label] = pd.to_numeric(out[label], errors="coerce").fillna(0).astype(int)
    return out, numeric_cols


# ---------------------------------------------------------------------------
# Feature-aware NaN filling (per-fold, after StandardScaler)
# ---------------------------------------------------------------------------

FEATURE_FILL_MAPPING_CSV = (
    MULTI_WINDOW_FEATURES_ROOT
    / "feature_fill_mapping.csv"
)


class FeatureFillMapper:
    """Load ``feature_fill_mapping.csv`` and apply per-feature NaN filling.

    Workflow (per LOSO fold):

    1.  ``fit_transform(train_df, feature_cols)`` —
        a) fill NaN with ``0`` for features mapped to non-negative constants
           (physical zeros participate in scaler mean/std);
        b) fit ``StandardScaler`` on the result (remaining NaN excluded via
           ``nanmean`` / ``nanstd``);
        c) scale all features;
        d) fill remaining NaN with ``-5`` (sentinel), scaled median, or
           ``0.0`` in scaled space (default).
    2.  ``transform(other_df, feature_cols)`` — same pre-fill, scale, and
        post-fill using the scaler and fill values from step 1.

    Fill rules from the CSV (``fill_value`` column):

    * ``0`` (or any non-negative constant) — **physical value in original
      space**: NaN is replaced with this constant **before** the scaler is
      fitted, so the zero participates in the mean/std calculation.
    * Negative constant (e.g. ``-5``) — **sentinel in scaled space**: NaN
      stays through scaling (excluded from mean/std via ``nanmean``/
      ``nanstd``), then filled directly as ``-5`` in scaled space.
    * ``TRAIN_MEDIAN`` — training-set column median (computed on raw values
      before scaling, then mapped through the scaler); NaN excluded from
      scaler fitting.
    * Features **not listed** in the CSV — filled with ``0.0`` in scaled
      space (equivalent to the training-set mean) after scaling.
    """

    _PREFILL = "prefill"   # fill before scaling (physical zero)
    _POSTFILL = "postfill"  # fill after scaling (sentinel / median / default)

    def __init__(self, mapping_csv: Optional[Path] = None) -> None:
        csv_path = mapping_csv or FEATURE_FILL_MAPPING_CSV
        self._raw_map: Dict[str, str] = {}
        if csv_path.is_file():
            mdf = pd.read_csv(csv_path)
            for _, row in mdf.iterrows():
                self._raw_map[str(row["feature"])] = str(row["fill_value"]).strip()
        self._scaler: Optional[Any] = None
        self._fill_values: Dict[str, float] = {}
        self._prefill_cols: Dict[str, float] = {}

    def _classify_rules(self, feature_cols: List[str]) -> None:
        """Separate features into pre-fill (before scaler) and post-fill (after scaler)."""
        self._prefill_cols = {}
        for col in feature_cols:
            rule = self._raw_map.get(col)
            if rule is None or rule == "TRAIN_MEDIAN":
                continue
            try:
                val = float(rule)
                if val >= 0:
                    self._prefill_cols[col] = val
            except ValueError:
                pass

    # ---- public API --------------------------------------------------------

    def fit_transform(
        self, df: pd.DataFrame, feature_cols: List[str]
    ) -> pd.DataFrame:
        from sklearn.preprocessing import StandardScaler

        self._classify_rules(feature_cols)
        out = df.copy()
        X_raw = out[feature_cols].to_numpy(dtype=np.float64)
        X_raw = np.where(np.isinf(X_raw), np.nan, X_raw)

        col_index = {c: i for i, c in enumerate(feature_cols)}
        for col, val in self._prefill_cols.items():
            if col in col_index:
                idx = col_index[col]
                mask = np.isnan(X_raw[:, idx])
                X_raw[mask, idx] = val

        scaler = StandardScaler()
        col_means = np.nanmean(X_raw, axis=0)
        col_stds = np.nanstd(X_raw, axis=0, ddof=0)
        col_stds[col_stds == 0] = 1.0
        scaler.mean_ = col_means
        scaler.scale_ = col_stds
        scaler.var_ = col_stds ** 2
        scaler.n_features_in_ = len(feature_cols)
        scaler.n_samples_seen_ = np.sum(~np.isnan(X_raw), axis=0)
        self._scaler = scaler

        X_scaled = (X_raw - scaler.mean_) / scaler.scale_

        raw_train_medians = np.nanmedian(X_raw, axis=0)
        scaled_train_medians = (raw_train_medians - scaler.mean_) / scaler.scale_

        self._fill_values = {}
        for i, col in enumerate(feature_cols):
            rule = self._raw_map.get(col)
            if col in self._prefill_cols:
                continue
            if rule == "TRAIN_MEDIAN":
                self._fill_values[col] = float(scaled_train_medians[i])
            elif rule is not None:
                try:
                    raw_const = float(rule)
                    if raw_const < 0:
                        self._fill_values[col] = raw_const
                except ValueError:
                    pass
            else:
                self._fill_values[col] = 0.0

        for i, col in enumerate(feature_cols):
            if col in self._prefill_cols:
                continue
            vals = X_scaled[:, i]
            mask = np.isnan(vals)
            if mask.any():
                vals[mask] = self._fill_values.get(col, 0.0)
            X_scaled[:, i] = vals

        for i, col in enumerate(feature_cols):
            out[col] = X_scaled[:, i]

        return out

    def transform(
        self, df: pd.DataFrame, feature_cols: List[str]
    ) -> pd.DataFrame:
        if self._scaler is None:
            raise RuntimeError("Call fit_transform before transform.")
        out = df.copy()
        X_raw = out[feature_cols].to_numpy(dtype=np.float64)
        X_raw = np.where(np.isinf(X_raw), np.nan, X_raw)

        col_index = {c: i for i, c in enumerate(feature_cols)}
        for col, val in self._prefill_cols.items():
            if col in col_index:
                idx = col_index[col]
                mask = np.isnan(X_raw[:, idx])
                X_raw[mask, idx] = val

        X_scaled = (X_raw - self._scaler.mean_) / self._scaler.scale_

        for i, col in enumerate(feature_cols):
            if col in self._prefill_cols:
                continue
            vals = X_scaled[:, i]
            mask = np.isnan(vals)
            if mask.any():
                vals[mask] = self._fill_values.get(col, 0.0)
            X_scaled[:, i] = vals

        for i, col in enumerate(feature_cols):
            out[col] = X_scaled[:, i]

        return out


def load_model_types_json(path: str) -> Dict[str, str]:
    """Maps AutoGluon model name -> class type (same as ``fit_summary_model_types.json`` values)."""
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items()}


def model_type_for_name(model_name: str, type_map: Dict[str, str]) -> str:
    if model_name in type_map:
        return type_map[model_name]
    best_k, best_v = None, None
    best_len = -1
    for k, v in type_map.items():
        if model_name.startswith(k) and len(k) > best_len:
            best_k, best_v, best_len = k, v, len(k)
    if best_v is not None:
        return best_v
    return "unknown"


def _fold_x_axis_label(test_subject_val) -> str:
    """Tick text: only the subject id as a plain number (e.g. ``01`` → ``1``), no ``F``/parens."""
    s = str(test_subject_val).strip()
    if s.isdigit():
        return str(int(s))
    return s


def plot_leaderboard_f1_scatter_by_fold(
    leaderboard_df: pd.DataFrame,
    out_png: str,
    score_col: str = "score_val",
) -> None:
    """
    Grouped bar chart: per LOSO fold, one bar per model type
    (best row per type selected by ``score_col``).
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

    FS_TICK = 120
    FS_LEGEND = 100
    FS_AXIS = 120

    x = np.arange(n_folds, dtype=float)
    width = 0.8 / max(n_types, 1)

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
    ax.set_ylabel("Test F1 macro", fontsize=FS_AXIS)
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
    score_col: str = "score_val",
) -> None:
    """
    Per model type: mean F1 across folds ± sample std
    (after best-per-fold-per-type selected by ``score_col``).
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
    ax.set_ylabel("Test F1 macro (mean ± std across folds)", fontsize=FS_AXIS)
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


def create_timestamped_folder(root_dir: str, suffix: str) -> str:
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(root_dir, f"autogluon_{current_time}_{suffix}")
    os.makedirs(save_dir, exist_ok=True)
    return save_dir


def convert_acc_columns_to_ms2(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Convert acceleration-like feature columns from g to m/s^2.
    We use column name matching to capture both raw and derived ACC/ax/ay/az features.
    """
    converted_df = df.copy()
    acc_like_keywords = ["acc", "ax", "ay", "az"]
    acc_cols = [
        c for c in columns
        if any(keyword in c.lower() for keyword in acc_like_keywords)
    ]
    for c in acc_cols:
        converted_df[c] = converted_df[c].astype(float) * G_TO_MS2
    print(f"Converted {len(acc_cols)} acceleration-like columns to m/s^2.")
    return converted_df


def save_autogluon_fit_summary(predictor: TabularPredictor, out_dir: str) -> None:
    """
    Save TabularPredictor.fit_summary() output: human-readable text + per-key CSV/txt/JSON.
    """
    os.makedirs(out_dir, exist_ok=True)
    txt_path = os.path.join(out_dir, "fit_summary.txt")
    try:
        summary = predictor.fit_summary(verbosity=2, show_plot=False)
    except Exception as e:
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"fit_summary() failed: {e!r}\n")
        return

    if summary is None:
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("fit_summary() returned None.\n")
        return

    if isinstance(summary, dict):
        summary_for_print = {}
        for _k, _v in summary.items():
            if isinstance(_v, pd.DataFrame):
                summary_for_print[_k] = f"<DataFrame shape={_v.shape} - also saved as CSV>"
            elif isinstance(_v, (list, tuple)) and _v and isinstance(_v[0], pd.DataFrame):
                summary_for_print[_k] = [
                    f"<DataFrame shape={d.shape}>" if isinstance(d, pd.DataFrame) else d for d in _v
                ]
            else:
                summary_for_print[_k] = _v
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(pprint.pformat(summary_for_print, width=120))
            f.write("\n")
        for key, val in summary.items():
            safe_key = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(key))
            if isinstance(val, pd.DataFrame):
                val.to_csv(os.path.join(out_dir, f"fit_summary_{safe_key}.csv"), index=False)
            elif isinstance(val, (list, tuple)) and len(val) > 0 and isinstance(val[0], pd.DataFrame):
                for i, df in enumerate(val):
                    if isinstance(df, pd.DataFrame):
                        df.to_csv(os.path.join(out_dir, f"fit_summary_{safe_key}_{i}.csv"), index=False)
            else:
                sub_path = os.path.join(out_dir, f"fit_summary_{safe_key}.json")
                try:
                    json.dumps(val, default=str)
                    with open(sub_path, "w", encoding="utf-8") as f:
                        json.dump(val, f, indent=2, default=str)
                except (TypeError, ValueError):
                    with open(
                        os.path.join(out_dir, f"fit_summary_{safe_key}.txt"),
                        "w",
                        encoding="utf-8",
                    ) as f:
                        f.write(str(val))
    else:
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(str(summary))


def compute_fold_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Metrics for binary labels {0, 1}.

    f1_macro: mean of per-class F1 **only over classes present in y_true** (see
              ``utils.binary_classification_metrics.binary_f1_macro_robust``).
    f1_class0 / f1_class1: NaN if that class has no support in y_true (not 0).

    Confusion matrix (sklearn, rows=true, cols=pred, labels=[0,1]):
        [[TN, FP],
         [FN, TP]]
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # Always 2x2 for binary with fixed labels
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    cm_str = (
        f"[[TN={tn}, FP={fp}], [FN={fn}, TP={tp}]]  "
        f"(rows=true 0/1, cols=pred 0/1)"
    )
    f1_c0, f1_c1 = binary_f1_per_class_or_nan(y_true, y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "recall_class1": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_macro": binary_f1_macro_robust(y_true, y_pred),
        "f1_class0": f1_c0,
        "f1_class1": f1_c1,
        "cm_tn": tn,
        "cm_fp": fp,
        "cm_fn": fn,
        "cm_tp": tp,
        "confusion_matrix_str": cm_str,
    }


WEIGHTED_ENSEMBLE_MODEL_NAME = "WeightedEnsemble_L2"


def enrich_leaderboard_test_per_model(
    predictor: TabularPredictor,
    fold_lb: pd.DataFrame,
    test_x: pd.DataFrame,
    test_y: np.ndarray,
    best_model: str,
) -> pd.DataFrame:
    """
    Add columns to the per-fold test leaderboard:

    - ``weighted_ensemble_l2_weights_json``: JSON of ``WeightedEnsemble_L2`` ``.weights``, only on the
      row whose ``model`` is ``WeightedEnsemble_L2``; other rows empty string.
    - ``test_accuracy``, ``test_f1_class0``, ``test_f1_class1``, ``test_f1_macro_robust``,
      ``test_confusion_matrix_str``, ``test_cm_tn/fp/fn/tp``: metrics on the fold test set
      for predictions from each model.
    - ``is_best_model``: whether this row matches the fold-selected best model
      (selected by max ``score_val`` with fallback).
    """
    out = fold_lb.copy()
    weights_json = ""
    # try:
    ens = predictor._trainer.load_model(WEIGHTED_ENSEMBLE_MODEL_NAME)
    info = ens.get_info()
    weights_obj = None
    children_info = info.get("children_info", {})
    for child_name, child_info in children_info.items():
        if "model_weights" in child_info:
            weights_obj = child_info["model_weights"]
            break
    weights_obj = {k: float(v) for k, v in weights_obj.items()}
    print('weights_obj', weights_obj)
    if weights_obj is not None:
        if isinstance(weights_obj, dict):
            weights_json = json.dumps(weights_obj, default=str, sort_keys=True)
        else:
            weights_json = json.dumps(str(weights_obj), default=str)
    # except Exception:
    #     pass

    out["weighted_ensemble_l2_weights_json"] = ""
    if weights_json:
        ens_mask = out["model"].astype(str) == WEIGHTED_ENSEMBLE_MODEL_NAME
        if ens_mask.any():
            out.loc[ens_mask, "weighted_ensemble_l2_weights_json"] = weights_json

    acc: List[float] = []
    f1_c0_l: List[float] = []
    f1_c1_l: List[float] = []
    f1_macro_l: List[float] = []
    cm_str: List[str] = []
    tn_l: List[Any] = []
    fp_l: List[Any] = []
    fn_l: List[Any] = []
    tp_l: List[Any] = []
    for m in out["model"].astype(str):
        try:
            yp = predictor.predict(test_x, model=m).to_numpy()
            met = compute_fold_metrics(test_y, yp)
            acc.append(float(met["accuracy"]))
            f1_c0_l.append(float(met["f1_class0"]))
            f1_c1_l.append(float(met["f1_class1"]))
            f1_macro_l.append(float(met["f1_macro"]))
            cm_str.append(str(met["confusion_matrix_str"]))
            tn_l.append(met["cm_tn"])
            fp_l.append(met["cm_fp"])
            fn_l.append(met["cm_fn"])
            tp_l.append(met["cm_tp"])
        except Exception:
            acc.append(float("nan"))
            f1_c0_l.append(float("nan"))
            f1_c1_l.append(float("nan"))
            f1_macro_l.append(float("nan"))
            cm_str.append("")
            tn_l.append(np.nan)
            fp_l.append(np.nan)
            fn_l.append(np.nan)
            tp_l.append(np.nan)

    out["test_accuracy"] = acc
    out["test_f1_class0"] = f1_c0_l
    out["test_f1_class1"] = f1_c1_l
    out["test_f1_macro_robust"] = f1_macro_l
    out["test_confusion_matrix_str"] = cm_str
    out["test_cm_tn"] = tn_l
    out["test_cm_fp"] = fp_l
    out["test_cm_fn"] = fn_l
    out["test_cm_tp"] = tp_l
    out["is_best_model"] = out["model"].astype(str) == str(best_model)
    return out


def select_best_model_by_val_macro_f1(
    fold_lb: pd.DataFrame,
    predictor: TabularPredictor,
) -> str:
    """
    Select fold best model strictly by validation macro-F1 (``score_val``) from leaderboard.
    No fallback to test metrics or predictor defaults.
    """
    if fold_lb.empty:
        raise RuntimeError("Cannot select best model: empty leaderboard.")
    if "score_val" not in fold_lb.columns:
        raise RuntimeError("Cannot select best model: leaderboard missing score_val.")
    s = pd.to_numeric(fold_lb["score_val"], errors="coerce")
    if not s.notna().any():
        raise RuntimeError("Cannot select best model: score_val has no finite values.")
    return str(fold_lb.loc[s.idxmax(), "model"])


def fof_class_counts(y: pd.Series) -> Tuple[int, int, int]:
    """
    Binary label: 0 = Low FoF, 1 = High FoF.
    Returns (n_total, n_low_fof, n_high_fof).
    """
    y = pd.to_numeric(y, errors="coerce")
    n = int(y.notna().sum())
    n_low = int((y == 0).sum())
    n_high = int((y == 1).sum())
    return n, n_low, n_high


def print_split_fof_stats(split_name: str, y: pd.Series) -> None:
    n, n_low, n_high = fof_class_counts(y)
    print(
        f"  [{split_name}] n={n} | Low FoF (label=0): {n_low} | High FoF (label=1): {n_high}"
    )


def random_oversample_train_minority(
    train_xy: pd.DataFrame, label: str, random_state: int
) -> pd.DataFrame:
    """
    Duplicate samples from the minority class with replacement until counts match the majority class.
    """
    if train_xy.empty or label not in train_xy.columns:
        return train_xy
    vc = train_xy[label].value_counts()
    if len(vc) < 2:
        print("  [oversample] skipped: training set has only one class.")
        return train_xy
    if len(vc) >= 2 and vc.min() == vc.max():
        print("  [oversample] skipped: classes already balanced in train.")
        return train_xy
    maj_val = int(vc.idxmax())
    min_val = int(vc.idxmin())
    n_maj = int(vc.max())
    df_maj = train_xy[train_xy[label] == maj_val]
    df_min = train_xy[train_xy[label] == min_val]
    df_min_up = resample(
        df_min,
        replace=True,
        n_samples=n_maj,
        random_state=random_state,
    )
    out = pd.concat([df_maj, df_min_up], axis=0)
    out = out.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return out


def run_loso_autogluon(
    total_data: pd.DataFrame,
    label: str,
    all_label_name: List[str],
    output_root_dir: str,
    time_limit_per_fold: Optional[int] = 7200,
    presets: str = AUTOGLUON_FIT_PRESETS,
    random_seed: int = 42,
    *,
    include_extra_models_rf_xgb_mlp: bool = True,
    hyperparameter_base: str = "zeroshot",
    setup_id: Optional[str] = None,
    oversample_train_minority: bool = False,
    hyperparameter_tune_kwargs: Optional[Dict[str, Any]] = None,
    exclude_hyperparameter_families: Optional[List[str]] = None,
    fixed_hyperparameters: Optional[Dict[str, Any]] = None,
    feature_prune_kwargs: Optional[Dict[str, Any]] = None,
    n_val_subjects: int = 1,
) -> None:
    subjects = sorted(total_data["subject_id"].unique())
    np.random.seed(random_seed)

    save_dir = create_timestamped_folder(output_root_dir, "LOSO")
    print(f"Results will be saved to: {save_dir}")

    fit_hyperparameters: Optional[Dict[str, Any]] = None
    if fixed_hyperparameters is not None:
        fit_hyperparameters = dict(fixed_hyperparameters)
        print(
            "Using fixed hyperparameters (fit presets=None; only listed families): "
            f"{sorted(fit_hyperparameters.keys())!r}"
        )
    elif include_extra_models_rf_xgb_mlp:
        fit_hyperparameters = build_hyperparameters_with_extra_models(hyperparameter_base)
        print(
            "Using merged hyperparameters: preset portfolio "
            f"{hyperparameter_base!r} + RF, XGB (from default), REALMLP. "
            "NN_TORCH (MLP) is already in the zeroshot portfolio. "
            "SVM is not available as a built-in AutoGluon tabular model in this stack."
        )
    # print('fit_hyperparameters.keys() before exclusions\n', fit_hyperparameters.keys)
    if fit_hyperparameters is not None and exclude_hyperparameter_families:
        fit_hyperparameters, removed, absent = apply_hyperparameter_exclusions(
            fit_hyperparameters, list(exclude_hyperparameter_families)
        )
        print('fit_hyperparameters.keys() after exclusions\n', fit_hyperparameters.keys())
        # exit()
        print(
            f"Excluded hyperparameter families (not trained): {sorted(exclude_hyperparameter_families)!r}"
        )
        print(f"  Removed keys: {removed}")
        if absent:
            print(f"  [warn] these exclude names were not in hyperparameters (ignored): {absent}")
        if not fit_hyperparameters:
            raise ValueError(
                "hyperparameters is empty after exclusions; shorten exclude_hyperparameter_families."
            )
    if hyperparameter_tune_kwargs is not None:
        print(f"Hyperparameter tuning (per fold): {hyperparameter_tune_kwargs}")
    if feature_prune_kwargs is not None:
        print(f"Feature pruning (per fold): {feature_prune_kwargs}")

    # use presets=None so only ``hyperparameters`` runs.
    fit_presets: Optional[str] = None if fixed_hyperparameters is not None else presets

    drop_cols = ["subject_id", "session_number"] + all_label_name
    feature_cols = [c for c in total_data.columns if c not in (drop_cols + [label])]

    fold_metric_rows = []
    leaderboard_test_rows = []
    all_test_labels = []
    all_test_preds = []

    for fold_idx, test_subject in enumerate(subjects, start=1):
        print(f"\n[{fold_idx}/{len(subjects)}] LOSO fold, test subject: {test_subject}")

        # test = one subject; val = ``n_val_subjects`` random subjects from the rest; train = others
        train_val_df = total_data[total_data["subject_id"] != test_subject].copy()
        test_df = total_data[total_data["subject_id"] == test_subject].copy()

        pool = np.array(sorted(train_val_df["subject_id"].unique(), key=lambda x: str(x)))
        k = min(int(n_val_subjects), len(pool))
        if k < 1:
            raise ValueError("No subjects left for validation after holding out test subject.")
        if k < int(n_val_subjects):
            print(
                f"  [warn] only {len(pool)} subject(s) available for val; using {k} (requested {n_val_subjects})."
            )
        rng = np.random.RandomState(int(random_seed) + fold_idx * 10007)
        val_subjects = sorted(rng.choice(pool, size=k, replace=False).tolist(), key=str)
        print(f"  Randomly chosen {len(val_subjects)} subject(s) as validation: {val_subjects}")

        val_mask = train_val_df["subject_id"].isin(val_subjects)
        train_df = train_val_df[~val_mask].copy()
        val_df = train_val_df[val_mask].copy()
        val_subject = "|".join(str(s) for s in val_subjects)

        # AutoGluon requires unique row indices on train_data / tuning_data (and test for leaderboard).
        train_xy = train_df[feature_cols + [label]].copy().reset_index(drop=True)
        val_xy = val_df[feature_cols + [label]].copy().reset_index(drop=True)
        test_xy = test_df[feature_cols + [label]].copy().reset_index(drop=True)

        filler = FeatureFillMapper()
        train_xy = filler.fit_transform(train_xy, feature_cols)
        val_xy = filler.transform(val_xy, feature_cols)
        test_xy = filler.transform(test_xy, feature_cols)

        test_x = test_xy[feature_cols].copy()
        test_y = test_xy[label].to_numpy()

        print(
            f"  split sizes: train={len(train_xy)}, val={len(val_xy)}, test={len(test_xy)} "
            f"(sum={len(train_xy) + len(val_xy) + len(test_xy)})"
        )
        print(
            f"  AutoGluon fit: time_limit={time_limit_per_fold!r} s "
            f"({'no global limit' if time_limit_per_fold is None else 'wall-clock budget per fold'})"
        )
        print_split_fof_stats("train (before oversample)", train_xy[label])
        print_split_fof_stats("val", val_xy[label])
        print_split_fof_stats("test", test_xy[label])

        if oversample_train_minority:
            rs = int(random_seed) + int(fold_idx) * 17
            train_xy = random_oversample_train_minority(train_xy, label, random_state=rs)
            print_split_fof_stats("train (after oversample)", train_xy[label])

        fold_model_dir = os.path.join(save_dir, f"fold_subject_{test_subject}")
        predictor = TabularPredictor(
            label=label,
            problem_type="binary",
            eval_metric="f1_macro",
            path=fold_model_dir,
        )

        fit_kw: Dict[str, Any] = dict(
            train_data=train_xy,
            tuning_data=val_xy,
            time_limit=time_limit_per_fold,
            num_bag_folds=0,
            num_bag_sets=1,
            num_stack_levels=0,
            fit_weighted_ensemble=True,
            presets=fit_presets,
        )
        if fit_hyperparameters is not None:
            fit_kw["hyperparameters"] = fit_hyperparameters
        if hyperparameter_tune_kwargs is not None:
            fit_kw["hyperparameter_tune_kwargs"] = hyperparameter_tune_kwargs
        if feature_prune_kwargs is not None:
            fit_kw["feature_prune_kwargs"] = feature_prune_kwargs
        predictor.fit(**fit_kw)
        print(f"  fitted {len(predictor.model_names())} models: {predictor.model_names()}")
        if feature_prune_kwargs is not None:
            try:
                pruned = list(predictor.feature_metadata.get_features())
                n_pruned = len(pruned)
                fn_prune = os.path.join(
                    fold_model_dir, f"features_after_prune_{n_pruned}.csv"
                )
                pd.DataFrame({"feature": pruned}).to_csv(fn_prune, index=False)
                print(f"  saved {n_pruned} features after prune -> {os.path.basename(fn_prune)}")
            except Exception as e:
                print(f"  [warn] could not save features_after_prune_<n>.csv: {e!r}")
            try:
                per_model: Dict[str, List[str]] = {}
                for mname in predictor.model_names():
                    try:
                        mobj = predictor._trainer.load_model(mname)
                        feats = getattr(mobj, "features", None)
                        if not feats:
                            continue
                        per_model[str(mname)] = list(feats)
                    except Exception as em:
                        print(f"  [warn] could not load features for model {mname}: {em!r}")
                if per_model:
                    with open(
                        os.path.join(fold_model_dir, "features_per_model.json"),
                        "w",
                        encoding="utf-8",
                    ) as jf:
                        json.dump(per_model, jf, indent=2, ensure_ascii=False)
                    union_feats = sorted(
                        set().union(*(set(v) for v in per_model.values()))
                    )
                    wide_data: Dict[str, List[Any]] = {}
                    for mname, feats in per_model.items():
                        fset = {str(x) for x in feats}
                        wide_data[mname] = [
                            1 if str(f) in fset else "" for f in union_feats
                        ]
                    wide_df = pd.DataFrame(wide_data, index=[str(f) for f in union_feats])
                    wide_df.index.name = "feature"
                    wide_df.to_csv(
                        os.path.join(fold_model_dir, "features_per_model_long.csv"),
                        encoding="utf-8",
                    )
                    print(
                        f"  saved features_per_model.json (+ features_per_model_long.csv) "
                        f"for {len(per_model)} models"
                    )
            except Exception as e:
                print(f"  [warn] per-model feature export failed: {e!r}")

        # Fit summary (saved under each fold's predictor path)
        save_autogluon_fit_summary(predictor, os.path.join(fold_model_dir, "fit_summary_export"))

        type_json = os.path.join(fold_model_dir, "fit_summary_export", "fit_summary_model_types.json")
        type_map = load_model_types_json(type_json)

        # Leaderboard on held-out test set (also contains score_val from tuning split).
        fold_lb_test = predictor.leaderboard(
            data=test_xy,
            silent=True,
        ).copy()
        best_model = select_best_model_by_val_macro_f1(fold_lb_test, predictor)
        y_pred = predictor.predict(test_x, model=str(best_model)).to_numpy()
        fold_metrics = compute_fold_metrics(test_y, y_pred)
        best_model_type = paper_model_type(model_type_for_name(str(best_model), type_map))

        # Feature importance for the fold's best model, evaluated on the fold test set.
        try:
            fi_df = predictor.feature_importance(
                data=test_xy,
                model=best_model,
                silent=True,
            ).reset_index().rename(columns={"index": "feature"})
            fi_path = os.path.join(fold_model_dir, "feature_importance_best_model_test.csv")
            fi_df.to_csv(fi_path, index=False)
        except Exception as e:
            fi_path = os.path.join(fold_model_dir, "feature_importance_best_model_test_error.txt")
            with open(fi_path, "w", encoding="utf-8") as f:
                f.write(f"feature_importance failed for model {best_model}: {e!r}\n")

        fold_row = {
            "fold_idx": fold_idx,
            "test_subject": test_subject,
            "val_subject": val_subject,
            "n_train": len(train_xy),
            "n_val": len(val_xy),
            "n_test": len(test_x),
            "best_model": best_model,
            "best_model_selection_metric": "score_val",
            COL_MODEL_TYPE: best_model_type,
            **fold_metrics,
        }
        if setup_id is not None:
            fold_row["window_setup_id"] = setup_id
        fold_metric_rows.append(fold_row)

        # Leaderboard: all models evaluated on held-out test set (this fold's test subject)
        fold_lb_test["fold_idx"] = fold_idx
        fold_lb_test["test_subject"] = test_subject
        fold_lb_test["val_subject"] = val_subject
        fold_lb_test[COL_MODEL_TYPE] = fold_lb_test["model"].map(
            lambda m: paper_model_type(model_type_for_name(str(m), type_map))
        )
        if setup_id is not None:
            fold_lb_test["window_setup_id"] = setup_id
        fold_lb_test = enrich_leaderboard_test_per_model(
            predictor,
            fold_lb_test,
            test_x,
            test_y,
            str(best_model),
        )
        leaderboard_test_rows.append(fold_lb_test)

        all_test_labels.extend(test_y.tolist())
        all_test_preds.extend(y_pred.tolist())

        print(
            f"Fold {fold_idx} subject {test_subject} | "
            f"acc={fold_metrics['accuracy']:.4f}, "
            f"f1_macro={fold_metrics['f1_macro']:.4f}, "
            f"CM TN,FP,FN,TP="
            f"{fold_metrics['cm_tn']},{fold_metrics['cm_fp']},"
            f"{fold_metrics['cm_fn']},{fold_metrics['cm_tp']} | "
            f"best_model(val_macro_f1)={best_model} | "
            f"feature_importance_saved={fi_path}"
        )

    fold_metrics_df = pd.DataFrame(fold_metric_rows)
    fold_metrics_path = os.path.join(save_dir, "loso_fold_best_model_metrics.csv")
    fold_metrics_df.to_csv(fold_metrics_path, index=False)

    leaderboard_test_df = pd.concat(leaderboard_test_rows, axis=0, ignore_index=True)
    leaderboard_test_path = os.path.join(save_dir, "loso_fold_leaderboard_test.csv")
    leaderboard_test_df.to_csv(leaderboard_test_path, index=False)

    scatter_png = os.path.join(save_dir, "loso_leaderboard_f1_macro_scatter_by_fold.png")
    plot_leaderboard_f1_scatter_by_fold(leaderboard_test_df, scatter_png, score_col="score_val")

    type_errorbar_png = os.path.join(save_dir, "loso_leaderboard_f1_macro_errorbar_by_model_type.png")
    plot_f1_macro_errorbar_by_model_type(leaderboard_test_df, type_errorbar_png, score_col="score_val")

    all_test_labels_np = np.array(all_test_labels)
    all_test_preds_np = np.array(all_test_preds)
    overall_metrics = compute_fold_metrics(all_test_labels_np, all_test_preds_np)
    conf_mat = confusion_matrix(all_test_labels_np, all_test_preds_np, labels=[0, 1])
    report = classification_report(all_test_labels_np, all_test_preds_np, zero_division=0)

    overall_rows: Dict[str, Any] = {
        "num_subject_folds": len(subjects),
        "num_test_samples_total": len(all_test_labels),
        "accuracy": overall_metrics["accuracy"],
        "recall_class1": overall_metrics["recall_class1"],
        "f1_macro": overall_metrics["f1_macro"],
        "f1_class0": overall_metrics["f1_class0"],
        "f1_class1": overall_metrics["f1_class1"],
        "cm_tn": overall_metrics["cm_tn"],
        "cm_fp": overall_metrics["cm_fp"],
        "cm_fn": overall_metrics["cm_fn"],
        "cm_tp": overall_metrics["cm_tp"],
        "confusion_matrix_str": overall_metrics["confusion_matrix_str"],
        "mean_fold_accuracy": fold_metrics_df["accuracy"].mean(),
        "std_fold_accuracy": fold_metrics_df["accuracy"].std(),
        "mean_fold_f1_macro": fold_metrics_df["f1_macro"].mean(),
        "std_fold_f1_macro": fold_metrics_df["f1_macro"].std(),
    }
    if setup_id is not None:
        overall_rows["window_setup_id"] = setup_id
    pd.DataFrame([overall_rows]).to_csv(os.path.join(save_dir, "loso_overall_metrics.csv"), index=False)

    with open(os.path.join(save_dir, "loso_confusion_matrix.txt"), "w", encoding="utf-8") as f:
        f.write("Confusion Matrix:\n")
        f.write(np.array2string(conf_mat))
        f.write("\n\nClassification Report:\n")
        f.write(report)

    print("\n===== LOSO AutoGluon finished =====")
    print(f"Fold metrics saved: {fold_metrics_path}")
    print(f"Test-set leaderboard (all models) saved: {leaderboard_test_path}")
    print(f"Leaderboard F1 by fold (grouped bars): {scatter_png}")
    print(f"Leaderboard F1 errorbar by model type (mean±std): {type_errorbar_png}")
    print(f"Per-fold fit summaries: <save_dir>/fold_subject_*/fit_summary_export/")
    print(f"Overall metrics saved: {os.path.join(save_dir, 'loso_overall_metrics.csv')}")
    print(f"Confusion/report saved: {os.path.join(save_dir, 'loso_confusion_matrix.txt')}")


if __name__ == "__main__":
    # If True: randomly oversample the minority class in the training split until class counts match.
    OVERSAMPLE_TRAIN_MINORITY = True

    # Random HPO: 5 trials per model family search (with FIXED_HYPERPARAMETERS_HPO + presets=None at fit).
    HYPERPARAMETER_TUNE_KWARGS: Optional[Dict[str, Any]] = {
        "num_trials": 5,
        "scheduler": "local",
        "searcher": "random",
    }

    # Wall-clock seconds per fold for TabularPredictor.fit (None = no limit; can be very slow).
    TIME_LIMIT_PER_FOLD: Optional[int] = 600

    # True: use FIXED_HYPERPARAMETERS_HPO + hyperparameter_tune_kwargs; False: merged portfolio from hyperparameter_base.
    USE_FIXED_HYPERPARAMETERS_HPO = True

    # True: one ``{}`` per model family (fast coverage of all types). False: use zeroshot + merge.
    ONE_CONFIG_PER_MODEL_FAMILY = False

    # Only used when USE_FIXED_HYPERPARAMETERS_HPO is False: keys removed from merged hyperparameters.
    EXCLUDE_HYPERPARAMETER_FAMILIES: List[str] = ["CAT", "XT"]

    # One LOSO run per window setup using feature CSVs from feature_extraction/FA_multi_window_turn_features.py
    output_base = PROJECT_ROOT / "outputs" / "FoG_dataset_outputs" / "autogluon_loso_multi_window"
    output_base.mkdir(parents=True, exist_ok=True)

    for setup_id in MULTI_WINDOW_SETUP_IDS:
        setup_dir = MULTI_WINDOW_FEATURES_ROOT / setup_id
        if not setup_dir.is_dir():
            print(f"[skip] setup folder missing: {setup_dir}")
            continue
        try:
            csv_path = find_turn_features_csv(setup_dir)
        except FileNotFoundError as e:
            print(f"[skip] {setup_id}: {e}")
            continue

        raw_df = load_multi_window_turn_features_csv(csv_path)
        meta_drop = ["participant", "session", "turn_id", "fof_score", "fof_group"]
        total_data, n_feats = numeric_feature_frame(raw_df, LABEL_BINARY, meta_drop)
        print(
            f"[{setup_id}] {len(total_data)} rows, {n_feats} numeric features <- {csv_path.name}"
        )

        run_loso_autogluon(
            total_data=total_data,
            label=LABEL_BINARY,
            all_label_name=[],
            output_root_dir=str(output_base / setup_id),
            time_limit_per_fold=TIME_LIMIT_PER_FOLD,
            presets=AUTOGLUON_FIT_PRESETS,
            random_seed=42,
            setup_id=setup_id,
            oversample_train_minority=OVERSAMPLE_TRAIN_MINORITY,
            include_extra_models_rf_xgb_mlp=not USE_FIXED_HYPERPARAMETERS_HPO,
            hyperparameter_base=hyperparameter_base,
            hyperparameter_tune_kwargs=HYPERPARAMETER_TUNE_KWARGS,
            exclude_hyperparameter_families=EXCLUDE_HYPERPARAMETER_FAMILIES,
            fixed_hyperparameters=(
                FIXED_HYPERPARAMETERS_HPO if USE_FIXED_HYPERPARAMETERS_HPO else None
            ),
        )
