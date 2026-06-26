"""
Session-level LOSO MLP training on multi-window turn features.

Pipeline:
1) For every setup under
   outputs/FoG_dataset_outputs/analysis/multi_window_turn_features:
   - load turn_features_*.csv
   - fill NaN with 0 only for features specified as fill_value == 0 in
     feature_fill_mapping.csv
   - aggregate to session mean
   - save session features under each setup's session_features folder
2) Read session features of `prev_and_current` (i.e., current+previous),
   run LOSO MLP with train-only oversampling, pick fold model by best val
   macro F1, and export fold-level + overall test metrics.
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
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

import training_LOSO_autogluon as tls
from models.classic_models import MLPClassModelSingleInput
from utils.binary_classification_metrics import (
    binary_f1_macro_robust,
    binary_f1_per_class_or_nan,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MULTI_WINDOW_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "FoG_dataset_outputs"
    / "analysis"
    / "multi_window_turn_features"
)
FILL_MAPPING_CSV = MULTI_WINDOW_ROOT / "feature_fill_mapping.csv"

# "current+previous" setup in this project is named "prev_and_current".
TARGET_SETUP_ID = "prev_and_current"

SESSION_FEATURES_SUBDIR = "session_features"
SESSION_FEATURES_CSV = "session_features_mean_fill0.csv"

OUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "FoG_dataset_outputs"
    / "session_mlp_loso_prev_and_current_v2"
)
FOLD_METRICS_CSV = "session_mlp_loso_fold_metrics.csv"
SUMMARY_CSV = "session_mlp_loso_test_summary.csv"
MODEL_FILENAME = "session_mlp_fold_model.pt"

RANDOM_SEED = 42
OVERSAMPLE_TRAIN = True

# Candidate models; fold-best is selected by validation macro F1.
# Try smaller hidden sizes + requested dropout/weight_decay grid.
MLP_HIDDEN_SIZE_CANDIDATES: List[Tuple[int, int]] = [
    (12, 6),
    (16, 8),
    (20, 10),
    (32, 16),
    (64, 32)
]
MLP_DROPOUT_CANDIDATES: List[float] = [0.3, 0.5, 0.7]
MLP_WEIGHT_DECAY_CANDIDATES: List[float] = [1e-5, 1e-4, 1e-3]
MLP_CANDIDATES: List[Dict[str, Any]] = [
    {
        "hidden_layer_sizes": hs,
        "dropout_rate": dr,
        "weight_decay": wd,
    }
    for hs in MLP_HIDDEN_SIZE_CANDIDATES
    for dr in MLP_DROPOUT_CANDIDATES
    for wd in MLP_WEIGHT_DECAY_CANDIDATES
]
MLP_MAX_ITER = 1000
MLP_LEARNING_RATE_INIT = 0.001
# If True, reuse existing per-setup session feature csv when available.
REUSE_EXISTING_SESSION_FEATURES = True


def _read_fill0_feature_set(mapping_csv: Path) -> set[str]:
    if not mapping_csv.is_file():
        raise FileNotFoundError(f"Missing fill mapping csv: {mapping_csv}")
    mdf = pd.read_csv(mapping_csv)
    need_cols = {"feature", "fill_value"}
    if not need_cols.issubset(mdf.columns):
        raise ValueError(f"{mapping_csv} must contain columns {sorted(need_cols)}")
    fill0_features: set[str] = set()
    for _, row in mdf.iterrows():
        fv = pd.to_numeric(pd.Series([row["fill_value"]]), errors="coerce").iloc[0]
        if pd.notna(fv) and float(fv) == 0.0:
            fill0_features.add(str(row["feature"]).strip())
    return fill0_features


def _fill_zero_only(df: pd.DataFrame, fill0_features: set[str]) -> pd.DataFrame:
    out = df.copy()
    use_cols = [c for c in fill0_features if c in out.columns]
    for col in use_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out


def _session_mean_from_turn_df(
    turn_df: pd.DataFrame,
    feature_cols: List[str],
    label_col: str,
) -> pd.DataFrame:
    id_cols = ["subject_id", "session_number"]
    if not set(id_cols).issubset(turn_df.columns):
        raise ValueError(f"Turn df missing id cols: {id_cols}")

    feat_mean = (
        turn_df.groupby(id_cols, as_index=False)[feature_cols]
        .mean()
        .sort_values(id_cols)
        .reset_index(drop=True)
    )
    label_df = (
        turn_df.groupby(id_cols, as_index=False)[label_col]
        .first()
        .rename(columns={label_col: label_col})
    )
    n_turns_df = (
        turn_df.groupby(id_cols, as_index=False)
        .size()
        .rename(columns={"size": "n_turns"})
    )
    out = feat_mean.merge(label_df, on=id_cols, how="left").merge(
        n_turns_df, on=id_cols, how="left"
    )
    out[label_col] = pd.to_numeric(out[label_col], errors="coerce").fillna(0).astype(int)
    return out


def _compute_split_metrics(y_true: Sequence[int], y_pred: Sequence[int], prefix: str) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    if y_t.size == 0:
        return {
            f"{prefix}_acc": float("nan"),
            f"{prefix}_f1_macro": float("nan"),
            f"{prefix}_f1_class_0": float("nan"),
            f"{prefix}_f1_class_1": float("nan"),
            f"{prefix}_cm_tn": "",
            f"{prefix}_cm_fp": "",
            f"{prefix}_cm_fn": "",
            f"{prefix}_cm_tp": "",
        }
    acc = float(accuracy_score(y_t, y_p))
    f1_macro = float(binary_f1_macro_robust(y_t, y_p))
    f1_c0, f1_c1 = binary_f1_per_class_or_nan(y_t, y_p)
    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        f"{prefix}_acc": acc,
        f"{prefix}_f1_macro": f1_macro,
        f"{prefix}_f1_class_0": float(f1_c0),
        f"{prefix}_f1_class_1": float(f1_c1),
        f"{prefix}_cm_tn": int(tn),
        f"{prefix}_cm_fp": int(fp),
        f"{prefix}_cm_fn": int(fn),
        f"{prefix}_cm_tp": int(tp),
    }


def _oversample_train_binary(
    x_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_train, dtype=int)
    x = np.asarray(x_train)
    cls, counts = np.unique(y, return_counts=True)
    if len(cls) < 2:
        return x, y
    maj = int(cls[int(np.argmax(counts))])
    minc = int(cls[int(np.argmin(counts))])
    n_maj = int(counts[int(np.argmax(counts))])
    n_min = int(counts[int(np.argmin(counts))])
    if n_min == n_maj:
        return x, y

    rng = np.random.RandomState(random_state)
    min_idx = np.where(y == minc)[0]
    need = n_maj - n_min
    extra_idx = rng.choice(min_idx, size=need, replace=True)
    keep_idx = np.concatenate([np.arange(len(y)), extra_idx])
    return x[keep_idx], y[keep_idx]


def _mean_std_skip_nan(vals: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean, std


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_torch_mlp_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    hidden_size: Sequence[int],
    dropout_rate: float,
    l2_coeff: float,
    pos_weight: float,
    lr: float,
    max_iter: int,
    random_seed: int,
) -> MLPClassModelSingleInput:
    _set_seed(random_seed)
    x_t = torch.tensor(x_train, dtype=torch.float32)
    y_t = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)

    model = MLPClassModelSingleInput(
        input_size=x_train.shape[1],
        hidden_size=list(hidden_size),
        dropout_rate=dropout_rate,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2_coeff)
    pos_w = torch.tensor([float(pos_weight)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    model.train()
    for _ in range(max_iter):
        pred_prob = model(x_t)
        # Model outputs sigmoid(prob); convert back to logits for BCEWithLogitsLoss.
        pred_logit = torch.logit(pred_prob.clamp(min=1e-6, max=1 - 1e-6))
        loss = criterion(pred_logit, y_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


def _predict_torch_mlp_classifier(
    model: MLPClassModelSingleInput,
    x_data: np.ndarray,
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x_t = torch.tensor(x_data, dtype=torch.float32)
        prob = model(x_t).detach().cpu().numpy().reshape(-1)
    return (prob >= 0.5).astype(int)


def _save_fold_model_checkpoint(
    path: Path,
    model: MLPClassModelSingleInput,
    scaler: StandardScaler,
    feature_cols: List[str],
    hidden_size: Sequence[int],
    dropout_rate: float,
    l2_coeff: float,
    pos_weight: float,
    lr: float,
    max_iter: int,
    fold_idx: int,
    test_subject: str,
    val_subject: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feature_cols": list(feature_cols),
            "label_col": tls.LABEL_BINARY,
            "hidden_size": list(hidden_size),
            "dropout_rate": float(dropout_rate),
            "l2_coeff": float(l2_coeff),
            "pos_weight": float(pos_weight),
            "learning_rate": float(lr),
            "max_iter": int(max_iter),
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "scaler_var": scaler.var_,
            "fold_idx": int(fold_idx),
            "test_subject": str(test_subject),
            "val_subject": str(val_subject),
        },
        path,
    )


def _compute_pos_weight(y_train: np.ndarray) -> float:
    y = np.asarray(y_train, dtype=int).reshape(-1)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 1.0
    return float(n_neg / max(n_pos, 1))


def build_all_session_features(reuse_existing: bool = True) -> Dict[str, Path]:
    fill0_features = _read_fill0_feature_set(FILL_MAPPING_CSV)
    out_csv_by_setup: Dict[str, Path] = {}

    for setup_id in tls.MULTI_WINDOW_SETUP_IDS:
        setup_dir = MULTI_WINDOW_ROOT / setup_id
        if not setup_dir.is_dir():
            print(f"[skip] no setup folder: {setup_dir}")
            continue
        out_csv = setup_dir / SESSION_FEATURES_SUBDIR / SESSION_FEATURES_CSV
        if reuse_existing and out_csv.is_file():
            out_csv_by_setup[setup_id] = out_csv
            print(f"[{setup_id}] reuse existing session features: {out_csv}")
            continue

        try:
            turn_csv = tls.find_turn_features_csv(setup_dir)
        except FileNotFoundError as exc:
            print(f"[skip] {setup_id}: {exc}")
            continue

        raw_df = tls.load_multi_window_turn_features_csv(turn_csv)
        meta_drop = ["participant", "session", "turn_id", "fof_score", "fof_group"]
        turn_df, feature_cols = tls.numeric_feature_frame(raw_df, tls.LABEL_BINARY, meta_drop)
        turn_df = _fill_zero_only(turn_df, fill0_features)
        session_df = _session_mean_from_turn_df(turn_df, feature_cols, tls.LABEL_BINARY)

        save_dir = setup_dir / SESSION_FEATURES_SUBDIR
        save_dir.mkdir(parents=True, exist_ok=True)
        out_csv = save_dir / SESSION_FEATURES_CSV
        session_df.to_csv(out_csv, index=False, encoding="utf-8")
        out_csv_by_setup[setup_id] = out_csv
        print(
            f"[{setup_id}] session features saved: {out_csv} "
            f"(sessions={len(session_df)}, feats={len(feature_cols)})"
        )
    return out_csv_by_setup


def train_loso_mlp_on_session_csv(session_csv: Path, out_root: Path) -> None:
    if not session_csv.is_file():
        raise FileNotFoundError(f"Session feature csv not found: {session_csv}")
    out_root.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(session_csv)
    required = {"subject_id", "session_number", tls.LABEL_BINARY}
    if not required.issubset(df.columns):
        raise ValueError(f"{session_csv} missing required cols: {sorted(required)}")

    feature_cols = [
        c
        for c in df.columns
        if c not in {"subject_id", "session_number", "n_turns", tls.LABEL_BINARY}
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not feature_cols:
        raise ValueError("No numeric features available for MLP training.")

    work_df = df.copy()
    for c in feature_cols:
        work_df[c] = pd.to_numeric(work_df[c], errors="coerce")
    work_df = work_df.replace([np.inf, -np.inf], np.nan)
    work_df[tls.LABEL_BINARY] = (
        pd.to_numeric(work_df[tls.LABEL_BINARY], errors="coerce").fillna(0).astype(int)
    )

    subject_ids = sorted(work_df["subject_id"].astype(str).unique(), key=lambda x: str(x))
    fold_rows: List[Dict[str, Any]] = []
    all_test_true: List[int] = []
    all_test_pred: List[int] = []
    fold_test_acc: List[float] = []
    fold_test_f1m: List[float] = []
    fold_test_f1c0: List[float] = []
    fold_test_f1c1: List[float] = []

    for fold_idx, test_sub in enumerate(subject_ids, start=1):
        test_df = work_df[work_df["subject_id"].astype(str) == str(test_sub)].copy()
        train_val_df = work_df[work_df["subject_id"].astype(str) != str(test_sub)].copy()
        if train_val_df.empty or test_df.empty:
            continue

        np.random.seed(int(RANDOM_SEED) + fold_idx * 10007)
        val_sub = np.random.choice(train_val_df["subject_id"].astype(str).unique())
        val_df = train_val_df[train_val_df["subject_id"].astype(str) == str(val_sub)].copy()
        train_df = train_val_df[train_val_df["subject_id"].astype(str) != str(val_sub)].copy()
        if train_df.empty or val_df.empty:
            print(f"[fold {fold_idx}] skip due to empty train/val after split.")
            continue

        x_train = train_df[feature_cols].to_numpy(dtype=float)
        y_train = train_df[tls.LABEL_BINARY].to_numpy(dtype=int)
        x_val = val_df[feature_cols].to_numpy(dtype=float)
        y_val = val_df[tls.LABEL_BINARY].to_numpy(dtype=int)
        x_test = test_df[feature_cols].to_numpy(dtype=float)
        y_test = test_df[tls.LABEL_BINARY].to_numpy(dtype=int)

        # Session means should be finite after fill+mean, but keep safe fallback.
        x_train = np.nan_to_num(x_train, nan=0.0, posinf=0.0, neginf=0.0)
        x_val = np.nan_to_num(x_val, nan=0.0, posinf=0.0, neginf=0.0)
        x_test = np.nan_to_num(x_test, nan=0.0, posinf=0.0, neginf=0.0)

        scaler = StandardScaler()
        x_train_s = scaler.fit_transform(x_train)
        x_val_s = scaler.transform(x_val)
        x_test_s = scaler.transform(x_test)

        x_fit, y_fit = x_train_s, y_train
        if OVERSAMPLE_TRAIN:
            x_fit, y_fit = _oversample_train_binary(
                x_train_s, y_train, random_state=RANDOM_SEED + fold_idx * 7919
            )
        train_pos_weight = _compute_pos_weight(y_train)

        best_model: MLPClassModelSingleInput | None = None
        best_val_f1 = -np.inf
        best_val_acc = -np.inf
        best_cfg: Dict[str, Any] | None = None

        for ci, cfg in enumerate(MLP_CANDIDATES):
            model = _train_torch_mlp_classifier(
                x_fit,
                y_fit,
                hidden_size=cfg["hidden_layer_sizes"],
                dropout_rate=float(cfg["dropout_rate"]),
                l2_coeff=float(cfg["weight_decay"]),
                pos_weight=train_pos_weight,
                lr=MLP_LEARNING_RATE_INIT,
                max_iter=MLP_MAX_ITER,
                random_seed=RANDOM_SEED + fold_idx * 97 + ci,
            )
            val_pred = _predict_torch_mlp_classifier(model, x_val_s)
            val_f1 = float(binary_f1_macro_robust(y_val, val_pred))
            val_acc = float(accuracy_score(y_val, val_pred))
            if (val_f1 > best_val_f1) or (val_f1 == best_val_f1 and val_acc > best_val_acc):
                best_model = model
                best_val_f1 = val_f1
                best_val_acc = val_acc
                best_cfg = cfg

        if best_model is None or best_cfg is None:
            print(f"[fold {fold_idx}] no valid model found, skip.")
            continue

        train_pred = _predict_torch_mlp_classifier(best_model, x_train_s)
        val_pred = _predict_torch_mlp_classifier(best_model, x_val_s)
        test_pred = _predict_torch_mlp_classifier(best_model, x_test_s)

        train_m = _compute_split_metrics(y_train, train_pred, "train")
        val_m = _compute_split_metrics(y_val, val_pred, "val")
        test_m = _compute_split_metrics(y_test, test_pred, "test")

        fold_model_path = (
            out_root
            / f"fold_subject_{str(test_sub)}"
            / MODEL_FILENAME
        )
        _save_fold_model_checkpoint(
            fold_model_path,
            best_model,
            scaler,
            feature_cols,
            hidden_size=best_cfg["hidden_layer_sizes"],
            dropout_rate=float(best_cfg["dropout_rate"]),
            l2_coeff=float(best_cfg["weight_decay"]),
            pos_weight=train_pos_weight,
            lr=MLP_LEARNING_RATE_INIT,
            max_iter=MLP_MAX_ITER,
            fold_idx=fold_idx,
            test_subject=str(test_sub),
            val_subject=str(val_sub),
        )

        fold_row: Dict[str, Any] = {
            "fold_idx": fold_idx,
            "test_subject": str(test_sub),
            "val_subject": str(val_sub),
            "oversample_train": OVERSAMPLE_TRAIN,
            "best_hidden_layer_sizes": str(tuple(best_cfg["hidden_layer_sizes"])),
            "best_dropout_rate": float(best_cfg["dropout_rate"]),
            "best_weight_decay": float(best_cfg["weight_decay"]),
            "best_alpha": float(best_cfg["weight_decay"]),
            "train_pos_weight": float(train_pos_weight),
            "selection_val_f1_macro": best_val_f1,
            "selection_val_acc": best_val_acc,
            "model_path": str(fold_model_path.resolve()),
        }
        fold_row.update(train_m)
        fold_row.update(val_m)
        fold_row.update(test_m)
        fold_rows.append(fold_row)

        all_test_true.extend(y_test.tolist())
        all_test_pred.extend(np.asarray(test_pred, dtype=int).tolist())
        fold_test_acc.append(float(test_m["test_acc"]))
        fold_test_f1m.append(float(test_m["test_f1_macro"]))
        fold_test_f1c0.append(float(test_m["test_f1_class_0"]))
        fold_test_f1c1.append(float(test_m["test_f1_class_1"]))

        print(
            f"[fold {fold_idx}/{len(subject_ids)}] test_sub={test_sub} val_sub={val_sub} | "
            f"test acc={test_m['test_acc']:.4f}, f1_macro={test_m['test_f1_macro']:.4f}"
        )

    fold_df = pd.DataFrame(fold_rows)
    fold_path = out_root / FOLD_METRICS_CSV
    fold_df.to_csv(fold_path, index=False, encoding="utf-8")
    print(f"Wrote fold metrics: {fold_path}")

    if all_test_true:
        pooled_cm = confusion_matrix(all_test_true, all_test_pred, labels=[0, 1])
        p_tn, p_fp, p_fn, p_tp = pooled_cm.ravel()
        pooled_f1_macro = float(binary_f1_macro_robust(all_test_true, all_test_pred))
        pooled_f1_c0, pooled_f1_c1 = binary_f1_per_class_or_nan(all_test_true, all_test_pred)
    else:
        p_tn = p_fp = p_fn = p_tp = np.nan
        pooled_f1_macro = np.nan
        pooled_f1_c0 = np.nan
        pooled_f1_c1 = np.nan

    acc_mean, acc_std = _mean_std_skip_nan(fold_test_acc)
    f1m_mean, f1m_std = _mean_std_skip_nan(fold_test_f1m)
    f1c0_mean, f1c0_std = _mean_std_skip_nan(fold_test_f1c0)
    f1c1_mean, f1c1_std = _mean_std_skip_nan(fold_test_f1c1)

    summary_row = {
        "setup_id": TARGET_SETUP_ID,
        "n_folds_ran": int(len(fold_df)),
        "oversample_train": OVERSAMPLE_TRAIN,
        "mean_test_acc": acc_mean,
        "std_test_acc": acc_std,
        "mean_test_f1_macro": f1m_mean,
        "std_test_f1_macro": f1m_std,
        "mean_test_f1_class_0": f1c0_mean,
        "std_test_f1_class_0": f1c0_std,
        "mean_test_f1_class_1": f1c1_mean,
        "std_test_f1_class_1": f1c1_std,
        "pooled_test_f1_macro": pooled_f1_macro,
        "pooled_test_f1_class_0": float(pooled_f1_c0),
        "pooled_test_f1_class_1": float(pooled_f1_c1),
        "pooled_test_cm_tn": int(p_tn) if np.isfinite(p_tn) else "",
        "pooled_test_cm_fp": int(p_fp) if np.isfinite(p_fp) else "",
        "pooled_test_cm_fn": int(p_fn) if np.isfinite(p_fn) else "",
        "pooled_test_cm_tp": int(p_tp) if np.isfinite(p_tp) else "",
    }
    summary_df = pd.DataFrame([summary_row])
    summary_path = out_root / SUMMARY_CSV
    summary_df.to_csv(summary_path, index=False, encoding="utf-8")
    print(f"Wrote summary: {summary_path}")


def main() -> None:
    target_session_csv = (
        MULTI_WINDOW_ROOT
        / TARGET_SETUP_ID
        / SESSION_FEATURES_SUBDIR
        / SESSION_FEATURES_CSV
    )

    if REUSE_EXISTING_SESSION_FEATURES and target_session_csv.is_file():
        print(f"Step 1/2: reuse existing target session features: {target_session_csv}")
        session_csvs = {TARGET_SETUP_ID: target_session_csv}
    else:
        print("Step 1/2: build/reuse session features for all setups...")
        session_csvs = build_all_session_features(
            reuse_existing=REUSE_EXISTING_SESSION_FEATURES
        )

    if TARGET_SETUP_ID not in session_csvs:
        raise SystemExit(
            f"Target setup `{TARGET_SETUP_ID}` session csv not built. "
            f"Available: {sorted(session_csvs.keys())}"
        )

    print(f"Step 2/2: LOSO MLP on setup `{TARGET_SETUP_ID}`...")
    train_loso_mlp_on_session_csv(session_csvs[TARGET_SETUP_ID], OUT_ROOT)
    print(f"Done. Outputs under: {OUT_ROOT}")


if __name__ == "__main__":
    main()
