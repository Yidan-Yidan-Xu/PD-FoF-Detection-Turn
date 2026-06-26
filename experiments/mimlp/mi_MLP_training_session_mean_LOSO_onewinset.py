"""
Session-level LOSO training with bag-level mi-MLP (single window setup).

Compared with `MLP_training_session_mean_LOSO_onewinset.py`, this script keeps
the same data preparation / LOSO split style, but replaces the classifier with
bag-level mi-MLP training (MIL pseudo-label optimization).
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
from torch.utils.data import Dataset

import training_LOSO_autogluon as tls
from models.classic_models import MLPClassModelSingleInput
from utils.binary_classification_metrics import (
    binary_f1_macro_robust,
    binary_f1_per_class_or_nan,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MULTI_WINDOW_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "FoG_dataset_outputs"
    / "analysis"
    / "multi_window_turn_features"
)
FILL_MAPPING_CSV = MULTI_WINDOW_ROOT / "feature_fill_mapping.csv"

TARGET_SETUP_ID = "prev_and_current"
SESSION_FEATURES_SUBDIR = "session_features"
SESSION_FEATURES_CSV = "session_features_mean_fill0.csv"

OUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "FoG_dataset_outputs"
    / "session_mimlp_loso_prev_and_current_v1"
)
FOLD_METRICS_CSV = "session_mimlp_loso_fold_metrics.csv"
SUMMARY_CSV = "session_mimlp_loso_test_summary.csv"
MODEL_FILENAME = "session_mimlp_fold_model.pt"

RANDOM_SEED = 42
OVERSAMPLE_TRAIN_BAGS = True
REUSE_EXISTING_SESSION_FEATURES = True
BAG_ID_COLS = ["subject_id", "session_number"]

# keep candidate grid aligned with MLP_training_session_mean_LOSO_onewinset.py
MLP_HIDDEN_SIZE_CANDIDATES: List[Tuple[int, int]] = [
    (12, 6),
    (16, 8),
    (20, 10),
    (32, 16),
    (64, 32)
]
MLP_DROPOUT_CANDIDATES: List[float] = [0.3, 0.5, 0.7]
MLP_WEIGHT_DECAY_CANDIDATES: List[float] = [1e-5, 1e-4, 1e-3]
MI_MLP_CANDIDATES: List[Dict[str, Any]] = [
    {"hidden_layer_sizes": hs, "dropout_rate": dr, "weight_decay": wd}
    for hs in MLP_HIDDEN_SIZE_CANDIDATES
    for dr in MLP_DROPOUT_CANDIDATES
    for wd in MLP_WEIGHT_DECAY_CANDIDATES
]
MAX_ITER = 1000
LEARNING_RATE = 0.001


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _bag_label_1(y: Any) -> bool:
    return float(y.item() if torch.is_tensor(y) else y) == 1.0


def _bags_to_numpy(bags: List[torch.Tensor]) -> np.ndarray:
    return np.vstack(
        [b.detach().cpu().numpy() if torch.is_tensor(b) else np.asarray(b) for b in bags]
    )


class MILBagDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        feature_cols: List[str],
        label_col: str,
        bag_id_cols: List[str],
    ):
        self.bags: List[torch.Tensor] = []
        self.labels: List[torch.Tensor] = []

        grouped = dataframe.groupby(bag_id_cols, sort=False)
        for _, group in grouped:
            x = group[feature_cols].values.astype(np.float32)
            y = group[label_col].values[0]
            self.bags.append(torch.tensor(x))
            self.labels.append(torch.tensor(y, dtype=torch.float32))

    def __len__(self) -> int:
        return len(self.bags)

    def __getitem__(self, idx: int):
        return self.bags[idx], self.labels[idx]


def squeeze_except_first_dimension(tens: torch.Tensor) -> torch.Tensor:
    shape = list(tens.shape)
    j = 0
    for i in range(1, len(shape)):
        if shape[i] == 1:
            tens = tens.squeeze(i - j)
            j += 1
    return tens


def train_mi_mlp(
    bags: List[torch.Tensor],
    bag_labels: List[torch.Tensor],
    val_bags: List[torch.Tensor],
    val_labels: List[torch.Tensor],
    *,
    max_iter: int,
    lr: float,
    input_dim: int,
    hidden_dim: Sequence[int],
    dropout_rate: float,
    l2_coeff: float,
    random_seed: int,
) -> MLPClassModelSingleInput:
    _set_seed(random_seed)
    all_instances = _bags_to_numpy(bags)
    instance_to_bag = np.concatenate([[i] * len(bags[i]) for i in range(len(bags))])
    instance_labels = np.zeros(len(all_instances), dtype=int)
    for i in range(len(bags)):
        idxs = np.where(instance_to_bag == i)[0]
        if _bag_label_1(bag_labels[i]):
            instance_labels[idxs] = 1

    model = MLPClassModelSingleInput(
        input_size=input_dim,
        hidden_size=list(hidden_dim),
        dropout_rate=float(dropout_rate),
    )
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2_coeff)
    inputs_all = torch.tensor(all_instances, dtype=torch.float32)

    for _ in range(max_iter):
        model.train()
        labels_t = torch.tensor(instance_labels, dtype=torch.float32)
        outputs = model(inputs_all)
        outputs = squeeze_except_first_dimension(outputs)
        loss = criterion(outputs, labels_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            out_np = model(inputs_all).detach().cpu().numpy().reshape(-1)
        new_labels = (out_np > 0.5).astype(int)

        for i in range(len(bags)):
            idxs = np.where(instance_to_bag == i)[0]
            if _bag_label_1(bag_labels[i]) and np.sum(new_labels[idxs]) == 0:
                best_idx = idxs[int(np.argmax(out_np[idxs]))]
                new_labels[idxs] = 0
                new_labels[best_idx] = 1

        if np.array_equal(instance_labels, new_labels):
            break
        instance_labels = new_labels
    return model


def bag_level_predictions(
    model: MLPClassModelSingleInput,
    bags: List[torch.Tensor],
    labels: List[torch.Tensor],
) -> Tuple[List[int], List[int]]:
    preds: List[int] = []
    trues: List[int] = []
    model.eval()
    for x, y in zip(bags, labels):
        with torch.no_grad():
            scores = model(x.float()).detach().cpu().numpy().reshape(-1)
        preds.append(int(np.max(scores) > 0.5))
        trues.append(int(y.item()))
    return preds, trues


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
    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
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


def _mean_std_skip_nan(vals: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(arr)), float(np.std(arr, ddof=1) if arr.size > 1 else 0.0)


def oversample_bags_train_dataframe(
    train_df: pd.DataFrame,
    label_col: str,
    bag_id_cols: List[str],
    random_state: int,
) -> pd.DataFrame:
    grouped = list(train_df.groupby(bag_id_cols, sort=False))
    pos_dfs = [g for _, g in grouped if float(g[label_col].iloc[0]) == 1.0]
    neg_dfs = [g for _, g in grouped if float(g[label_col].iloc[0]) == 0.0]
    n_pos, n_neg = len(pos_dfs), len(neg_dfs)
    if n_pos == 0 or n_neg == 0:
        return train_df
    rng = np.random.RandomState(random_state)
    target = max(n_pos, n_neg)
    if n_pos < n_neg:
        idx = rng.choice(n_pos, size=target, replace=True)
        pos_dfs = [pos_dfs[i].copy() for i in idx]
    elif n_neg < n_pos:
        idx = rng.choice(n_neg, size=target, replace=True)
        neg_dfs = [neg_dfs[i].copy() for i in idx]
    return pd.concat(pos_dfs + neg_dfs, ignore_index=True)


def _save_fold_model_checkpoint(
    path: Path,
    model: MLPClassModelSingleInput,
    scaler: StandardScaler,
    feature_cols: List[str],
    cfg: Dict[str, Any],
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
            "hidden_size": list(cfg["hidden_layer_sizes"]),
            "dropout_rate": float(cfg["dropout_rate"]),
            "weight_decay": float(cfg["weight_decay"]),
            "learning_rate": float(LEARNING_RATE),
            "max_iter": int(MAX_ITER),
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "scaler_var": scaler.var_,
            "fold_idx": int(fold_idx),
            "test_subject": str(test_subject),
            "val_subject": str(val_subject),
        },
        path,
    )


def _read_fill0_feature_set(mapping_csv: Path) -> set[str]:
    mdf = pd.read_csv(mapping_csv)
    out: set[str] = set()
    for _, row in mdf.iterrows():
        fv = pd.to_numeric(pd.Series([row["fill_value"]]), errors="coerce").iloc[0]
        if pd.notna(fv) and float(fv) == 0.0:
            out.add(str(row["feature"]).strip())
    return out


def _fill_zero_only(df: pd.DataFrame, fill0_features: set[str]) -> pd.DataFrame:
    out = df.copy()
    for col in [c for c in fill0_features if c in out.columns]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out


def _session_mean_from_turn_df(
    turn_df: pd.DataFrame,
    feature_cols: List[str],
    label_col: str,
) -> pd.DataFrame:
    id_cols = ["subject_id", "session_number"]
    feat_mean = (
        turn_df.groupby(id_cols, as_index=False)[feature_cols]
        .mean()
        .sort_values(id_cols)
        .reset_index(drop=True)
    )
    label_df = turn_df.groupby(id_cols, as_index=False)[label_col].first()
    n_turns_df = turn_df.groupby(id_cols, as_index=False).size().rename(columns={"size": "n_turns"})
    out = feat_mean.merge(label_df, on=id_cols, how="left").merge(n_turns_df, on=id_cols, how="left")
    out[label_col] = pd.to_numeric(out[label_col], errors="coerce").fillna(0).astype(int)
    return out


def build_all_session_features(reuse_existing: bool = True) -> Dict[str, Path]:
    fill0_features = _read_fill0_feature_set(FILL_MAPPING_CSV)
    out_csv_by_setup: Dict[str, Path] = {}
    for setup_id in tls.MULTI_WINDOW_SETUP_IDS:
        setup_dir = MULTI_WINDOW_ROOT / setup_id
        if not setup_dir.is_dir():
            continue
        out_csv = setup_dir / SESSION_FEATURES_SUBDIR / SESSION_FEATURES_CSV
        if reuse_existing and out_csv.is_file():
            out_csv_by_setup[setup_id] = out_csv
            print(f"[{setup_id}] reuse existing session features: {out_csv}")
            continue

        turn_csv = tls.find_turn_features_csv(setup_dir)
        raw_df = tls.load_multi_window_turn_features_csv(turn_csv)
        meta_drop = ["participant", "session", "turn_id", "fof_score", "fof_group"]
        turn_df, feature_cols = tls.numeric_feature_frame(raw_df, tls.LABEL_BINARY, meta_drop)
        turn_df = _fill_zero_only(turn_df, fill0_features)
        session_df = _session_mean_from_turn_df(turn_df, feature_cols, tls.LABEL_BINARY)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        session_df.to_csv(out_csv, index=False, encoding="utf-8")
        out_csv_by_setup[setup_id] = out_csv
        print(f"[{setup_id}] session features saved: {out_csv}")
    return out_csv_by_setup


def train_loso_mimlp_on_session_csv(session_csv: Path, out_root: Path) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(session_csv)
    feature_cols = [
        c
        for c in df.columns
        if c not in {"subject_id", "session_number", "n_turns", tls.LABEL_BINARY}
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    work_df = df.copy()
    for c in feature_cols:
        work_df[c] = pd.to_numeric(work_df[c], errors="coerce")
    work_df = work_df.replace([np.inf, -np.inf], np.nan)
    work_df[tls.LABEL_BINARY] = pd.to_numeric(work_df[tls.LABEL_BINARY], errors="coerce").fillna(0).astype(int)
    work_df[feature_cols] = work_df[feature_cols].fillna(0.0)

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
            continue

        scaler = StandardScaler()
        train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols].to_numpy(dtype=float))
        val_df[feature_cols] = scaler.transform(val_df[feature_cols].to_numpy(dtype=float))
        test_df[feature_cols] = scaler.transform(test_df[feature_cols].to_numpy(dtype=float))

        if OVERSAMPLE_TRAIN_BAGS:
            train_df = oversample_bags_train_dataframe(
                train_df,
                tls.LABEL_BINARY,
                BAG_ID_COLS,
                random_state=RANDOM_SEED + fold_idx * 7919,
            )

        train_set = MILBagDataset(train_df, feature_cols, tls.LABEL_BINARY, BAG_ID_COLS)
        val_set = MILBagDataset(val_df, feature_cols, tls.LABEL_BINARY, BAG_ID_COLS)
        test_set = MILBagDataset(test_df, feature_cols, tls.LABEL_BINARY, BAG_ID_COLS)
        input_dim = len(feature_cols)

        best_model: MLPClassModelSingleInput | None = None
        best_cfg: Dict[str, Any] | None = None
        best_val_f1 = -np.inf
        best_val_acc = -np.inf

        for ci, cfg in enumerate(MI_MLP_CANDIDATES):
            model = train_mi_mlp(
                train_set.bags,
                train_set.labels,
                val_set.bags,
                val_set.labels,
                max_iter=MAX_ITER,
                lr=LEARNING_RATE,
                input_dim=input_dim,
                hidden_dim=cfg["hidden_layer_sizes"],
                dropout_rate=cfg["dropout_rate"],
                l2_coeff=cfg["weight_decay"],
                random_seed=RANDOM_SEED + fold_idx * 97 + ci,
            )
            val_pred, val_true = bag_level_predictions(model, val_set.bags, val_set.labels)
            val_f1 = float(binary_f1_macro_robust(val_true, val_pred))
            val_acc = float(accuracy_score(val_true, val_pred)) if len(val_true) else float("nan")
            if (val_f1 > best_val_f1) or (val_f1 == best_val_f1 and val_acc > best_val_acc):
                best_model = model
                best_cfg = cfg
                best_val_f1 = val_f1
                best_val_acc = val_acc

        if best_model is None or best_cfg is None:
            continue

        train_pred, train_true = bag_level_predictions(best_model, train_set.bags, train_set.labels)
        val_pred, val_true = bag_level_predictions(best_model, val_set.bags, val_set.labels)
        test_pred, test_true = bag_level_predictions(best_model, test_set.bags, test_set.labels)

        train_m = _compute_split_metrics(train_true, train_pred, "train")
        val_m = _compute_split_metrics(val_true, val_pred, "val")
        test_m = _compute_split_metrics(test_true, test_pred, "test")

        fold_model_path = out_root / f"fold_subject_{str(test_sub)}" / MODEL_FILENAME
        _save_fold_model_checkpoint(
            fold_model_path,
            best_model,
            scaler,
            feature_cols,
            best_cfg,
            fold_idx,
            str(test_sub),
            str(val_sub),
        )

        row = {
            "fold_idx": fold_idx,
            "test_subject": str(test_sub),
            "val_subject": str(val_sub),
            "oversample_train_bags": OVERSAMPLE_TRAIN_BAGS,
            "best_hidden_layer_sizes": str(tuple(best_cfg["hidden_layer_sizes"])),
            "best_dropout_rate": float(best_cfg["dropout_rate"]),
            "best_weight_decay": float(best_cfg["weight_decay"]),
            "best_alpha": float(best_cfg["weight_decay"]),
            "selection_val_f1_macro": best_val_f1,
            "selection_val_acc": best_val_acc,
            "model_path": str(fold_model_path.resolve()),
        }
        row.update(train_m)
        row.update(val_m)
        row.update(test_m)
        fold_rows.append(row)

        all_test_true.extend(test_true)
        all_test_pred.extend(test_pred)
        fold_test_acc.append(float(test_m["test_acc"]))
        fold_test_f1m.append(float(test_m["test_f1_macro"]))
        fold_test_f1c0.append(float(test_m["test_f1_class_0"]))
        fold_test_f1c1.append(float(test_m["test_f1_class_1"]))

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(out_root / FOLD_METRICS_CSV, index=False, encoding="utf-8")

    if all_test_true:
        p_tn, p_fp, p_fn, p_tp = confusion_matrix(all_test_true, all_test_pred, labels=[0, 1]).ravel()
        pooled_f1m = float(binary_f1_macro_robust(all_test_true, all_test_pred))
        pooled_f1c0, pooled_f1c1 = binary_f1_per_class_or_nan(all_test_true, all_test_pred)
    else:
        p_tn = p_fp = p_fn = p_tp = np.nan
        pooled_f1m = np.nan
        pooled_f1c0 = np.nan
        pooled_f1c1 = np.nan

    acc_mean, acc_std = _mean_std_skip_nan(fold_test_acc)
    f1m_mean, f1m_std = _mean_std_skip_nan(fold_test_f1m)
    f1c0_mean, f1c0_std = _mean_std_skip_nan(fold_test_f1c0)
    f1c1_mean, f1c1_std = _mean_std_skip_nan(fold_test_f1c1)

    summary_df = pd.DataFrame(
        [
            {
                "setup_id": TARGET_SETUP_ID,
                "n_folds_ran": int(len(fold_df)),
                "oversample_train_bags": OVERSAMPLE_TRAIN_BAGS,
                "mean_test_acc": acc_mean,
                "std_test_acc": acc_std,
                "mean_test_f1_macro": f1m_mean,
                "std_test_f1_macro": f1m_std,
                "mean_test_f1_class_0": f1c0_mean,
                "std_test_f1_class_0": f1c0_std,
                "mean_test_f1_class_1": f1c1_mean,
                "std_test_f1_class_1": f1c1_std,
                "pooled_test_f1_macro": pooled_f1m,
                "pooled_test_f1_class_0": float(pooled_f1c0),
                "pooled_test_f1_class_1": float(pooled_f1c1),
                "pooled_test_cm_tn": int(p_tn) if np.isfinite(p_tn) else "",
                "pooled_test_cm_fp": int(p_fp) if np.isfinite(p_fp) else "",
                "pooled_test_cm_fn": int(p_fn) if np.isfinite(p_fn) else "",
                "pooled_test_cm_tp": int(p_tp) if np.isfinite(p_tp) else "",
            }
        ]
    )
    summary_df.to_csv(out_root / SUMMARY_CSV, index=False, encoding="utf-8")


def main() -> None:
    target_session_csv = (
        MULTI_WINDOW_ROOT / TARGET_SETUP_ID / SESSION_FEATURES_SUBDIR / SESSION_FEATURES_CSV
    )
    if REUSE_EXISTING_SESSION_FEATURES and target_session_csv.is_file():
        session_csv = target_session_csv
        print(f"Reuse existing session features: {session_csv}")
    else:
        csv_map = build_all_session_features(reuse_existing=REUSE_EXISTING_SESSION_FEATURES)
        if TARGET_SETUP_ID not in csv_map:
            raise SystemExit(f"Target setup csv missing: {TARGET_SETUP_ID}")
        session_csv = csv_map[TARGET_SETUP_ID]

    train_loso_mimlp_on_session_csv(session_csv, OUT_ROOT)
    print(f"Done. Outputs under: {OUT_ROOT}")


if __name__ == "__main__":
    main()

