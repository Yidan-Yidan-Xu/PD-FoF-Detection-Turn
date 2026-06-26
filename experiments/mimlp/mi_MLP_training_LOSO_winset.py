"""
MIL (multi-instance) LOSO with ``MLPClassModelSingleInput`` (same scheme as ``mi_MLP_training_LOSO.py``).

- Runs **all** window setups under ``MULTI_WINDOW_FEATURES_ROOT`` (``tls.MULTI_WINDOW_SETUP_IDS``).
- Per fold: train/val/test **bag-level** metrics; **test** also has **instance-level** metrics (each
  instance label = bag label: pos bag → 1, neg bag → 0; pred = score > 0.5 per instance).
- Saves **model checkpoint** ``mil_mlp_fold_model.pt`` + scaler.
- Writes per-setup **bag** and **instance** tables: ``*_fold_metrics_{bag,instance}.csv``,
  ``*_fold_test_cm_and_f1_{bag,instance}.csv``, and global ``*_window_setup_summary_{bag,instance}.csv``.
  Mean/std of per-class F1 across folds uses **only finite** fold values (skips NaN where a class
  is absent in that fold's test set).
- Optional **train-only bag oversampling**: duplicate minority-class bags so pos/neg bag counts match.

Usage::

    python mi_MLP_training_LOSO_winset.py

Toggle train bag oversampling by editing ``OVERSAMPLE_TRAIN_BAGS`` below (``True`` / ``False``).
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


import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

import matplotlib.pyplot as plt

from models.classic_models import MLPClassModelSingleInput

import training_LOSO_autogluon as tls
from utils.binary_classification_metrics import (
    binary_f1_macro_robust,
    binary_f1_per_class_or_nan,
)

# ---------------------------------------------------------------------------
# Match defaults in ``mi_MLP_training_LOSO.py`` (main block)
# ---------------------------------------------------------------------------
MAX_ITER = 1000
LEARNING_RATE = 0.01
DROPOUT_RATE = 0.5
L2_COEFF = 0.0
HIDDEN_DIM: Tuple[int, int] = (20, 10)
RANDOM_SEED = 42

# If True: balance **bag counts** (positive vs negative bags) on **train** only by duplicating
# minority bags with replacement (val/test unchanged).
OVERSAMPLE_TRAIN_BAGS = True

OUTPUT_SUBDIR = "mil_mlp_loso_winset_v6"
FOLD_METRICS_BAG_CSV = "mil_mlp_loso_fold_metrics_bag.csv"
FOLD_METRICS_INSTANCE_CSV = "mil_mlp_loso_fold_metrics_instance.csv"
FOLD_TEST_CM_F1_BAG_CSV = "mil_mlp_loso_fold_test_cm_and_f1_bag.csv"
FOLD_TEST_CM_F1_INSTANCE_CSV = "mil_mlp_loso_fold_test_cm_and_f1_instance.csv"
SUMMARY_BAG_CSV = "mil_mlp_loso_window_setup_summary_bag.csv"
SUMMARY_INSTANCE_CSV = "mil_mlp_loso_window_setup_summary_instance.csv"
MODEL_FILENAME = "mil_mlp_fold_model.pt"


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _bag_label_1(y: Any) -> bool:
    return float(y.item() if torch.is_tensor(y) else y) == 1.0


def _bags_to_numpy(bags: List[torch.Tensor]) -> np.ndarray:
    return np.vstack([b.detach().cpu().numpy() if torch.is_tensor(b) else np.asarray(b) for b in bags])


def oversample_bags_train_dataframe(
    train_df: pd.DataFrame,
    label_col: str,
    bag_id_cols: List[str],
    random_state: int,
) -> pd.DataFrame:
    """
    Duplicate entire bags (all instances in a bag) so that the number of positive bags equals
    the number of negative bags (match the majority class count).
    """
    grouped = list(train_df.groupby(bag_id_cols, sort=False))
    pos_dfs = [
        g for _, g in grouped if float(g[label_col].iloc[0]) == 1.0
    ]
    neg_dfs = [
        g for _, g in grouped if float(g[label_col].iloc[0]) == 0.0
    ]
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

        grouped = dataframe.groupby(bag_id_cols)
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


def plot_and_save_loss_curves(
    train_losses: List[float],
    val_losses: List[float],
    test_subject: Any,
    val_subject: Any,
    save_dir: str,
) -> None:
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss", marker="o")
    if val_losses and any(np.isfinite(v) for v in val_losses):
        plt.plot(val_losses, label="Validation Loss", marker="x")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title(f"Loss (Test held-out: {test_subject}, Val: {val_subject})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    fn = f"loss_test_{test_subject}_val_{val_subject}.png"
    plt.savefig(os.path.join(save_dir, fn))
    plt.close()


def save_fold_checkpoint(
    path: Path,
    model: nn.Module,
    scaler: StandardScaler,
    feature_cols: List[str],
    hidden_dim: Sequence[int],
    dropout_rate: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "scaler_var": scaler.var_,
            "feature_cols": feature_cols,
            "hidden_dim": list(hidden_dim),
            "dropout_rate": dropout_rate,
            "label_col": tls.LABEL_BINARY,
        },
        path,
    )


def train_mi_mlp(
    bags: List[torch.Tensor],
    bag_labels: List[torch.Tensor],
    val_bags: Optional[List[torch.Tensor]],
    val_labels: Optional[List[torch.Tensor]],
    max_iter: int,
    lr: float,
    input_dim: int,
    hidden_dim: Sequence[int],
    dropout_rate: float,
    l2_coeff: float,
    random_seed: int,
) -> Tuple[MLPClassModelSingleInput, np.ndarray, List[float], List[float]]:
    _set_seed(random_seed)

    all_instances = _bags_to_numpy(bags)
    instance_to_bag = np.concatenate([[i] * len(bags[i]) for i in range(len(bags))])
    instance_labels = np.zeros(len(all_instances), dtype=int)

    for i, _bag in enumerate(bags):
        idxs = np.where(instance_to_bag == i)[0]
        if _bag_label_1(bag_labels[i]):
            instance_labels[idxs] = 1
        else:
            instance_labels[idxs] = 0

    model = MLPClassModelSingleInput(
        input_size=input_dim,
        hidden_size=list(hidden_dim),
        dropout_rate=dropout_rate,
    )
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2_coeff)

    train_losses: List[float] = []
    val_losses: List[float] = []

    inputs_all = torch.tensor(all_instances, dtype=torch.float32)

    for iteration in range(max_iter):
        model.train()
        labels_t = torch.tensor(instance_labels, dtype=torch.float32)
        outputs = model(inputs_all)
        outputs = squeeze_except_first_dimension(outputs)
        loss = criterion(outputs, labels_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

        if val_bags is not None and val_labels is not None:
            model.eval()
            with torch.no_grad():
                val_instances = _bags_to_numpy(val_bags)
                val_inputs = torch.tensor(val_instances, dtype=torch.float32)
                val_outputs = model(val_inputs)
                val_outputs = squeeze_except_first_dimension(val_outputs)

                val_instance_to_bag = np.concatenate(
                    [[i] * len(val_bags[i]) for i in range(len(val_bags))]
                )
                val_instance_labels = np.zeros(len(val_instances), dtype=np.float32)
                for bi in range(len(val_bags)):
                    idxs = np.where(val_instance_to_bag == bi)[0]
                    if len(idxs) == 0:
                        continue
                    if _bag_label_1(val_labels[bi]):
                        val_instance_labels[idxs] = 1.0
                val_labels_tensor = torch.tensor(val_instance_labels, dtype=torch.float32)
                val_loss = criterion(val_outputs, val_labels_tensor)
                val_losses.append(val_loss.item())
        else:
            val_losses.append(float("nan"))

        with torch.no_grad():
            out_np = model(inputs_all).detach().cpu().numpy()
            out_np = np.asarray(out_np).reshape(-1)
        new_labels = (out_np > 0.5).astype(int)

        for i, _bag in enumerate(bags):
            idxs = np.where(instance_to_bag == i)[0]
            if _bag_label_1(bag_labels[i]) and np.sum(new_labels[idxs]) == 0:
                best_idx = idxs[int(np.argmax(out_np[idxs]))]
                new_labels[idxs] = 0
                new_labels[best_idx] = 1

        if np.array_equal(instance_labels, new_labels):
            print(f"  mi-MLP converged at iteration {iteration}.")
            instance_labels = new_labels
            break
        instance_labels = new_labels

    return model, instance_labels, train_losses, val_losses


def bag_level_predictions(
    model: MLPClassModelSingleInput,
    bags: List[torch.Tensor],
    labels: List[torch.Tensor],
) -> Tuple[List[int], List[int]]:
    preds: List[int] = []
    trues: List[int] = []
    model.eval()
    for X, y in zip(bags, labels):
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32) if not torch.is_tensor(X) else X.float()
            scores = model(X_tensor).detach().cpu().numpy()
            scores = np.asarray(scores).reshape(-1)
        pred = int(np.max(scores) > 0.5)
        preds.append(pred)
        trues.append(int(y.item()))
    return preds, trues


def bag_level_accuracy(
    model: MLPClassModelSingleInput,
    bags: List[torch.Tensor],
    labels: List[torch.Tensor],
) -> float:
    preds, trues = bag_level_predictions(model, bags, labels)
    if not trues:
        return float("nan")
    return float(np.mean([p == t for p, t in zip(preds, trues)]))


def instance_level_predictions(
    model: MLPClassModelSingleInput,
    bags: List[torch.Tensor],
    labels: List[torch.Tensor],
) -> Tuple[List[int], List[int]]:
    """
    One prediction per instance: ``score > 0.5``. Each instance's true label is the **bag label**
    (positive bag → all 1, negative bag → all 0).
    """
    preds: List[int] = []
    trues: List[int] = []
    model.eval()
    for X, y in zip(bags, labels):
        bag_label = int(y.item())
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32) if not torch.is_tensor(X) else X.float()
            scores = model(X_tensor).detach().cpu().numpy()
            scores = np.asarray(scores).reshape(-1)
        inst_true = np.full(len(scores), bag_label, dtype=int)
        inst_pred = (scores > 0.5).astype(int)
        trues.extend(inst_true.tolist())
        preds.extend(inst_pred.tolist())
    return preds, trues


def _mean_std_skip_nan(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return m, s


def _export_fold_test_cm_f1_csv(fold_df: pd.DataFrame, out_path: Path) -> None:
    if fold_df.empty:
        return
    _cols = [
        "fold_idx",
        "test_subject",
        "test_accuracy",
        "test_f1_macro",
        "test_f1_class_0",
        "test_f1_class_1",
        "test_cm_tn",
        "test_cm_fp",
        "test_cm_fn",
        "test_cm_tp",
    ]
    fold_test_export = fold_df[_cols].copy()

    def _cm_str_row(r: pd.Series) -> str:
        if r["test_cm_tn"] == "" or r["test_cm_tn"] is None:
            return ""
        return (
            f"[[TN={r['test_cm_tn']}, FP={r['test_cm_fp']}], "
            f"[FN={r['test_cm_fn']}, TP={r['test_cm_tp']}]] "
            f"(rows=true 0/1, cols=pred 0/1)"
        )

    fold_test_export["test_confusion_matrix_str"] = fold_test_export.apply(
        _cm_str_row, axis=1
    )
    fold_test_export.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Wrote {out_path}")


def _window_setup_summary_row(
    window_setup_id: str,
    oversample_train_bags: bool,
    n_folds: int,
    all_test_preds: List[int],
    all_test_labels: List[int],
    fold_test_accs: List[float],
    fold_test_f1_macros: List[float],
    fold_test_f1_class0: List[float],
    fold_test_f1_class1: List[float],
) -> Dict[str, Any]:
    pooled_acc = (
        float(np.mean([p == t for p, t in zip(all_test_preds, all_test_labels)]))
        if all_test_labels
        else float("nan")
    )
    pooled_cm = confusion_matrix(all_test_labels, all_test_preds, labels=[0, 1])
    if pooled_cm.size == 4:
        p_tn, p_fp, p_fn, p_tp = pooled_cm.ravel()
    else:
        p_tn = p_fp = p_fn = p_tp = float("nan")

    acc_mean, acc_std = _mean_std_skip_nan(fold_test_accs)
    f1m_mean, f1m_std = _mean_std_skip_nan(fold_test_f1_macros)

    f1c0_mean, f1c0_std = _mean_std_skip_nan(fold_test_f1_class0)
    f1c1_mean, f1c1_std = _mean_std_skip_nan(fold_test_f1_class1)

    return {
        "window_setup_id": window_setup_id,
        "oversample_train_bags": oversample_train_bags,
        "n_folds": n_folds,
        "pooled_test_accuracy": pooled_acc,
        "pooled_test_cm_tn": int(p_tn) if not (isinstance(p_tn, float) and np.isnan(p_tn)) else "",
        "pooled_test_cm_fp": int(p_fp) if not (isinstance(p_fp, float) and np.isnan(p_fp)) else "",
        "pooled_test_cm_fn": int(p_fn) if not (isinstance(p_fn, float) and np.isnan(p_fn)) else "",
        "pooled_test_cm_tp": int(p_tp) if not (isinstance(p_tp, float) and np.isnan(p_tp)) else "",
        "pooled_test_f1_macro": binary_f1_macro_robust(all_test_labels, all_test_preds)
        if all_test_labels
        else float("nan"),
        "pooled_test_f1_class_0": binary_f1_per_class_or_nan(
            all_test_labels, all_test_preds
        )[0]
        if all_test_labels
        else float("nan"),
        "pooled_test_f1_class_1": binary_f1_per_class_or_nan(
            all_test_labels, all_test_preds
        )[1]
        if all_test_labels
        else float("nan"),
        "mean_fold_test_accuracy": acc_mean,
        "std_fold_test_accuracy": acc_std,
        "mean_fold_test_f1_macro": f1m_mean,
        "std_fold_test_f1_macro": f1m_std,
        "mean_fold_test_f1_class_0": f1c0_mean,
        "std_fold_test_f1_class_0": f1c0_std,
        "mean_fold_test_f1_class_1": f1c1_mean,
        "std_fold_test_f1_class_1": f1c1_std,
    }


def run_loso_one_window_setup(
    window_setup_id: str,
    total_data: pd.DataFrame,
    feature_cols: List[str],
    label_col: str,
    bag_id_cols: List[str],
    input_dim: int,
    setup_out_dir: Path,
    *,
    hidden_dim: Sequence[int],
    dropout_rate: float,
    max_iter: int,
    lr: float,
    l2_coeff: float,
    random_seed: int,
    oversample_train_bags: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    subject_ids = sorted(total_data["subject_id"].unique(), key=lambda x: str(x))
    n_folds = len(subject_ids)

    plots_dir = setup_out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    fold_rows_bag: List[Dict[str, Any]] = []
    fold_rows_inst: List[Dict[str, Any]] = []
    all_test_preds_bag: List[int] = []
    all_test_labels_bag: List[int] = []
    all_test_preds_inst: List[int] = []
    all_test_labels_inst: List[int] = []
    fold_test_accs_bag: List[float] = []
    fold_test_f1_macros_bag: List[float] = []
    fold_test_f1_class0_bag: List[float] = []
    fold_test_f1_class1_bag: List[float] = []
    fold_test_accs_inst: List[float] = []
    fold_test_f1_macros_inst: List[float] = []
    fold_test_f1_class0_inst: List[float] = []
    fold_test_f1_class1_inst: List[float] = []

    for fold_idx, test_sub in enumerate(subject_ids, start=1):
        print(f"[{window_setup_id}] Fold {fold_idx}/{n_folds} | test subject = {test_sub}")
        test_df = total_data[total_data["subject_id"] == test_sub]
        train_val_df = total_data[total_data["subject_id"] != test_sub]

        np.random.seed(int(random_seed) + fold_idx * 10007)
        val_sub = np.random.choice(train_val_df["subject_id"].unique())
        print(f"  val subject = {val_sub}")
        val_df = train_val_df[train_val_df["subject_id"] == val_sub]
        train_df = train_val_df[train_val_df["subject_id"] != val_sub]

        filler = tls.FeatureFillMapper()
        train_df = filler.fit_transform(train_df.copy(), feature_cols)
        val_df = filler.transform(val_df.copy(), feature_cols)
        test_df = filler.transform(test_df.copy(), feature_cols)
        scaler = filler._scaler

        if oversample_train_bags:
            train_df = oversample_bags_train_dataframe(
                train_df,
                label_col,
                bag_id_cols,
                random_state=int(random_seed) + fold_idx * 7919,
            )

        train_set = MILBagDataset(train_df, feature_cols, label_col, bag_id_cols)
        val_set = MILBagDataset(val_df, feature_cols, label_col, bag_id_cols)
        test_set = MILBagDataset(test_df, feature_cols, label_col, bag_id_cols)

        model, _, train_losses, val_losses = train_mi_mlp(
            train_set.bags,
            train_set.labels,
            val_set.bags,
            val_set.labels,
            max_iter=max_iter,
            lr=lr,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout_rate=dropout_rate,
            l2_coeff=l2_coeff,
            random_seed=random_seed + fold_idx,
        )
        plot_and_save_loss_curves(
            train_losses, val_losses, test_sub, val_sub, str(plots_dir)
        )

        train_acc = bag_level_accuracy(model, train_set.bags, train_set.labels)
        val_acc = bag_level_accuracy(model, val_set.bags, val_set.labels)
        test_preds, test_trues = bag_level_predictions(
            model, test_set.bags, test_set.labels
        )
        test_acc = (
            float(np.mean([p == t for p, t in zip(test_preds, test_trues)]))
            if test_trues
            else float("nan")
        )

        f1_macro = binary_f1_macro_robust(test_trues, test_preds)
        f1_c0, f1_c1 = binary_f1_per_class_or_nan(test_trues, test_preds)
        cm = confusion_matrix(test_trues, test_preds, labels=[0, 1])
        if cm.size == 4:
            tn, fp, fn, tp = cm.ravel()
        else:
            tn = fp = fn = tp = float("nan")

        inst_preds, inst_trues = instance_level_predictions(
            model, test_set.bags, test_set.labels
        )
        test_acc_i = (
            float(np.mean([p == t for p, t in zip(inst_preds, inst_trues)]))
            if inst_trues
            else float("nan")
        )
        f1_macro_i = binary_f1_macro_robust(inst_trues, inst_preds)
        f1_c0_i, f1_c1_i = binary_f1_per_class_or_nan(inst_trues, inst_preds)
        cm_i = confusion_matrix(inst_trues, inst_preds, labels=[0, 1])
        if cm_i.size == 4:
            tn_i, fp_i, fn_i, tp_i = cm_i.ravel()
        else:
            tn_i = fp_i = fn_i = tp_i = float("nan")

        fold_dir = setup_out_dir / f"fold_subject_{test_sub}"
        model_path = fold_dir / MODEL_FILENAME
        save_fold_checkpoint(
            model_path,
            model,
            scaler,
            feature_cols,
            hidden_dim,
            dropout_rate,
        )
        print(f"  saved model -> {model_path}")

        fold_rows_bag.append(
            {
                "window_setup_id": window_setup_id,
                "fold_idx": fold_idx,
                "oversample_train_bags": oversample_train_bags,
                "test_subject": test_sub,
                "val_subject": val_sub,
                "train_accuracy": train_acc,
                "val_accuracy": val_acc,
                "test_accuracy": test_acc,
                "test_f1_macro": f1_macro,
                "test_f1_class_0": f1_c0,
                "test_f1_class_1": f1_c1,
                "test_cm_tn": int(tn) if not np.isnan(tn) else "",
                "test_cm_fp": int(fp) if not np.isnan(fp) else "",
                "test_cm_fn": int(fn) if not np.isnan(fn) else "",
                "test_cm_tp": int(tp) if not np.isnan(tp) else "",
                "model_path": str(model_path.resolve()),
            }
        )
        fold_rows_inst.append(
            {
                "window_setup_id": window_setup_id,
                "fold_idx": fold_idx,
                "oversample_train_bags": oversample_train_bags,
                "test_subject": test_sub,
                "val_subject": val_sub,
                "test_accuracy": test_acc_i,
                "test_f1_macro": f1_macro_i,
                "test_f1_class_0": f1_c0_i,
                "test_f1_class_1": f1_c1_i,
                "test_cm_tn": int(tn_i) if not np.isnan(tn_i) else "",
                "test_cm_fp": int(fp_i) if not np.isnan(fp_i) else "",
                "test_cm_fn": int(fn_i) if not np.isnan(fn_i) else "",
                "test_cm_tp": int(tp_i) if not np.isnan(tp_i) else "",
                "model_path": str(model_path.resolve()),
            }
        )
        all_test_preds_bag.extend(test_preds)
        all_test_labels_bag.extend(test_trues)
        all_test_preds_inst.extend(inst_preds)
        all_test_labels_inst.extend(inst_trues)
        fold_test_accs_bag.append(test_acc)
        fold_test_f1_macros_bag.append(f1_macro)
        fold_test_f1_class0_bag.append(f1_c0)
        fold_test_f1_class1_bag.append(f1_c1)
        fold_test_accs_inst.append(test_acc_i)
        fold_test_f1_macros_inst.append(f1_macro_i)
        fold_test_f1_class0_inst.append(f1_c0_i)
        fold_test_f1_class1_inst.append(f1_c1_i)

    fold_df_bag = pd.DataFrame(fold_rows_bag)
    fold_df_inst = pd.DataFrame(fold_rows_inst)

    if not fold_df_bag.empty:
        _export_fold_test_cm_f1_csv(
            fold_df_bag, setup_out_dir / FOLD_TEST_CM_F1_BAG_CSV
        )
    if not fold_df_inst.empty:
        _export_fold_test_cm_f1_csv(
            fold_df_inst, setup_out_dir / FOLD_TEST_CM_F1_INSTANCE_CSV
        )

    summary_bag = _window_setup_summary_row(
        window_setup_id,
        oversample_train_bags,
        n_folds,
        all_test_preds_bag,
        all_test_labels_bag,
        fold_test_accs_bag,
        fold_test_f1_macros_bag,
        fold_test_f1_class0_bag,
        fold_test_f1_class1_bag,
    )
    summary_inst = _window_setup_summary_row(
        window_setup_id,
        oversample_train_bags,
        n_folds,
        all_test_preds_inst,
        all_test_labels_inst,
        fold_test_accs_inst,
        fold_test_f1_macros_inst,
        fold_test_f1_class0_inst,
        fold_test_f1_class1_inst,
    )

    pooled_cm_bag = confusion_matrix(
        all_test_labels_bag, all_test_preds_bag, labels=[0, 1]
    )
    pooled_cm_inst = confusion_matrix(
        all_test_labels_inst, all_test_preds_inst, labels=[0, 1]
    )
    print(
        f"\n[{window_setup_id}] **bag** pooled acc={summary_bag['pooled_test_accuracy']:.4f} | "
        f"mean±std fold acc={summary_bag['mean_fold_test_accuracy']:.4f}±{summary_bag['std_fold_test_accuracy']:.4f} | "
        f"F1 macro={summary_bag['mean_fold_test_f1_macro']:.4f}±{summary_bag['std_fold_test_f1_macro']:.4f} | "
        f"F1 c0={summary_bag['mean_fold_test_f1_class_0']:.4f}±{summary_bag['std_fold_test_f1_class_0']:.4f} | "
        f"F1 c1={summary_bag['mean_fold_test_f1_class_1']:.4f}±{summary_bag['std_fold_test_f1_class_1']:.4f}"
    )
    print(f"Pooled CM (bag):\n{pooled_cm_bag}")
    print(
        f"[{window_setup_id}] **instance** pooled acc={summary_inst['pooled_test_accuracy']:.4f} | "
        f"mean±std fold acc={summary_inst['mean_fold_test_accuracy']:.4f}±{summary_inst['std_fold_test_accuracy']:.4f} | "
        f"F1 macro={summary_inst['mean_fold_test_f1_macro']:.4f}±{summary_inst['std_fold_test_f1_macro']:.4f} | "
        f"F1 c0={summary_inst['mean_fold_test_f1_class_0']:.4f}±{summary_inst['std_fold_test_f1_class_0']:.4f} | "
        f"F1 c1={summary_inst['mean_fold_test_f1_class_1']:.4f}±{summary_inst['std_fold_test_f1_class_1']:.4f}"
    )
    print(f"Pooled CM (instance):\n{pooled_cm_inst}")

    return fold_df_bag, fold_df_inst, summary_bag, summary_inst


def main() -> None:
    oversample = OVERSAMPLE_TRAIN_BAGS
    out_subdir = OUTPUT_SUBDIR + ("_oversample" if oversample else "")
    base_out = tls.PROJECT_ROOT / "outputs" / "FoG_dataset_outputs" / out_subdir
    base_out.mkdir(parents=True, exist_ok=True)

    print(f"OVERSAMPLE_TRAIN_BAGS={oversample} -> {base_out}")

    summary_rows_bag: List[Dict[str, Any]] = []
    summary_rows_inst: List[Dict[str, Any]] = []

    for window_setup_id in tls.MULTI_WINDOW_SETUP_IDS:
        setup_dir = tls.MULTI_WINDOW_FEATURES_ROOT / window_setup_id
        if not setup_dir.is_dir():
            print(f"[skip] no folder: {setup_dir}")
            continue

        try:
            csv_path = tls.find_turn_features_csv(setup_dir)
        except FileNotFoundError as e:
            print(f"[skip] {window_setup_id}: {e}")
            continue

        raw_df = tls.load_multi_window_turn_features_csv(csv_path)
        meta_drop = ["participant", "session", "turn_id", "fof_score", "fof_group"]
        total_data, feature_cols = tls.numeric_feature_frame(
            raw_df, tls.LABEL_BINARY, meta_drop
        )
        input_dim = len(feature_cols)
        print(
            f"\n========== {window_setup_id} | {len(total_data)} rows, {input_dim} feats =========="
        )

        setup_out_dir = base_out / window_setup_id
        setup_out_dir.mkdir(parents=True, exist_ok=True)

        fold_df_bag, fold_df_inst, summary_bag, summary_inst = run_loso_one_window_setup(
            window_setup_id,
            total_data,
            feature_cols,
            tls.LABEL_BINARY,
            ["subject_id", "session_number"],
            input_dim,
            setup_out_dir,
            hidden_dim=HIDDEN_DIM,
            dropout_rate=DROPOUT_RATE,
            max_iter=MAX_ITER,
            lr=LEARNING_RATE,
            l2_coeff=L2_COEFF,
            random_seed=RANDOM_SEED,
            oversample_train_bags=oversample,
        )

        fold_csv_bag = setup_out_dir / FOLD_METRICS_BAG_CSV
        fold_df_bag.to_csv(fold_csv_bag, index=False, encoding="utf-8")
        print(f"Wrote {fold_csv_bag}")
        fold_csv_inst = setup_out_dir / FOLD_METRICS_INSTANCE_CSV
        fold_df_inst.to_csv(fold_csv_inst, index=False, encoding="utf-8")
        print(f"Wrote {fold_csv_inst}")
        summary_rows_bag.append(summary_bag)
        summary_rows_inst.append(summary_inst)

    if summary_rows_bag:
        summary_path_bag = base_out / SUMMARY_BAG_CSV
        pd.DataFrame(summary_rows_bag).to_csv(
            summary_path_bag, index=False, encoding="utf-8"
        )
        print(f"\nWrote summary (bag): {summary_path_bag}")
    if summary_rows_inst:
        summary_path_inst = base_out / SUMMARY_INSTANCE_CSV
        pd.DataFrame(summary_rows_inst).to_csv(
            summary_path_inst, index=False, encoding="utf-8"
        )
        print(f"Wrote summary (instance): {summary_path_inst}")
    if not summary_rows_bag and not summary_rows_inst:
        print("\n[warn] no window setups ran; no summary CSVs.")

    print(f"\nDone. Root: {base_out}")


if __name__ == "__main__":
    main()
