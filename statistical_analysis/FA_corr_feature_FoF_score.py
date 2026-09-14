import sys
import math
import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
import re

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.corr_fof import compute_turn_correlations_core
from utils.feature_fill import (
    CURRENT_ONLY_DIR,
    load_current_only_turn_features_for_stats,
    numeric_feature_columns,
)

# ==== Options ====
# True: read feature category CSV, merge Category column, save WITH_CATEGORY table + heatmaps + per-category plots.
# False: only compute Spearman vs FoF for all numeric features and save one correlation table (no plots).
USE_CATEGORY_AND_PLOTS = False

# ==== File paths ====
outputs_base = project_root / "outputs"
stats_out_dir = outputs_base / "statistical_analysis"
phase_plane_feat_name = "phase_plane_turn_features"
signal_feat_name = "session_turn_features"
feat_folder_name = os.getenv("FA_CORR_FEATURE_FOLDER", "current_only").strip() or "current_only"
input_csv_override = os.getenv("FA_CORR_INPUT_CSV", "").strip()
instance_type = os.getenv("FA_CORR_INSTANCE_TYPE", "turn").strip() or "turn"

FEATURE_ROOTS = {
    "current_only": CURRENT_ONLY_DIR,
    phase_plane_feat_name: outputs_base / "phase_plane_turn_features",
    signal_feat_name: outputs_base / "session_turn_features",
}
root_path = FEATURE_ROOTS.get(feat_folder_name)
if root_path is None:
    feature_dirs = list(outputs_base.glob(f"{feat_folder_name}*"))
    if not feature_dirs:
        raise FileNotFoundError(
            f"No directory matching '{feat_folder_name}*' found under {outputs_base}"
        )
    root_path = max(feature_dirs, key=lambda p: p.stat().st_mtime)

use_current_only = feat_folder_name == "current_only" and not input_csv_override
feat_cate_csv_path = root_path / "feature_categories.csv"
if feat_folder_name == phase_plane_feat_name:
    feat_cate_csv_path = root_path / "feature_categories.csv"
    turn_csv_path = root_path / "turn_features_raw_signal.csv"
elif feat_folder_name == signal_feat_name:
    feat_cate_csv_path = root_path / "turn_instance_feature_categories.csv"
    turn_csv_path = root_path / "turn_features.csv"
else:
    turn_csv_path = None

if input_csv_override:
    turn_csv_path = root_path / input_csv_override

# ==== Output folder ====
corr_output_subdir = os.getenv("FA_CORR_OUTPUT_SUBDIR", "").strip()
if corr_output_subdir:
    corr_output_dir = root_path / corr_output_subdir
elif use_current_only:
    corr_output_dir = stats_out_dir / "turn_feature_correlation_results"
else:
    corr_output_dir = root_path / "feature_correlation_results"
corr_output_dir.mkdir(parents=True, exist_ok=True)

cate_output_dir = corr_output_dir.parent / "categorized_turn_corr"

# ==== Columns to exclude from correlation computation ====
exclude_cols_turn = [
    "participant",
    "session",
    "fof_score",
    "fof_group",
    "turn_id",
    "n_turns",
    "selected_turn_id",
    "window_duration",
]


def sanitize_filename(name: str) -> str:
    """Replace characters that are unsafe for filenames (/, \, :, *, ?, ", <, >, |, and spaces)."""
    return re.sub(r'[\\/:"*?<>| ]+', "_", name).strip("_")


def _make_signif_grid(values, labels, pvals, ncols=3):
    """
    Arrange vectors (values, labels, pvals) into a 2D grid with ncols columns.
    Returns:
        mat_vals  : 2D array of coefficients for heatmap
        mat_annot : 2D array of annotation strings
    """
    n = len(values)
    if n == 0:
        return np.zeros((1, 1)), np.array([["No significant features"]], dtype=object)

    nrows = math.ceil(n / ncols)
    mat_vals = np.full((nrows, ncols), np.nan, dtype=float)
    mat_annot = np.full((nrows, ncols), "", dtype=object)

    idx = 0
    for c in range(ncols):
        for r in range(nrows):
            if idx >= n:
                break
            v, lb, pv = values[idx], labels[idx], pvals[idx]
            mat_vals[r, c] = v
            mat_annot[r, c] = f"{lb}\nρ={v:.2f}\np={pv:.3g}"
            idx += 1
    return mat_vals, mat_annot


def save_all_features_corr_table(corr_df, instance_type, out_dir, alpha_corr):
    """Save full correlation table only (no Category column)."""
    csv_path = out_dir / f"{instance_type}_feature_correlation_all_features.csv"
    corr_df.to_csv(str(csv_path), index=False)
    print(f"[Saved] {instance_type} level → all-feature correlation table: {csv_path}")
    print(
        f"  (n features = {len(corr_df)}, raw α = 0.05 significant = "
        f"{corr_df['Is_significant_0.05'].sum()}, Bonferroni α = {alpha_corr:.3g}, "
        f"significant count = {corr_df[f'Is_significant_{alpha_corr:.3g}'].sum()})"
    )


def compute_turn_correlations_with_categories(df_turn, feat_cate_csv, instance_type,
                                              exclude_cols, alpha=0.05, ncols=3):
    """
    Compute Spearman correlation & p-value for each feature vs FoF score (turn level),
    then merge with feature_categories.csv to attach Category.
    Saves ONE CSV with significance flag (Bonferroni corrected).
    Returns the merged correlation DataFrame.
    """
    corr_df, alpha_corr, feature_cols = compute_turn_correlations_core(df_turn, exclude_cols, alpha=alpha)

    cate_df = pd.read_csv(str(feat_cate_csv))
    cate_df = cate_df.rename(columns={
        'feature_name': 'Feature',
        'category': 'Category'
    })
    merged = corr_df.merge(cate_df[['Feature', 'Category']], on='Feature', how='left')

    csv_path = corr_output_dir / f"{instance_type}_feature_correlation_WITH_CATEGORY.csv"
    merged.to_csv(str(csv_path), index=False)
    print(f"[Saved] {instance_type} level → table: {csv_path}")

    sig_df = merged[merged[f'Is_significant_{alpha_corr:.3g}']].copy()
    sig_df.sort_values(by='Spearman_coeff', key=lambda s: np.abs(s), ascending=False, inplace=True)

    sig_vals = sig_df['Spearman_coeff'].tolist()
    sig_labels = sig_df['Feature'].tolist()
    sig_pvals = sig_df['p_value'].tolist()

    mat_vals, mat_annot = _make_signif_grid(sig_vals, sig_labels, sig_pvals, ncols=ncols)
    max_label_len = max([len(l) for l in sig_labels], default=10)
    col_width = max(3.0, max_label_len * 0.12)
    fig_w = max(4, ncols * col_width)
    fig_h = max(3, mat_vals.shape[0] * 0.8 + 1)

    plt.figure(figsize=(fig_w, fig_h), dpi=150)
    ax = sns.heatmap(
        mat_vals,
        annot=mat_annot,
        fmt='',
        cmap="coolwarm",
        center=0,
        cbar_kws={'label': 'Spearman coeff'},
        linewidths=0.5,
        linecolor='gray',
        annot_kws={"size": 9, "ha": "center", "va": "center"}
    )
    ax.set_xticks([])
    ax.set_yticks([])
    plt.title(
        f"Total features tested: {len(feature_cols)}, Significant features: {len(sig_labels)}\n"
        f"FoF score vs Features ({instance_type} level)\n"
        f"Only significant (p < {alpha_corr:.3g}, Bonferroni)",
        fontsize=12
    )
    plt.tight_layout(rect=[0, 0, 1, 1])
    heatmap_path = corr_output_dir / f"{instance_type}_feature_correlation_heatmap_SIGNIFICANT_grid.png"
    plt.savefig(str(heatmap_path), dpi=300)
    plt.close()
    print(f"[Saved] {instance_type} level → heatmap: {heatmap_path}")

    return merged, alpha_corr


def plot_significant_by_category(corr_df: pd.DataFrame,
                                 instance_type: str,
                                 out_dir=None,
                                 alpha_corr: float = 0.05,
                                 ncols: int = 3):
    """
    Plot significant features grouped by 'Category'.
    One heatmap per category, arranged as ncols columns grid.
    """
    if out_dir is None:
        out_dir = corr_output_dir
    out_dir = Path(out_dir)
    corr_df = corr_df.copy()
    corr_df["__is_sig__"] = corr_df["p_value"] < alpha_corr

    categories = sorted(corr_df["Category"].dropna().unique())

    for cat in categories:
        sub = corr_df[corr_df["Category"] == cat].copy()
        total_cnt = len(sub)

        sig_sub = sub[sub["__is_sig__"]].copy().sort_values(
            by="Spearman_coeff", key=lambda s: np.abs(s), ascending=False
        )
        sig_cnt = len(sig_sub)

        sig_vals = sig_sub['Spearman_coeff'].tolist()
        sig_labels = sig_sub['Feature'].tolist()
        sig_pvals = sig_sub['p_value'].tolist()
        mat_vals, mat_annot = _make_signif_grid(sig_vals, sig_labels, sig_pvals, ncols=ncols)

        max_label_len = max([len(l) for l in sig_labels], default=10)
        col_width = max(3.0, max_label_len * 0.12)
        fig_w = max(4, ncols * col_width)
        fig_h = max(3.5, mat_vals.shape[0] * 0.9 + 1.2)

        plt.figure(figsize=(fig_w, fig_h), dpi=150, constrained_layout=True)
        ax = sns.heatmap(
            mat_vals,
            annot=mat_annot,
            fmt='',
            cmap="coolwarm",
            center=0,
            cbar_kws={'label': 'Spearman coeff'},
            linewidths=0.5,
            linecolor='gray',
            annot_kws={"size": 12, "ha": "center", "va": "center"}
        )
        ax.set_xticks([])
        ax.set_yticks([])

        plt.title(
            f"Category: {cat} | Total features: {total_cnt}, Significant: {sig_cnt}\n"
            f"FoF score vs {cat} features ({instance_type} level)\n"
            f"Only significant (p < {alpha_corr:.3g}, Bonferroni)",
            fontsize=14, pad=12
        )

        fname = f"{instance_type}_feat_corr_{sanitize_filename(cat)}_SIGNIFICANT_grid.png"
        out_path = Path(out_dir) / fname
        plt.savefig(str(out_path), dpi=300)
        plt.close()

        print(f"[Saved] {instance_type} level → category {cat} heatmap: {out_path}")


# ==== Read CSV data ====
if use_current_only:
    turn_csv_path, df_turns = load_current_only_turn_features_for_stats()
    print(f"Reading features from: {turn_csv_path} (dropped window_duration; NaNs left as true missing)")
    corr_feature_cols = numeric_feature_columns(df_turns)
else:
    if turn_csv_path is None or not Path(turn_csv_path).is_file():
        raise FileNotFoundError(f"Feature CSV not found for folder {feat_folder_name!r}: {turn_csv_path}")
    print(f"Reading features from: {turn_csv_path}")
    df_turns = pd.read_csv(str(turn_csv_path))
    corr_feature_cols = None

if USE_CATEGORY_AND_PLOTS:
    if not feat_cate_csv_path.is_file():
        raise FileNotFoundError(
            f"USE_CATEGORY_AND_PLOTS=True but category file not found: {feat_cate_csv_path}"
        )
    cate_output_dir.mkdir(parents=True, exist_ok=True)
    corr_merged, alpha_corr_used = compute_turn_correlations_with_categories(
        df_turns, feat_cate_csv_path, instance_type, exclude_cols_turn, alpha=0.05, ncols=3
    )
    plot_significant_by_category(
        corr_merged, instance_type=instance_type,
        out_dir=cate_output_dir, alpha_corr=alpha_corr_used, ncols=3
    )
else:
    corr_df, alpha_corr_used, _ = compute_turn_correlations_core(
        df_turns, exclude_cols_turn, alpha=0.05, feature_cols=corr_feature_cols
    )
    save_all_features_corr_table(corr_df, instance_type, corr_output_dir, alpha_corr_used)

print("All correlation results generated.")
