import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from glob import glob
from pathlib import Path
from scipy.signal import butter, filtfilt

# Project root (works regardless of cwd when running this script)
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.tools import apply_acc_g_to_ms2
from algorithms.turn_detection import turn_detection_algorithms as alg
from utils.movement_complexity_features import compute_vaf_avg_over_repeats
from utils.FeatureExtractor import FeatureExtractor

# =========================
# Paths and global settings
# =========================
dataset_dir = project_root / "datasets" / "Public_FoG_dataset"
imu_dir = dataset_dir / "IMU"
meta_data_path = dataset_dir / "PDFEinfo.csv"
sample_frequency = 128
intra_turn_threshold = 3

# Channels
raw_list = ['Time [s]', 'ACC ML [g]', 'ACC AP [g]', 'ACC SI [g]',
            'GYR ML [deg/s]', 'GYR AP [deg/s]', 'GYR SI [deg/s]']
rename_list = ['timestamp', 'ax', 'ay', 'az', 'gx', 'gy', 'gz']
channel_names = ['ax', 'ay', 'az', 'gx', 'gy', 'gz']
# CSV ACC columns are in g; use SI acceleration (m/s²) for features / NMF input (apply_acc_g_to_ms2)

# Output: same tree as SampEn / movecomplex scripts under FoG_dataset_outputs
base_save_dir = (
    project_root
    / "outputs"
    / "FoG_dataset_outputs"
    / "analysis"
    / "feature analysis"
    / "movecomplex_optimal_parameter"
    / "VAF_rank_v2"
)
base_save_dir.mkdir(parents=True, exist_ok=True)

# NMF settings
ranks_to_test = [1, 2, 3, 4, 5, 6]
n_repeats = 5   # average across random initializations

# -------------------------
# Optional filter (unused)
# -------------------------
def butterworth_lowpass_filter(data, cutoff, fs, order=4):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low')
    return filtfilt(b, a, data)


# ``compute_vaf_avg_over_repeats`` lives in ``utils.movement_complexity_features`` (shared with
# ``FA_multi_window_turn_features.py``).

# =================
# Load meta data
# =================
meta_data = pd.read_csv(meta_data_path)

# (Optional) keep for compatibility
Extractor = FeatureExtractor()
Extractor.AddDevice({"name": "Accelerometer", "tab": ["ax", "ay", "az"]})
Extractor.AddDevice({"name": "Gyroscope",     "tab": ["gx", "gy", "gz"]})
if hasattr(Extractor, "set_sampling_rate"):
    try:
        Extractor.set_sampling_rate(sample_frequency)
    except Exception:
        pass

# -----------------------------------------
# Small helpers for grouping/plot aesthetics
# -----------------------------------------
def fes_to_group(score):
    return 'Low FoF' if int(score) < 23 else 'High FoF'

def autoscale_y(vals, floor=0.0, ceil=1.02):
    """Return sensible y-lims given a 1D array."""
    if vals.size == 0:
        return (0, 1.02)
    vmin, vmax = float(vals.min()), float(vals.max())
    pad = (vmax - vmin) * 0.1 if vmax > vmin else 0.05
    return (max(floor, vmin - pad), min(ceil, vmax + pad))

# =========================
# TURN-LEVEL PIPELINE
# =========================
def run_turn_level():
    save_dir = base_save_dir / "turn_level"
    save_dir.mkdir(parents=True, exist_ok=True)

    # ---- compute per-turn mean VAF (repeats-averaged) ----
    turn_rows = []
    for id_name in meta_data['ID'].unique():
        participant = id_name[-2:]
        parti_files = glob(str(imu_dir / f"SUB{participant}_[0-9]*.txt"))
        for file in parti_files:
            session_number = int(os.path.basename(file).split('_')[1].split('.')[0])
            session_data = pd.read_csv(file, delimiter='\t')
    
            imu_data = session_data[raw_list].copy()
            imu_data.columns = rename_list
            apply_acc_g_to_ms2(imu_data)
            imu_data['dt'] = imu_data['timestamp'].diff().fillna(0)
    
            # group label
            score = meta_data.loc[
                meta_data['ID'] == f'PDFE{participant}',
                f'Session {session_number} - FES-I (score)'
            ].values[0]
            fof_group = fes_to_group(score)
    
            # detect turns
            turns, _, _ = alg.detect_turns_benchmark_adjusted_v1(
                imu_data, sample_frequency, intra_turn_threshold
            )
    
            # per turn × rank
            for turn_idx, (t0, t1) in enumerate(turns, start=1):
                seg = imu_data[(imu_data['timestamp'] >= t0) & (imu_data['timestamp'] <= t1)]
                if seg.empty:
                    continue
                X_turn = seg[channel_names].astype(float).to_numpy()
                for r in ranks_to_test:
                    vaf_mean = compute_vaf_avg_over_repeats(X_turn, rank=r, n_repeats=n_repeats)
                    turn_rows.append({
                        'participant': participant,
                        'session': session_number,
                        'turn_id': turn_idx,
                        'rank': r,
                        'fof_score': int(score),
                        'fof_group': fof_group,
                        'vaf': vaf_mean
                    })
    
    # ---- save turn table ----
    df_turn_vaf = pd.DataFrame(turn_rows)
    turn_csv = save_dir / "turn_level_vaf_rank1to6.csv"
    df_turn_vaf.to_csv(turn_csv, index=False)
    print(f"[TURN] saved table -> {turn_csv}")

    # ---- aggregate to participant-level means (for plotting like the paper) ----
    # df_turn_vaf = pd.read_csv(base_save_dir / "turn_level" / "turn_level_vaf_rank1to6.csv")
    df_part = (
        df_turn_vaf.groupby(['participant', 'fof_group', 'rank'], as_index=False)['vaf']
        .mean()
        .rename(columns={'vaf': 'vaf_turn_mean'})
    )

    # ---- overview paired boxplots + elbow ----
    fig_path = save_dir / "vaf_boxplot_by_rank_low_vs_high_TURN.png"
    _plot_overview_with_elbow(df_part, ranks_to_test, str(fig_path),
                              value_col='vaf_turn_mean',
                              y_label=f'Mean VAF (repeat n={n_repeats}) per turn',
                              title='VAF (Low vs High FoF) across ranks - turn level')

    # ---- per-rank figures (auto y) ----
    out_dir = save_dir / "per_rank_boxplots"
    out_dir.mkdir(parents=True, exist_ok=True)
    _plot_per_rank_pairs(df_part, ranks_to_test, str(out_dir),
                         value_col='vaf_turn_mean',
                         y_label=f'Mean VAF (repeat n={n_repeats}) per turn',
                         fname_suffix='_turn')

# =========================
# SESSION-LEVEL PIPELINE
# (recompute from full session signals)
# =========================
def run_session_level():
    save_dir = base_save_dir / "session_level"
    save_dir.mkdir(parents=True, exist_ok=True)

    # ---- compute per-session mean VAF directly from full session data ----
    # For each participant-session, build X_session (all samples × channels),
    # then compute mean VAF per rank by averaging across NMF initializations.
    sess_rows = []
    for id_name in meta_data['ID'].unique():
        participant = id_name[-2:]
        parti_files = glob(str(imu_dir / f"SUB{participant}_[0-9]*.txt"))
        for file in parti_files:
            session_number = int(os.path.basename(file).split('_')[1].split('.')[0])
            session_data = pd.read_csv(file, delimiter='\t')
    
            imu_data = session_data[raw_list].copy()
            imu_data.columns = rename_list
            apply_acc_g_to_ms2(imu_data)
            imu_data['dt'] = imu_data['timestamp'].diff().fillna(0)
    
            # group label
            score = meta_data.loc[
                meta_data['ID'] == f'PDFE{participant}',
                f'Session {session_number} - FES-I (score)'
            ].values[0]
            fof_group = fes_to_group(score)
    
            # full session matrix (T × C)
            X_session = imu_data[channel_names].astype(float).to_numpy()
    
            # compute mean VAF per rank directly from the whole session signals
            for r in ranks_to_test:
                vaf_mean = compute_vaf_avg_over_repeats(X_session, rank=r, n_repeats=n_repeats)
                sess_rows.append({
                    'participant': participant,
                    'session': session_number,
                    'rank': r,
                    'fof_score': int(score),
                    'fof_group': fof_group,
                    'vaf': vaf_mean
                })
    
    # ---- save session table ----
    df_session_vaf = pd.DataFrame(sess_rows)
    sess_csv = save_dir / "session_level_vaf_rank1to6.csv"
    df_session_vaf.to_csv(sess_csv, index=False)
    print(f"[SESSION] saved table -> {sess_csv}")

    # ---- aggregate to participant-level means across sessions (optional, for comparability) ----
    sess_csv = save_dir / "session_level_vaf_rank1to6.csv"
    # df_session_vaf = pd.read_csv(sess_csv)
    df_part = (
        df_session_vaf.groupby(['participant', 'fof_group', 'rank'], as_index=False)['vaf']
        .mean()
        .rename(columns={'vaf': 'vaf_session_mean'})
    )

    # ---- overview paired boxplots + elbow (means of session VAFs) ----
    fig_path = save_dir / "vaf_boxplot_by_rank_low_vs_high_SESSION.png"
    _plot_overview_with_elbow(df_part, ranks_to_test, str(fig_path),
                              value_col='vaf_session_mean',
                              y_label=f'Mean VAF (repeat n={n_repeats}) per session',
                              title='VAF (Low vs High FoF) across ranks - session level')

    # ---- per-rank figures (auto y) ----
    out_dir = save_dir / "per_rank_boxplots"
    out_dir.mkdir(parents=True, exist_ok=True)
    _plot_per_rank_pairs(df_part, ranks_to_test, str(out_dir),
                         value_col='vaf_session_mean',
                         y_label=f'Mean VAF (repeat n={n_repeats}) per session',
                         fname_suffix='_SESSION')

# ===========================================================
# Plot helpers (shared)
# ===========================================================
def _plot_overview_with_elbow(df_part, ranks, out_path, value_col, y_label, title):
    """
    Draw paired Low/High FoF boxplots for each rank and overlay an elbow curve
    (mean ± SD across all participants at each rank).
    """
    plt.figure(figsize=(12, 6), dpi=150)

    width = 0.35
    gap = 0.30
    positions_low, positions_high, xticks, xticklabels = [], [], [], []

    for i, r in enumerate(ranks):
        base = i * (2*width + gap)
        positions_low.append(base)
        positions_high.append(base + width)
        xticks.append(base + width / 2.0)
        xticklabels.append(f"Rank {r}")

    # collect values
    low_data = [df_part[(df_part['rank'] == r) & (df_part['fof_group'] == 'Low FoF')][value_col].values
                for r in ranks]
    high_data = [df_part[(df_part['rank'] == r) & (df_part['fof_group'] == 'High FoF')][value_col].values
                 for r in ranks]

    # draw boxes
    for pos, vals in zip(positions_low, low_data):
        if len(vals) > 0:
            plt.boxplot(vals, positions=[pos], widths=width, patch_artist=True,
                        boxprops=dict(facecolor="skyblue"), medianprops=dict(color="black"))
    for pos, vals in zip(positions_high, high_data):
        if len(vals) > 0:
            plt.boxplot(vals, positions=[pos], widths=width, patch_artist=True,
                        boxprops=dict(facecolor="salmon"), medianprops=dict(color="black"))

    # elbow (all participants across both groups at each rank)
    elbow_means, elbow_stds = [], []
    for r in ranks:
        vals_r = df_part[df_part['rank'] == r][value_col].values
        elbow_means.append(np.mean(vals_r) if len(vals_r) > 0 else np.nan)
        elbow_stds.append(np.std(vals_r, ddof=1) if len(vals_r) > 1 else 0.0)

    plt.errorbar(xticks, elbow_means, yerr=elbow_stds, fmt='-o', capsize=4,
                 linewidth=2, label='Elbow (mean ± SD)', zorder=5)

    plt.xticks(xticks, xticklabels)
    plt.ylabel(y_label)
    plt.title(title)
    plt.plot([], [], color="skyblue", label="Low FoF")
    plt.plot([], [], color="salmon", label="High FoF")
    plt.legend(loc="lower right")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.show()
    print(f"saved overview -> {out_path}")

def _plot_per_rank_pairs(df_part, ranks, out_dir, value_col, y_label, fname_suffix):
    """
    Draw and save one Low vs High FoF boxplot per rank, with auto y-limits
    and a single-rank elbow marker (mean ± SD across both groups).
    """
    for r in ranks:
        vals_low = df_part[(df_part['rank'] == r) & (df_part['fof_group'] == 'Low FoF')][value_col].values
        vals_high = df_part[(df_part['rank'] == r) & (df_part['fof_group'] == 'High FoF')][value_col].values
        vals_all = np.concatenate([vals_low, vals_high]) if vals_low.size + vals_high.size > 0 else np.array([])

        plt.figure(figsize=(4.8, 5.2), dpi=150)
        plt.boxplot(vals_low, positions=[0], widths=0.6, patch_artist=True,
                    boxprops=dict(facecolor="skyblue"), medianprops=dict(color="black"))
        plt.boxplot(vals_high, positions=[1], widths=0.6, patch_artist=True,
                    boxprops=dict(facecolor="salmon"), medianprops=dict(color="black"))

        # elbow marker for this rank
        if vals_all.size > 0:
            mean_r = float(np.mean(vals_all))
            std_r = float(np.std(vals_all, ddof=1)) if vals_all.size > 1 else 0.0
            plt.errorbar([0.5], [mean_r], yerr=[std_r], fmt='o', capsize=4, linewidth=2, zorder=5)

        plt.xticks([0, 1], ["Low FoF", "High FoF"])
        ymin, ymax = autoscale_y(vals_all)
        plt.ylim([ymin, ymax])
        plt.ylabel(y_label)
        plt.title(f"VAF boxplot by FoF (Rank {r}){fname_suffix}")
        plt.grid(axis="y", linestyle="--", alpha=0.6)

        out_path = os.path.join(out_dir, f"vaf_boxplot_rank{r}{fname_suffix}.png")
        plt.tight_layout()
        plt.savefig(out_path)
        plt.show()
        print(f"saved per-rank -> {out_path}")

# ================
# CHOOSE WHAT TO RUN
# ================
if __name__ == "__main__":
    RUN_TURN = True  # set True to run turn-level pipeline
    RUN_SESSION = True    # set True to run session-level pipeline

    if RUN_TURN:
        run_turn_level()
    if RUN_SESSION:
        run_session_level()
