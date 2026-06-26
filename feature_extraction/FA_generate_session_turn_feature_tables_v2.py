"""
Turn-level features only. Sample entropy per turn uses the same five-block stitched segment as
``sampen_all_turns_five_block_repetition.py`` (``duplicate_seg_shifted_n_blocks``, N_BLOCKS=5),
with m=2 and r=0.25 (EntropyHub: tolerance = r * std(x)).

Turn-level VAF is read from CSV (``FA_VAF_find_optimal_rank.py``); the column name is ``vaf_rank{R}`` with ``R`` = ``VAF_RANK``.

SampEn columns are named ``sampen_{axis}_{tag}`` and ``sampen_mean_all_axes_{tag}``, where ``tag`` encodes ``m``, ``r``, ``n_blocks``, and ``five_block`` (e.g. ``m2_r0p25_nb5_five_block``).

``turn_id`` is the 1-based index in ``enumerate(turns, start=1)`` (same detector/settings as
the sampen script). Only non-empty turn segments produce a feature row.

Accelerometer columns ``ax``, ``ay``, ``az`` are converted from **g** to **m/s²** (×9.81) immediately
after loading each session (``utils.tools.apply_acc_g_to_ms2``).
"""
import sys
from pathlib import Path

# Project root on sys.path before any local imports (utils, data, …)
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
data_analysis_dir = Path(__file__).resolve().parent
if str(data_analysis_dir) not in sys.path:
    sys.path.insert(0, str(data_analysis_dir))

import numpy as np
import pandas as pd
from glob import glob
from scipy.signal import butter, filtfilt, detrend

from algorithms.turn_detection import turn_detection_algorithms as alg
from utils.tools import apply_acc_g_to_ms2
from data_process import generate_stride_feature
from utils.FeatureExtractor import FeatureExtractor
from utils.sampen_error_entropyhub import sampen_one_r_max_and_rel_errors

from sampen_all_turns_five_block_repetition import duplicate_seg_shifted_n_blocks

N_EXTRA_REPEATS = 4
N_BLOCKS = 1 + N_EXTRA_REPEATS

# === Paths and parameters (anchored to project root — cwd-independent) ===
dataset_dir = project_root / "datasets" / "Public_FoG_dataset"
imu_dir = dataset_dir / "IMU"
meta_data_path = dataset_dir / "PDFEinfo.csv"
sample_frequency = 128
cutoff_frequency = 1.5  # Hz
intra_turn_threshold = 3

# Five-block SampEn (matches sampen_all_turns_five_block_repetition geometry; r = fraction of std)
SAMPEN_M = 2
SAMPEN_R = 0.25
SAMPEN_TAU = 1

# Turn-level VAF: read from FA_VAF_find_optimal_rank.py -> turn_level/turn_level_vaf_rank1to6.csv
VAF_RANK = 3
VAF_TURN_CSV = (
    project_root
    / "outputs"
    / "FoG_dataset_outputs"
    / "analysis"
    / "feature analysis"
    / "movecomplex_optimal_parameter"
    / "VAF_rank_v2"
    / "turn_level"
    / "turn_level_vaf_rank1to6.csv"
)

raw_list = ['Time [s]', 'ACC ML [g]', 'ACC AP [g]', 'ACC SI [g]',
            'GYR ML [deg/s]', 'GYR AP [deg/s]', 'GYR SI [deg/s]']
rename_list = ['timestamp', 'ax', 'ay', 'az', 'gx', 'gy', 'gz']

channel_names = ['ax', 'ay', 'az', 'gx', 'gy', 'gz']


def _sampen_column_tag() -> str:
    """Embed m, r (fraction of std), n_blocks, repetition scheme into SampEn column names."""
    r_str = f"{float(SAMPEN_R):g}".replace(".", "p")  # e.g. 0.25 -> 0p25 (safe in identifiers)
    return f"m{int(SAMPEN_M)}_r{r_str}_block{int(N_BLOCKS)}"


SAMPEN_COL_TAG = _sampen_column_tag()
VAF_COL_NAME = f"vaf_rank{int(VAF_RANK)}"

# === Output directories ===
save_dir = (
    project_root
    / "outputs"
    / "FoG_dataset_outputs"
    / "analysis"
    / "feature analysis"
    / "feature summary_turn_duration_2s_v3"
)
save_dir.mkdir(parents=True, exist_ok=True)

# === Filtering ===
def butterworth_lowpass_filter(data, cutoff, fs, order=4):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low')
    return filtfilt(b, a, data)

# === Initialize FeatureExtractor once ===
Extractor = FeatureExtractor()
Extractor.AddDevice({"name": "Accelerometer", "tab": ["ax", "ay", "az"]})
Extractor.AddDevice({"name": "Gyroscope",     "tab": ["gx", "gy", "gz"]})
if hasattr(Extractor, "set_sampling_rate"):
    try:
        Extractor.set_sampling_rate(sample_frequency)
    except Exception:
        pass


def _require_csv(path: Path, hint: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {hint}: {path}")


def load_vaf_turn_for_rank(csv_path: Path, rank: int) -> pd.DataFrame:
    _require_csv(csv_path, "VAF turn table (run FA_VAF_find_optimal_rank.py turn_level)")
    df = pd.read_csv(csv_path)
    sel = df[df["rank"] == int(rank)].copy()
    if sel.empty:
        raise ValueError(f"No rows for rank={rank} in {csv_path}")
    return sel


def lookup_turn_vaf(df_vaf: pd.DataFrame, pid: str, session: int, turn_id: int) -> float:
    row = df_vaf[
        (df_vaf["participant"].astype(str) == str(pid))
        & (df_vaf["session"] == int(session))
        & (df_vaf["turn_id"] == int(turn_id))
    ]
    return float(row["vaf"].iloc[0]) if len(row) else np.nan


def sampen_five_block_per_channel(seg: pd.DataFrame, m: int, r: float, tau: int) -> dict:
    """
    Expects ``ax``/``ay``/``az`` already in **m/s²** (converted at IMU load). Stitches five blocks,
    then SampEn per channel (m, r as EntropyHub fraction of std).
    """
    out = {ch: np.nan for ch in channel_names}
    if seg is None or seg.empty or len(seg) < 2:
        return out

    seg_s = seg.copy().reset_index(drop=True)
    seg5 = duplicate_seg_shifted_n_blocks(seg_s, N_BLOCKS)
    if seg5.empty:
        return out

    for ch in channel_names:
        x = seg5[ch].to_numpy(dtype=float)
        if x.size < int(m) + 2:
            out[ch] = np.nan
            continue
        s, _, _ = sampen_one_r_max_and_rel_errors(x, m_val=int(m), r=float(r), tau=int(tau), vcp=False)
        out[ch] = float(s) if np.isfinite(s) else np.nan
    return out


df_vaf_turn = load_vaf_turn_for_rank(VAF_TURN_CSV, VAF_RANK)


def _run_session_turn_pipeline():
    meta_data = pd.read_csv(meta_data_path)
    turn_features_list = []

    # === Process all sessions ===
    for id_name in meta_data['ID'].unique():
        id = id_name[-2:]
        parti_files = glob(str(imu_dir / f"SUB{id}_[0-9]*.txt"))

        for file in parti_files:
            session_number = int(file.split('/')[-1].split('_')[1].split('.')[0])
            session_data = pd.read_csv(file, delimiter='\t')

            imu_data = session_data[raw_list]
            imu_data.columns = rename_list
            imu_data['dt'] = imu_data['timestamp'].diff().fillna(0)
            apply_acc_g_to_ms2(imu_data)

            # Low-pass filter and yaw drift removal
            imu_data['gz_filtered'] = butterworth_lowpass_filter(imu_data['gz'], cutoff_frequency, sample_frequency)
            imu_data['yaw_angle_drift'] = np.cumsum(imu_data['gz_filtered'] * imu_data['dt'])
            if id != "07":
                imu_data['yaw_angle_detrended'] = detrend(imu_data['yaw_angle_drift'], type='linear')
            else:
                imu_data['yaw_angle_detrended'] = imu_data['yaw_angle_drift']

            # FES-I score → FoF group
            try:
                score = meta_data.loc[
                    meta_data['ID'] == f'PDFE{id}',
                    f'Session {session_number} - FES-I (score)'
                ].values[0]
            except Exception:
                continue
            fof_group = 'Low FoF' if int(score) < 23 else 'High FoF'

            # Stride features for this session
            stride_lengths, stride_velocities, stride_timestamps = generate_stride_feature(
                imu_data, cutoff_frequency, sample_frequency
            )

            # Turn detection
            turns, _, _ = alg.detect_turns_benchmark_adjusted_v1(
                imu_data, sample_frequency, intra_turn_threshold
            )
            print('turns', turns)

            for turn_idx, (turn_start, turn_end) in enumerate(turns, start=1):
                seg = imu_data[(imu_data['timestamp'] >= turn_start) & (imu_data['timestamp'] <= turn_end)]
                if seg.empty:
                    print("seg is empty")
                    continue

                feat = {
                    'participant': id,
                    'session': session_number,
                    'turn_id': turn_idx,
                    'fof_score': score,
                    'fof_group': fof_group,
                }

                dur = float(turn_end - turn_start)
                feat['turn_duration'] = dur

                strides_in_turn = [
                    (stride_lengths[j], stride_velocities[j])
                    for j, (st, et) in enumerate(stride_timestamps)
                    if st >= turn_start and et <= turn_end
                ]
                stride_durations_in_turn = [
                    (et - st)
                    for (st, et) in stride_timestamps
                    if st >= turn_start and et <= turn_end
                ]

                if strides_in_turn:
                    lens = [s[0] for s in strides_in_turn]
                    vels = [s[1] for s in strides_in_turn]
                    feat['stride_num'] = len(lens)
                    feat['mean_stride_length'] = float(np.mean(lens))
                    feat['std_stride_length'] = float(np.std(lens, ddof=0)) if len(lens) > 1 else 0.0
                    feat['cv_stride_length'] = float((np.std(lens, ddof=0) / np.mean(lens)) * 100) if np.mean(
                        lens) != 0 else 0.0
                    feat['mean_stride_velocity'] = float(np.mean(vels))
                    feat['std_stride_velocity'] = float(np.std(vels, ddof=0)) if len(vels) > 1 else 0.0
                else:
                    feat.update({
                        'stride_num': 0,
                        'mean_stride_length': 0.0, 'std_stride_length': 0.0, 'cv_stride_length': 0.0,
                        'mean_stride_velocity': 0.0, 'std_stride_velocity': 0.0
                    })

                if stride_durations_in_turn:
                    feat['mean_stride_duration'] = float(np.mean(stride_durations_in_turn))
                    feat['std_stride_duration'] = float(np.std(stride_durations_in_turn, ddof=0)) if len(
                        stride_durations_in_turn) > 1 else 0.0
                else:
                    feat['mean_stride_duration'] = 0.0
                    feat['std_stride_duration'] = 0.0

                data_window = {
                    'ax': seg['ax'].astype(float).tolist(),
                    'ay': seg['ay'].astype(float).tolist(),
                    'az': seg['az'].astype(float).tolist(),
                    'gx': seg['gx'].astype(float).tolist(),
                    'gy': seg['gy'].astype(float).tolist(),
                    'gz': seg['gz'].astype(float).tolist(),
                }
                feat_dict = Extractor.ExtractFeatures(data_window).copy()
                for k, v in feat_dict.items():
                    feat[k] = float(v) if isinstance(v, (np.floating, np.integer)) else v

                sampen_by_ch = sampen_five_block_per_channel(seg, SAMPEN_M, SAMPEN_R, SAMPEN_TAU)
                vaf_val = lookup_turn_vaf(df_vaf_turn, id, session_number, turn_idx)
                feat[VAF_COL_NAME] = vaf_val

                sampen_vals = []
                for ch in channel_names:
                    sv = sampen_by_ch[ch]
                    feat[f'sampen_{ch}_{SAMPEN_COL_TAG}'] = sv
                    sampen_vals.append(sv)
                feat[f'sampen_mean_all_axes_{SAMPEN_COL_TAG}'] = float(np.nanmean(sampen_vals))

                turn_features_list.append(feat)

            print(f'SUB{id}_session{session_number} has been done')

    # === Build DataFrames ===
    df_turns = pd.DataFrame(turn_features_list)

    print(df_turns.head())

    # === Save CSVs ===
    turn_csv_path = save_dir / "turn_features.csv"
    df_turns.to_csv(turn_csv_path, index=False)

    print(f"Saved turn-level features to: {turn_csv_path}")


if __name__ == "__main__":
    _run_session_turn_pipeline()
