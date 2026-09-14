"""
For each detected turn and temporal window setup, build **one row** whose columns are:

  - Turn-level features from ``generate_turn_feature_tables.py`` (same names as that
    script’s ``turn_features.csv`` for IMU stride stats, Extractor, five-block SampEn, ``vaf_rank3``
    from NMF on the window IMU using ``compute_vaf_avg_over_repeats`` — same recipe as
    ``VAF_find_optimal_rank.py`` (transpose when T>C, min-shift, mean over 5 NMF seeds).
  - Phase-plane features from ``generate_phase_plane_turn_feat_table_with_raw_signal.py``
    (``extract_turn_features`` only), **same column names** as that script’s phase-plane output.
  - ``window_duration`` — length (s) of the analysis window ``[t_lo, t_hi]``.

  Accelerometer ``ax``/``ay``/``az`` are converted from **g** to **m/s²** at IMU load (same as the
  single-pipeline scripts).

  If a session and phase-plane feature share the same name, a ``RuntimeError`` is raised (should not
  occur with the current Extractor + phase-plane definitions).

No separate “session-level” aggregate features and no separate session/phase CSVs: one
``turn_features_<feature_count>.csv`` per window setup folder.

Outputs: ``outputs/multi_window_turn_features/<setup_id>/turn_features_<feature_count>.csv``
  where ``feature_count`` is the number of **feature** columns only (excludes label columns
  ``participant``, ``session``, ``turn_id``, ``fof_score``, ``fof_group``).

Run a subset of window strategies with ``--setups``, e.g. ``--setups current_only``
(statistical analysis uses that CSV and drops ``window_duration``).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

# --- project paths ---
FEATURE_EXTRACTION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FEATURE_EXTRACTION_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(FEATURE_EXTRACTION_DIR) not in sys.path:
    sys.path.insert(0, str(FEATURE_EXTRACTION_DIR))


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ST = _load_module(
    FEATURE_EXTRACTION_DIR / "generate_turn_feature_tables.py",
    "turn_feat",
)
PP = _load_module(
    FEATURE_EXTRACTION_DIR / "generate_phase_plane_turn_feat_table_with_raw_signal.py",
    "phase_plane_turn_feat",
)

from algorithms.midstance_stride_detection import generate_stride_feature  # noqa: E402

from algorithms.turn_detection import turn_detection_algorithms as alg  # noqa: E402
from utils.tools import butterworth_lowpass_filter  # noqa: E402
from scipy.signal import detrend, savgol_filter  # noqa: E402
from utils.movement_complexity_features import compute_vaf_avg_over_repeats  # noqa: E402
from utils.tools import apply_acc_g_to_ms2  # noqa: E402
from utils.feature_fill import apply_physical_zero_fills  # noqa: E402

VAF_RANK = 3
VAF_COLUMN = f"vaf_rank{VAF_RANK}"

WINDOW_SETUP_IDS: list[str] = [
    "current_only",
    "prev_and_current",
    "current_plus_2s_before",
    "current_plus_1s_before_after",
    "current_plus_40pct_before",
    "current_plus_20pct_before_after",
]

dataset_dir = PROJECT_ROOT / "datasets" / "Public_FoG_dataset"
imu_dir = dataset_dir / "IMU"
meta_data_path = dataset_dir / "PDFEinfo.csv"
sample_frequency = 128
cutoff_frequency = 1.5
intra_turn_threshold = 3
window_size = PP.ensure_odd(25)

raw_list = [
    "Time [s]", "ACC ML [g]", "ACC AP [g]", "ACC SI [g]",
    "GYR ML [deg/s]", "GYR AP [deg/s]", "GYR SI [deg/s]",
]
rename_list = ["timestamp", "ax", "ay", "az", "gx", "gy", "gz"]

OUT_DIR = PROJECT_ROOT / "outputs" / "multi_window_turn_features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Not counted in filename ``feature_count`` (IDs / outcome labels only)
METADATA_COLUMNS_FOR_COUNT = frozenset(
    {"participant", "session", "turn_id", "fof_score", "fof_group"}
)


def compute_window_bounds(
    setup_id: str,
    turn_start: float,
    turn_end: float,
    turns: list,
    turn_idx: int,
    session_t_min: float,
    session_t_max: float,
) -> tuple[float, float]:
    dur = float(turn_end - turn_start)
    if setup_id == "current_only":
        return float(turn_start), float(turn_end)
    if setup_id == "prev_and_current":
        if turn_idx <= 1:
            return float(turn_start), float(turn_end)
        p0, _p1 = turns[turn_idx - 2]
        return float(p0), float(turn_end)
    if setup_id == "current_plus_2s_before":
        return max(session_t_min, turn_start - 2.0), float(turn_end)
    if setup_id == "current_plus_1s_before_after":
        return max(session_t_min, turn_start - 1.0), min(session_t_max, turn_end + 1.0)
    if setup_id == "current_plus_40pct_before":
        return max(session_t_min, turn_start - 0.4 * dur), float(turn_end)
    if setup_id == "current_plus_20pct_before_after":
        return (
            max(session_t_min, turn_start - 0.2 * dur),
            min(session_t_max, turn_end + 0.2 * dur),
        )
    raise ValueError(f"Unknown window setup: {setup_id}")


def vaf_nmf_on_window_imu(seg: pd.DataFrame, rank: int = VAF_RANK) -> float:
    ch = ["ax", "ay", "az", "gx", "gy", "gz"]
    if seg is None or len(seg) < max(rank, 2):
        return float("nan")
    try:
        matrix = seg[ch].to_numpy(dtype=float)
        return float(
            compute_vaf_avg_over_repeats(
                matrix,
                rank=int(rank),
                n_repeats=VAF_NMF_REPEATS,
            )
        )
    except Exception:
        return float("nan")


def preprocess_imu_phase_plane(session_data: pd.DataFrame, id_short: str) -> pd.DataFrame:
    imu_data = session_data[raw_list].copy()
    imu_data.columns = rename_list
    imu_data["dt"] = imu_data["timestamp"].diff().fillna(0)
    apply_acc_g_to_ms2(imu_data)

    imu_data["gz_filtered"] = butterworth_lowpass_filter(
        imu_data["gz"], cutoff_frequency, sample_frequency
    )
    imu_data["yaw_angle"] = np.cumsum(imu_data["gz_filtered"] * imu_data["dt"])
    if id_short != "07":
        imu_data["yaw_angle"] = detrend(imu_data["yaw_angle"], type="linear")
    else:
        imu_data["yaw_angle"] = imu_data["yaw_angle"] - imu_data["yaw_angle"].mean()

    imu_data["gz_sg_filtered"] = savgol_filter(
        imu_data["gz"], window_length=window_size, polyorder=3
    )
    imu_data["raw_yaw_angle_drift"] = np.cumsum(imu_data["gz"] * imu_data["dt"])
    imu_data["sg_yaw_angle_drift"] = np.cumsum(imu_data["gz_sg_filtered"] * imu_data["dt"])

    if id_short != "07":
        imu_data["sg_yaw_angle_detrended"] = detrend(imu_data["sg_yaw_angle_drift"], type="linear")
        imu_data["raw_yaw_angle_detrended"] = detrend(imu_data["raw_yaw_angle_drift"], type="linear")
    else:
        imu_data["sg_yaw_angle_detrended"] = imu_data["sg_yaw_angle_drift"] - imu_data["sg_yaw_angle_drift"].mean()
        imu_data["raw_yaw_angle_detrended"] = imu_data["raw_yaw_angle_drift"] - imu_data["raw_yaw_angle_drift"].mean()

    return imu_data


def build_imu_turn_level_row(
    seg: pd.DataFrame,
    stride_lengths,
    stride_velocities,
    stride_timestamps,
    t_lo: float,
    t_hi: float,
    turn_start: float,
    turn_end: float,
    turn_idx: int,
    id_short: str,
    session_number: int,
    score,
    fof_group: str,
) -> dict:
    """Same columns as ``generate_turn_feature_tables`` per-turn row (no window_duration)."""
    feat = {
        "participant": id_short,
        "session": session_number,
        "turn_id": turn_idx,
        "fof_score": score,
        "fof_group": fof_group,
    }
    feat["turn_duration"] = float(turn_end - turn_start)

    strides_in_turn = [
        (stride_lengths[j], stride_velocities[j])
        for j, (st, et) in enumerate(stride_timestamps)
        if st >= t_lo and et <= t_hi
    ]
    stride_durations_in_turn = [
        (et - st)
        for (st, et) in stride_timestamps
        if st >= t_lo and et <= t_hi
    ]

    if strides_in_turn:
        lens = [s[0] for s in strides_in_turn]
        vels = [s[1] for s in strides_in_turn]
        feat["stride_num"] = len(lens)
        feat["mean_stride_length"] = float(np.mean(lens))
        feat["std_stride_length"] = float(np.std(lens, ddof=0)) if len(lens) > 1 else 0.0
        feat["cv_stride_length"] = (
            float((np.std(lens, ddof=0) / np.mean(lens)) * 100) if np.mean(lens) != 0 else 0.0
        )
        feat["mean_stride_velocity"] = float(np.mean(vels))
        feat["std_stride_velocity"] = float(np.std(vels, ddof=0)) if len(vels) > 1 else 0.0
    else:
        feat.update(
            {
                "stride_num": 0,
                "mean_stride_length": 0.0,
                "std_stride_length": 0.0,
                "cv_stride_length": 0.0,
                "mean_stride_velocity": 0.0,
                "std_stride_velocity": 0.0,
            }
        )

    if stride_durations_in_turn:
        feat["mean_stride_duration"] = float(np.mean(stride_durations_in_turn))
        feat["std_stride_duration"] = (
            float(np.std(stride_durations_in_turn, ddof=0)) if len(stride_durations_in_turn) > 1 else 0.0
        )
    else:
        feat["mean_stride_duration"] = 0.0
        feat["std_stride_duration"] = 0.0

    data_window = {
        "ax": seg["ax"].astype(float).tolist(),
        "ay": seg["ay"].astype(float).tolist(),
        "az": seg["az"].astype(float).tolist(),
        "gx": seg["gx"].astype(float).tolist(),
        "gy": seg["gy"].astype(float).tolist(),
        "gz": seg["gz"].astype(float).tolist(),
    }
    feat_dict = ST.Extractor.ExtractFeatures(data_window).copy()
    for k, v in feat_dict.items():
        feat[k] = float(v) if isinstance(v, (np.floating, np.integer)) else v

    sampen_by_ch = ST.sampen_five_block_per_channel(seg, ST.SAMPEN_M, ST.SAMPEN_R, ST.SAMPEN_TAU)
    feat[VAF_COLUMN] = vaf_nmf_on_window_imu(seg, rank=VAF_RANK)

    sampen_vals = []
    for ch in ST.channel_names:
        sv = sampen_by_ch[ch]
        feat[f"sampen_{ch}_{ST.SAMPEN_COL_TAG}"] = sv
        sampen_vals.append(sv)
    feat[f"sampen_mean_all_axes_{ST.SAMPEN_COL_TAG}"] = float(np.nanmean(sampen_vals))

    return feat


def extract_phase_plane_feats(turn_data: pd.DataFrame) -> dict:
    """Same keys as ``extract_turn_features`` in phase_plane v2 (no renaming)."""
    t = turn_data["timestamp"]
    gz_sg = turn_data["gz_sg_filtered"]
    stride_idx_pp, _stride_time_pp, final_extrema_idx, end_extrema_idx = (
        PP.detect_strides_from_gyrz_extrema_original(t, gz_sg)
    )
    strides = [(stride_idx_pp[2 * i], stride_idx_pp[2 * i + 1]) for i in range(len(stride_idx_pp) // 2)]
    yaw_raw = turn_data["raw_yaw_angle_detrended"]
    gz_raw = turn_data["gz"]
    crossings = PP.detect_small_loop_crossings_phase_plane(
        yaw_angle_deg=yaw_raw,
        ang_vel_deg_s=gz_raw,
        peak_idx=final_extrema_idx,
        end_idx=end_extrema_idx,
    )
    feats = PP.extract_turn_features(t, yaw_raw, gz_raw, strides, final_extrema_idx, crossings)
    return {
        k: float(v) if isinstance(v, (np.floating, np.integer)) else v
        for k, v in feats.items()
    }


def _parse_setup_ids(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(description="Extract turn-level features for window strategies.")
    parser.add_argument(
        "--setups",
        nargs="+",
        choices=WINDOW_SETUP_IDS,
        default=None,
        help="Window strategies to extract (default: all 6).",
    )
    args = parser.parse_args(argv)
    return list(args.setups) if args.setups else list(WINDOW_SETUP_IDS)


def main(setup_ids: list[str] | None = None):
    if setup_ids is None:
        setup_ids = _parse_setup_ids()
    meta_data = pd.read_csv(meta_data_path)

    for setup_id in setup_ids:
        rows: list[dict] = []

        for id_name in meta_data["ID"].unique():
            id_short = id_name[-2:]
            parti_files = glob(str(imu_dir / f"SUB{id_short}_[0-9]*.txt"))

            for file in parti_files:
                file_path = Path(file)
                session_number = int(file_path.stem.split("_")[1])
                session_data = pd.read_csv(file, delimiter="\t")

                try:
                    score = meta_data.loc[
                        meta_data["ID"] == f"PDFE{id_short}",
                        f"Session {session_number} - FES-I (score)",
                    ].values[0]
                except Exception:
                    continue
                fof_group = "Low FoF" if int(score) < 23 else "High FoF"

                imu_pp = preprocess_imu_phase_plane(session_data, id_short)
                session_t_min = float(imu_pp["timestamp"].iloc[0])
                session_t_max = float(imu_pp["timestamp"].iloc[-1])

                stride_lengths, stride_velocities, stride_timestamps = generate_stride_feature(
                    imu_pp, cutoff_frequency, sample_frequency
                )

                turns, _, _ = alg.detect_turns_benchmark_adjusted_v1(
                    imu_pp, sample_frequency, intra_turn_threshold
                )

                for turn_idx, (turn_start, turn_end) in enumerate(turns, start=1):
                    t_lo, t_hi = compute_window_bounds(
                        setup_id,
                        float(turn_start),
                        float(turn_end),
                        turns,
                        turn_idx,
                        session_t_min,
                        session_t_max,
                    )
                    mask = (imu_pp["timestamp"] >= t_lo) & (imu_pp["timestamp"] <= t_hi)
                    seg = imu_pp.loc[mask]
                    if seg.empty or len(seg) < 2:
                        continue

                    turn_data = seg.reset_index(drop=True)

                    row = build_imu_turn_level_row(
                        seg,
                        stride_lengths,
                        stride_velocities,
                        stride_timestamps,
                        t_lo,
                        t_hi,
                        float(turn_start),
                        float(turn_end),
                        turn_idx,
                        id_short,
                        session_number,
                        score,
                        fof_group,
                    )
                    phase_feats = extract_phase_plane_feats(turn_data)
                    overlap = set(row) & set(phase_feats)
                    if overlap:
                        raise RuntimeError(
                            "Session and phase-plane feature name overlap (fix Extractor or phase-plane keys): "
                            f"{sorted(overlap)}"
                        )
                    row.update(phase_feats)
                    row["window_duration"] = float(t_hi - t_lo)
                    rows.append(row)

        df = pd.DataFrame(rows)
        df = apply_physical_zero_fills(df)
        setup_dir = OUT_DIR / setup_id
        setup_dir.mkdir(parents=True, exist_ok=True)
        feat_count = sum(1 for c in df.columns if c not in METADATA_COLUMNS_FOR_COUNT)
        out_path = setup_dir / f"turn_features_{feat_count}.csv"
        df.to_csv(out_path, index=False)

        print(
            f"[{setup_id}] Saved {out_path} ({len(df)} rows, {feat_count} features, "
            f"{len(df.columns)} columns incl. labels)"
        )


if __name__ == "__main__":
    main()
