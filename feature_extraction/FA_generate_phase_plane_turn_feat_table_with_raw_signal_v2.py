"""Turn-level phase-plane features; ACC channels converted from g to m/s² at load (``utils.tools.apply_acc_g_to_ms2``)."""
import os
import sys
import numpy as np
import pandas as pd
from glob import glob
from pathlib import Path
from scipy.signal import detrend, find_peaks, savgol_filter

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.tools import apply_acc_g_to_ms2, butterworth_lowpass_filter
from algorithms.turn_detection import turn_detection_algorithms as alg
from algorithms.turn_step_detection import detect_strides_from_gyrz_extrema_original
from algorithms.turn_reversal_crossing import detect_small_loop_crossings_phase_plane


def ensure_odd(n):
    """Ensure the number is odd (required for Savitzky-Golay filter window size)."""
    return n if n % 2 == 1 else n + 1

def group_close_peaks_by_time(peak_indices, t, max_gap=0.15):
    """
    Group peak indices into temporal clusters based on consecutive time gaps.

    Parameters
    ----------
    peak_indices : list[int]
        Peak indices (relative to the current step), assumed sortable.
    t : array-like
        Time vector of the current step.
    max_gap : float
        Maximum allowed time gap (seconds) between consecutive peaks
        to belong to the same cluster.

    Returns
    -------
    clusters : list[list[int]]
        List of clusters, each cluster is a list of peak indices.
    """
    if len(peak_indices) == 0:
        return []

    peak_indices = sorted(peak_indices)
    clusters = [[peak_indices[0]]]

    for idx in peak_indices[1:]:
        prev_idx = clusters[-1][-1]
        dt = float(t.iloc[idx] - t.iloc[prev_idx]) if hasattr(t, "iloc") else float(t[idx] - t[prev_idx])

        if dt <= max_gap:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])

    return clusters

def extract_turn_features(t, yaw, gyr_z, strides, final_extrema_idx, crossings):
    """
    Compute stride-level and turn-level features including:
      - Original stride/turn features
      - Back loop features driven by 'crossings' (full loop from crossing-to-crossing)
      - False-start extrema features around each step's final extremum

    Stride boundaries come from SG-filtered detection; crossings are detected on raw
    detrended data; all features are computed from raw detrended yaw and raw gyr_z.

    Parameters
    ----------
    t : array-like
        Time vector of this turn.
    yaw : array-like
        Raw detrended yaw angle (for feature values).
    gyr_z : array-like
        Raw angular velocity around z-axis (deg/s) (for feature values).
    strides : list of (start_idx, end_idx)
        Stride boundaries from SG-filtered stride detection.
    crossings : list of dict
        Crossing info detected on raw detrended phase plane (yaw, gyr_z).
    final_extrema_idx : array-like
        Indices of stride extrema from SG-filtered detection.

    Returns
    -------
    feats : dict
        Dictionary of computed features.
    """
    feats = {}

    # t   = np.asarray(t,   dtype=float)
    # yaw = np.asarray(yaw, dtype=float)
    # vel = np.asarray(gyr_z, dtype=float)
    vel = gyr_z

    # ----------------- A) stride-based features -----------------
    step_max_speeds = []
    step_ang_ranges = []
    const_vel_durations = []
    sharpness_vals = []
    jerkiness_vals = []
    peaks_around_max_num = []
    large_peaks_around_max_num = []
    small_peaks_around_max_num = []
    hesitation_cluster_counts = []
    hesitation_cluster_max_sizes = []
    hesitation_cluster_duration_medians = []
    clustered_small_peaks_ratios = []

    # choose direction for final extremum (peak vs valley)
    use_maxima = True if np.mean(vel) >= 0 else False
    # If mean < 0, flip sign so that "final extremum" is always a peak on vel_dir
    vel_dir = vel if use_maxima else (-vel)

    # print("strides",strides)

    for i, (st, et) in enumerate(strides):
        seg_t   = t[st:et+1]
        seg_yaw = yaw[st:et+1]
        seg_vel = vel[st:et + 1]
        seg_vd = vel_dir[st:et + 1]
        if seg_t.size < 3:
            continue

        # Step max speed (peak |ω|)
        step_max_speeds.append(np.max(seg_vd))

        # Step yaw range
        step_ang_ranges.append(np.max(seg_yaw) - np.min(seg_yaw))

        # U) Constant-velocity duration (|Δω| small)
        dv = np.abs(np.diff(seg_vd))
        flat_idx = np.where(dv < 1.0)[0]
        if flat_idx.size > 0:
            const_vel_durations.append(np.sum(np.diff(seg_t)[flat_idx]))
        
        # V) Classify additional peaks using prominence relative to the main peak
        pk_idx, props = find_peaks(seg_vd, prominence=0)
        peaks_around_max_num.append(len(pk_idx))
        prom = props["prominences"] if len(pk_idx) > 0 else np.array([])

        p = final_extrema_idx[i]      # absolute index in turn
        p_rel = p - st                # relative index in current step

        multiple_peak_prom_ratio_th = 0.5
        small_peak_prom_ratio_low = 0.05
        small_peak_prom_ratio_high = 0.2
        cluster_gap_th = 0.15
        min_cluster_size = 2

        large_peak_count = 0
        small_peak_idx = []
        small_peak_proms = []

        if len(pk_idx) > 0:
            # Use nearest detected peak to the designated final extremum
            nearest_idx = np.argmin(np.abs(pk_idx - p_rel))

            if np.abs(pk_idx[nearest_idx] - p_rel) <= 1:
                main_prom = prom[nearest_idx]

                if main_prom > 0:
                    for j, pk in enumerate(pk_idx):
                        if j == nearest_idx:
                            continue

                        prom_ratio = prom[j] / main_prom

                        # large peaks -> multiple peaks
                        if prom_ratio >= multiple_peak_prom_ratio_th:
                            large_peak_count += 1

                        # small peaks -> hesitation candidates
                        elif small_peak_prom_ratio_low <= prom_ratio < small_peak_prom_ratio_high:
                            small_peak_idx.append(int(pk))
                            small_peak_proms.append(float(prom[j]))

        large_peaks_around_max_num.append(large_peak_count)
        small_peaks_around_max_num.append(len(small_peak_idx))

        # Group small peaks into hesitation clusters
        clusters = group_close_peaks_by_time(small_peak_idx, seg_t.reset_index(drop=True), max_gap=cluster_gap_th)

        # Local minima (valleys) on directed velocity for hesitation span boundaries
        seg_vd_arr = np.asarray(seg_vd)
        valley_idx, _ = find_peaks(-seg_vd_arr)

        # Keep only true hesitation clusters
        valid_clusters = [cl for cl in clusters if len(cl) >= min_cluster_size]
        hesitation_cluster_counts.append(len(valid_clusters))

        if valid_clusters:
            hesitation_cluster_max_sizes.append(max(len(cl) for cl in valid_clusters))

            n_seg = len(seg_vd_arr)
            all_cluster_durations = []
            for cl in valid_clusters:
                i0, i1 = cl[0], cl[-1]
                left_of_i0 = valley_idx[valley_idx < i0]
                left_v = int(left_of_i0.max()) if left_of_i0.size > 0 else 0
                right_of_i1 = valley_idx[valley_idx > i1]
                right_v = int(right_of_i1.min()) if right_of_i1.size > 0 else n_seg - 1
                cluster_duration = float(seg_t.iloc[right_v] - seg_t.iloc[left_v])
                all_cluster_durations.append(cluster_duration)

            hesitation_cluster_duration_medians.append(np.median(all_cluster_durations) if all_cluster_durations else np.nan)

            clustered_small_peaks_num = sum(len(cl) for cl in valid_clusters)
            clustered_small_peaks_ratios.append(
                clustered_small_peaks_num / len(small_peak_idx) if len(small_peak_idx) > 0 else np.nan
            )
        else:
            hesitation_cluster_max_sizes.append(np.nan)
            hesitation_cluster_duration_medians.append(np.nan)
            clustered_small_peaks_ratios.append(0 if len(small_peak_idx) > 0 else np.nan)

        # W) Sharpness around the strongest |ω| peak
        p = final_extrema_idx[i]
        # print("final_extrema_idx",final_extrema_idx)
        # print("i",i,"final_extrema_idx[i]",final_extrema_idx[i])
        # print("seg_vd",seg_vd)
        slope_in  = seg_vd.loc[p]   - seg_vd.loc[p-1]
        slope_out = seg_vd.loc[p+1] - seg_vd.loc[p]
        sharpness_vals.append((abs(slope_in) + abs(slope_out)) / 2.0)

        # X) Jerkiness (std of jerk)
        acc  = np.diff(seg_vd) / np.diff(seg_t)
        jerk = np.diff(acc) / np.diff(seg_t[:-1]) if acc.size > 1 else np.array([])
        if jerk.size > 0:
            jerkiness_vals.append(np.std(jerk))

    # Turn-level aggregations (stride-derived)
    feats['num_steps'] = len(strides)
    num_zero_cross = int(np.sum(np.diff(np.sign(vel_dir)) != 0))
    feats['normalised_zero_cross'] = num_zero_cross / len(strides) if len(strides) > 0 else np.nan
    feats['const_vel_duration_median'] = np.median(const_vel_durations) if const_vel_durations else np.nan
    feats['sharpness_median']          = np.median(sharpness_vals) if sharpness_vals else np.nan
    feats['jerkiness_median']          = np.median(jerkiness_vals) if jerkiness_vals else np.nan
    feats['peaks_around_max_num_median']          = np.median(peaks_around_max_num) if peaks_around_max_num else np.nan
    feats['large_peaks_num_median']          = np.median(large_peaks_around_max_num) if large_peaks_around_max_num else np.nan
    feats['small_peaks_num_median'] = np.median(small_peaks_around_max_num) if small_peaks_around_max_num else np.nan
    feats['hesitation_cluster_num_median'] = np.median(hesitation_cluster_counts) if hesitation_cluster_counts else np.nan

    feats['peaks_around_max_num_mean']          = np.mean(peaks_around_max_num) if peaks_around_max_num else np.nan
    feats['large_peaks_num_mean']          = np.mean(large_peaks_around_max_num) if large_peaks_around_max_num else np.nan
    feats['small_peaks_num_mean'] = np.mean(small_peaks_around_max_num) if small_peaks_around_max_num else np.nan
    feats['hesitation_cluster_num_mean'] = np.mean(hesitation_cluster_counts) if hesitation_cluster_counts else np.nan

    feats['hesitation_cluster_max_size_median'] = np.nanmedian(hesitation_cluster_max_sizes) if hesitation_cluster_max_sizes else np.nan
    feats['hesitation_cluster_duration_median'] = np.nanmedian(hesitation_cluster_duration_medians) if hesitation_cluster_duration_medians else np.nan
    feats['clustered_small_peaks_ratio_median'] = np.nanmedian(clustered_small_peaks_ratios) if clustered_small_peaks_ratios else np.nan

    for name, func, arr in [
        ('step_max_speed_max',    np.max,    step_max_speeds),
        ('step_max_speed_min',    np.min,    step_max_speeds),
        ('step_max_speed_median', np.median, step_max_speeds),
        ('step_max_speed_std',    np.std,    step_max_speeds),
        ('step_angle_range_max',    np.max,    step_ang_ranges),
        ('step_angle_range_min',    np.min,    step_ang_ranges),
        ('step_angle_range_median', np.median, step_ang_ranges),
        ('step_angle_range_std',    np.std,    step_ang_ranges),
    ]:
        feats[name] = func(arr) if arr else np.nan

    # ----------------- B) back loop features (from crossings) -----------------
    back_max_speeds   = []  # per loop: max(|ω|) in opposite direction only
    back_angle_ranges = []  # per loop: max(yaw) - min(yaw) over the full loop
    back_vel_ranges   = []  # per loop: max(ω) - min(ω) over the full loop

    for cr in (crossings or []):
        k, _  = cr["segA_pair"]
        _, m1 = cr["segB_pair"]
        start_idx = min(k, m1)
        end_idx   = max(k, m1)

        seg_yaw = yaw[start_idx:end_idx+1]
        seg_vel = vel[start_idx:end_idx+1]
        seg_vd = vel_dir[start_idx:end_idx+1]

        # 2–5) back loop max speed in opposite direction
        back_max_speeds.append(np.abs(np.min(seg_vd)))

        # 6–9) angle range (full loop segment)
        back_angle_ranges.append(np.max(seg_yaw) - np.min(seg_yaw))

        # 10–13) angular velocity range (full loop segment)
        back_vel_ranges.append(np.max(seg_vd) - np.min(seg_vd))

    def _agg(arr):
        return (np.min(arr), np.max(arr), np.median(arr), np.std(arr)) if arr else (np.nan,)*4

    sp_min, sp_max, sp_med, sp_std = _agg(back_max_speeds)
    feats['back_max_speed_min']    = sp_min
    feats['back_max_speed_max']    = sp_max
    feats['back_max_speed_median'] = sp_med
    feats['back_max_speed_std']    = sp_std

    ar_min, ar_max, ar_med, ar_std = _agg(back_angle_ranges)
    feats['back_angle_range_min']    = ar_min
    feats['back_angle_range_max']    = ar_max
    feats['back_angle_range_median'] = ar_med
    feats['back_angle_range_std']    = ar_std

    vr_min, vr_max, vr_med, vr_std = _agg(back_vel_ranges)
    feats['back_vel_range_min']    = vr_min
    feats['back_vel_range_max']    = vr_max
    feats['back_vel_range_median'] = vr_med
    feats['back_vel_range_std']    = vr_std

    # ----------------- C) Extrema features (10 items) -----------------
    # For each step, choose final extremum by directing velocity:
    #   if mean(vel) < 0 → use maxima of (-vel); else → maxima of (vel)
    # Then:
    #   before-window  = [step_start .. final_extremum]
    #   after-window   = [final_extremum .. step_end]
    # Count extrema (maxima+minima) and collect absolute amplitudes in each window.

    ext_count_before_per_step = []
    ext_count_after_per_step  = []
    ext_abs_before_pool = []
    ext_abs_after_pool  = []

    def _extrema_abs_in_window(i0, i1, p_idx_excl):
        """Return absolute indices and |vel| of local extrema of 'vel' within [i0..i1], excluding p_idx_excl."""
        if i1 - i0 + 1 < 3:
            return [], []
        seg = vel_dir[i0:i1+1]
        rel_idx, _ = find_peaks(seg)
        if rel_idx.size == 0:
            return [], []
        abs_idx = (i0 + rel_idx).astype(int)
        abs_idx = abs_idx[abs_idx != p_idx_excl]  # exclude the final extremum itself
        abs_amp = np.abs(vel[abs_idx])
        return abs_idx.tolist(), abs_amp.tolist()

    for i, (st, et) in enumerate(strides):

        seg_vd = vel_dir[st:et+1]

        # final extremum index (on directed velocity)
        p_idx = final_extrema_idx[i]

        # before / after windows (inclusive)
        idx_b, amp_b = _extrema_abs_in_window(st, p_idx, p_idx_excl=p_idx)
        idx_a, amp_a = _extrema_abs_in_window(p_idx, et, p_idx_excl=p_idx)

        ext_count_before_per_step.append(len(idx_b))
        ext_count_after_per_step.append(len(idx_a))
        ext_abs_before_pool.extend(amp_b)
        ext_abs_after_pool.extend(amp_a)

    # 1) extrema num before (per-step → median over steps)
    # print("ext_count_before_per_step",ext_count_before_per_step)
    feats['ext_before_num_median'] = np.median(ext_count_before_per_step) if ext_count_before_per_step else np.nan
    # 2) extrema num after  (per-step → median over steps)
    feats['ext_after_num_median']  = np.median(ext_count_after_per_step)  if ext_count_after_per_step  else np.nan

    # 3–6) stats of |extrema| before final extremum (pooled within turn)
    feats['ext_before_abs_min']    = np.min(ext_abs_before_pool)    if ext_abs_before_pool else np.nan
    feats['ext_before_abs_max']    = np.max(ext_abs_before_pool)    if ext_abs_before_pool else np.nan
    feats['ext_before_abs_median'] = np.median(ext_abs_before_pool) if ext_abs_before_pool else np.nan
    feats['ext_before_abs_std']    = np.std(ext_abs_before_pool)    if ext_abs_before_pool else np.nan

    # 7–10) stats of |extrema| after final extremum (pooled within turn)
    feats['ext_after_abs_min']     = np.min(ext_abs_after_pool)     if ext_abs_after_pool else np.nan
    feats['ext_after_abs_max']     = np.max(ext_abs_after_pool)     if ext_abs_after_pool else np.nan
    feats['ext_after_abs_median']  = np.median(ext_abs_after_pool)  if ext_abs_after_pool else np.nan
    feats['ext_after_abs_std']     = np.std(ext_abs_after_pool)     if ext_abs_after_pool else np.nan

    return feats




# === Main pipeline ===
# Use absolute paths based on project root
dataset_dir = project_root / 'datasets' / 'Public_FoG_dataset'
imu_dir = dataset_dir / 'IMU'
meta_data_path = dataset_dir / 'PDFEinfo.csv'
sample_frequency = 128
cutoff_frequency = 1.5
intra_turn_threshold = 3
window_size = 25            # SG filter window size (will be forced to odd)
window_size = ensure_odd(window_size)

raw_list = ['Time [s]', 'ACC ML [g]', 'ACC AP [g]', 'ACC SI [g]',
            'GYR ML [deg/s]', 'GYR AP [deg/s]', 'GYR SI [deg/s]']
rename_list = ['timestamp', 'ax', 'ay', 'az', 'gx', 'gy', 'gz']

def _run_phase_plane_pipeline():
    meta_data = pd.read_csv(str(meta_data_path))

    turn_features_list = []
    feat_num = 0

    for id_name in meta_data['ID'].unique():
        id = id_name[-2:]
        parti_files = glob(str(imu_dir / f'SUB{id}_[0-9]*.txt'))

        for file in parti_files:
            # Extract session number from filename (e.g., SUB01_1.txt -> 1)
            file_path = Path(file)
            filename = file_path.stem  # Get filename without extension
            session_number = int(filename.split('_')[1])
            session_data = pd.read_csv(file, delimiter='\t')
            imu_data = session_data[raw_list].copy()
            imu_data.columns = rename_list
            imu_data['dt'] = imu_data['timestamp'].diff().fillna(0)
            apply_acc_g_to_ms2(imu_data)

            # Filter yaw (for turn detection only)
            imu_data['gz_filtered'] = butterworth_lowpass_filter(imu_data['gz'], cutoff_frequency, sample_frequency)
            imu_data['yaw_angle'] = np.cumsum(imu_data['gz_filtered'] * imu_data['dt'])
            if id != "07":
                imu_data['yaw_angle'] = detrend(imu_data['yaw_angle'], type='linear')
            else:
                imu_data['yaw_angle'] = imu_data['yaw_angle'] - imu_data['yaw_angle'].mean()

            # ========== Preprocessing for stride detection and crossing detection ==========
            # SG-filtered gz (for stride detection and crossing detection)
            imu_data['gz_sg_filtered'] = savgol_filter(imu_data['gz'], window_length=window_size, polyorder=3)

            # Integrate angular velocity to get yaw angle (raw and SG)
            imu_data['raw_yaw_angle_drift'] = np.cumsum(imu_data['gz'] * imu_data['dt'])
            imu_data['sg_yaw_angle_drift'] = np.cumsum(imu_data['gz_sg_filtered'] * imu_data['dt'])

            # Detrend yaw angle (except for SUB07)
            # For filtered signal (used for stride/crossing detection)
            if id != "07":
                imu_data['sg_yaw_angle_detrended'] = detrend(imu_data['sg_yaw_angle_drift'], type='linear')
            else:
                imu_data['sg_yaw_angle_detrended'] = imu_data['sg_yaw_angle_drift'] - imu_data['sg_yaw_angle_drift'].mean()

            # For raw signal (used for feature extraction)
            if id != "07":
                imu_data['raw_yaw_angle_detrended'] = detrend(imu_data['raw_yaw_angle_drift'], type='linear')
            else:
                imu_data['raw_yaw_angle_detrended'] = imu_data['raw_yaw_angle_drift'] - imu_data['raw_yaw_angle_drift'].mean()

            # FES-I
            try:
                score = meta_data.loc[
                    meta_data['ID'] == f'PDFE{id}',
                    f'Session {session_number} - FES-I (score)'
                ].values[0]
            except Exception:
                continue
            fof_group = 'Low FoF' if int(score) < 23 else 'High FoF'

            # Detect turns
            turns, _, _ = alg.detect_turns_benchmark_adjusted_v1(
                imu_data, sample_frequency, intra_turn_threshold
            )

            for turn_id, (turn_start, turn_end) in enumerate(turns, start=1):
                turn_mask = (imu_data['timestamp'] >= turn_start) & (imu_data['timestamp'] <= turn_end)
                turn_data = imu_data.loc[turn_mask].reset_index(drop=True)

                t = turn_data['timestamp']
                # Stride division: SG-filtered signal (stable boundaries)
                gz_sg = turn_data['gz_sg_filtered']
                stride_idx_pp, stride_time_pp, final_extrema_idx, end_extrema_idx = detect_strides_from_gyrz_extrema_original(
                    t, gz_sg
                )
                print("sub", id, "session", session_number, "turn id", turn_id)
                strides = [(stride_idx_pp[2*i], stride_idx_pp[2*i+1]) for i in range(len(stride_idx_pp)//2)]

                # Raw detrended data for crossing detection and feature extraction
                yaw_raw = turn_data['raw_yaw_angle_detrended']
                gz_raw = turn_data['gz']  # raw gz (unfiltered)

                # Crossing detection on raw detrended phase plane (same stride indices from SG)
                crossings = detect_small_loop_crossings_phase_plane(
                    yaw_angle_deg=yaw_raw,
                    ang_vel_deg_s=gz_raw,
                    peak_idx=final_extrema_idx,
                    end_idx=end_extrema_idx
                )

                results = dict(
                    participant=id_name,
                    session=session_number,
                    turn_id=turn_id,
                    fof_score=score,
                    fof_group=fof_group
                )
                # Feature extraction using RAW signals
                feats = extract_turn_features(t, yaw_raw, gz_raw, strides, final_extrema_idx, crossings)
                feat_num = len(feats)
                results.update(feats)
                turn_features_list.append(results)

    # === Save CSV ===
    df_feats = pd.DataFrame(turn_features_list)
    save_dir = project_root / 'outputs' / 'FoG_dataset_outputs' / 'analysis' / 'feature analysis' / f'phase_plane_turn_features_raw_signal_normalised_zc_{feat_num}_v3'
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / 'turn_features_raw_signal.csv'
    df_feats.to_csv(str(save_path), index=False)
    print("Saved:", str(save_path))


if __name__ == "__main__":
    _run_phase_plane_pipeline()

