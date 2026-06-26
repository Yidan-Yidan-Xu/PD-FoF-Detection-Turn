"""Turn step (stride) detection from gyroscope angular velocity extrema."""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

def detect_strides_from_gyrz_extrema_original(
    t, gyr_deg_s,
    vel_thresh_start: float = 10.0,   # threshold (deg/s) for stride start detection
    # vel_thresh_start: float = 15.0,   # threshold (deg/s) for stride start detection
    # lower_threshold: float = 5,       # threshold (deg/s) for stride start/end detection
    min_peak_prom: float = 0,       # minimum prominence for low peaks
    min_stride_seconds: float = 0.2 # minimum time separation between strides
):
    """
    Detect strides from angular velocity using extrema (peaks or valleys).

    Rules:
      - Stride end = each extremum followed by the nearest extremum point (peak or valley) where |ω| <= vel_thresh_start.
      - Stride start = for each extremum, the nearest point *before* it where |ω| <= vel_thresh_start.
      - If between two successive extrema, ω never exceeds vel_thresh_start,
        keep the extremum with the maximum absolute amplitude.
    """
    t = np.asarray(t, dtype=float)
    vel = np.asarray(gyr_deg_s, dtype=float)
    N = len(t)

    # --- 1) Find local extrema (only peaks or only valleys) of angular velocity ---
    if np.mean(vel) < 0:
        vel = -vel
    cand_idx, _ = find_peaks(vel, prominence=min_peak_prom)
    # print("len(cand_idx)",len(cand_idx))
    # print("cand_idx", cand_idx)

    # --- 2) Apply merge rule: discard redundant extrema ---
    merged_idx = []
    for i in cand_idx:
        if vel[i] >= vel_thresh_start:
            if not merged_idx:
                merged_idx.append(i)
            else:
                prev = merged_idx[-1]
                seg = vel[prev:i+1]
                if np.min(np.abs(seg)) >= vel_thresh_start:
                    # if angular velocity never exceeded threshold, drop this new peak
                    merged_idx[-1] = i if vel[i] > vel[prev] else prev
                else:
                    merged_idx.append(i)
    # print("len(merged_idx)", len(merged_idx))
    # print("merged_idx", merged_idx)

    stride_bounds = []
    stride_times  = []
    final_idx = []
    end_extrema_idx = []

    # print("merged_idx", merged_idx)
    for i in merged_idx:


        # --- stride extrema end: nearest minimum < vel_thresh_start *after* the extrema ---
        seg = vel[i:]
        cand_end_idx, _ = find_peaks(-seg)
        cand_vals = seg[cand_end_idx]
        valid = cand_end_idx[cand_vals < vel_thresh_start]
        if valid.size == 0:
            continue
        final_end_idx = valid[0]
        end_extrema = i + final_end_idx
        end_idx = end_extrema

        # # # --- stride end: nearest zero crossing *after* the extrema ---
        # # seg = vel[i:]
        # # cand_end_idx,_ = find_peaks(-seg)
        # # cand_vals = seg[cand_end_idx]
        # # valid_min = np.where(cand_vals < vel_thresh_start)[0]
        # # valid_zero = np.where(seg <= 0)[0]
        # # if len(valid_min) > 0 and len(valid_zero) > 0:
        # #     min_idx = cand_end_idx[valid_min[0]]
        # #     zero_idx = valid_zero[0]
        # #     final_end_idx = min(min_idx, zero_idx)
        # # elif len(valid_min) > 0:
        # #     min_idx = cand_end_idx[valid_min[0]]
        # #     final_end_idx = min_idx
        # # elif len(valid_zero) > 0:
        # #     zero_idx = valid_zero[0]
        # #     final_end_idx = zero_idx
        # # else:
        # #     continue

        # # valid_end_idx = np.where(seg < vel_thresh_start)[0]
        # # if len(valid_end_idx) > 0:
        # #     final_end_idx = valid_end_idx[0]
        # # else:
        # #     continue

        # end_idx = i + final_end_idx


        # --- stride start: nearest |ω| <= threshold *before* the extrema ---
        seg = vel[stride_bounds[-1]:i] if stride_bounds else vel[:i]
        before = np.where(seg < vel_thresh_start)[0]
        # print("np.where(np.abs(vel[:i]) >= vel_thresh_start)",np.where(np.abs(vel[:i]) >= vel_thresh_start))
        if before.size == 0:
            # start_idx = 0
            continue
        else:
            start_idx = stride_bounds[-1] + before[-1] if stride_bounds else before[-1]

        # enforce min stride duration
        # print('abs(t[start_idx] - t[end_idx])', f"{t[start_idx]}({gyr_deg_s[start_idx]})", f"{t[end_idx]}({gyr_deg_s[end_idx]})", abs(t[start_idx] - t[end_idx]))
        if abs(t[start_idx] - t[end_idx]) < min_stride_seconds:
            # print(f'< min stride duration {min_stride_seconds}s\n')
            continue

        final_idx.append(i)
        stride_bounds += [start_idx, end_idx]
        # print("stride_bounds",stride_bounds)
        stride_times += [t[start_idx], t[end_idx]]
        # print("stride_times", stride_times)
        end_extrema_idx.append(end_extrema)

    return stride_bounds, stride_times, final_idx, end_extrema_idx

def detect_strides_from_gyrz_extrema_aligned_with_turn_detection(
    t, gyr_deg_s,
    # vel_thresh_start: float = 10.0,   # threshold (deg/s) for stride start detection
    vel_thresh_start: float = 15.0,   # threshold (deg/s) for stride start detection
    lower_threshold: float = 5,       # threshold (deg/s) for stride start/end detection
    min_peak_prom: float = 0,       # minimum prominence for low peaks
    min_stride_seconds: float = 0.2 # minimum time separation between strides
):
    """
    Detect strides from angular velocity using extrema (peaks or valleys).

    Rules:
      - Stride end = each extremum followed by the nearest extremum point (peak or valley) where |ω| <= vel_thresh_start.
      - Stride start = for each extremum, the nearest point *before* it where |ω| <= vel_thresh_start.
      - If between two successive extrema, ω never exceeds vel_thresh_start,
        keep the extremum with the maximum absolute amplitude.
    """
    t = np.asarray(t, dtype=float)
    vel = np.asarray(gyr_deg_s, dtype=float)
    N = len(t)

    # --- 1) Find local extrema (only peaks or only valleys) of angular velocity ---
    if np.mean(vel) < 0:
        vel = -vel
    cand_idx, _ = find_peaks(vel, prominence=min_peak_prom)
    # print("len(cand_idx)",len(cand_idx))
    # print("cand_idx", cand_idx)

    stride_bounds = []
    stride_times  = []
    final_idx = []
    end_extrema_idx = []

    # print("merged_idx", merged_idx)
    for i in cand_idx:

        # --- stride start/end (aligned with the turn detection algo): nearest point > lower_threshold *before/after* the extrema ---
        # Find the initial crossing
        start_idx = i
        while start_idx > 0 and np.abs(vel[start_idx]) > lower_threshold:
            start_idx -= 1
        # Find the final crossing
        end_idx = i
        while end_idx < len(vel) - 1 and np.abs(vel[end_idx]) > lower_threshold:
            end_idx += 1


        # --- stride extrema end: nearest minimum < lower_threshold *after* the extrema ---
        seg = vel[i:]
        cand_end_idx, _ = find_peaks(-seg)
        cand_vals = seg[cand_end_idx]
        valid = cand_end_idx[cand_vals < lower_threshold]
        if valid.size == 0:
            continue
        final_end_idx = valid[0]
        end_extrema = i + final_end_idx

        # enforce min stride duration
        # print('abs(t[start_idx] - t[end_idx])', f"{t[start_idx]}({gyr_deg_s[start_idx]})", f"{t[end_idx]}({gyr_deg_s[end_idx]})", abs(t[start_idx] - t[end_idx]))
        if abs(t[start_idx] - t[end_idx]) < min_stride_seconds:
            # print(f'< min stride duration {min_stride_seconds}s\n')
            continue

        if len(stride_bounds) == 0 or (len(stride_bounds) > 0 and start_idx >= stride_bounds[-1]):
            final_idx.append(i)
            stride_bounds += [start_idx, end_idx]
            # print("stride_bounds",stride_bounds)
            stride_times += [t[start_idx], t[end_idx]]
            # print("stride_times", stride_times)
            end_extrema_idx.append(end_extrema)
        elif len(stride_bounds) > 0 and end_idx <= stride_bounds[-1] and vel[i] > vel[final_idx[-1]]:
            final_idx[-1] = i

    return stride_bounds, stride_times, final_idx, end_extrema_idx
