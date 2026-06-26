"""Turn reversal crossing detection on the yaw–angular-velocity phase plane."""
from __future__ import annotations

import numpy as np

def _segments_intersect(p1, p2, q1, q2):
    """
    Robust 2D line-segment intersection test with intersection point.
    Each point is (x, y). Returns (intersects: bool, (xi, yi)).
    If parallel or no intersection inside the segments -> (False, (np.nan, np.nan)).
    """
    x1, y1 = p1; x2, y2 = p2
    x3, y3 = q1; x4, y4 = q2

    # Denominator of the 2D cross formula
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if np.isclose(den, 0.0):
        return False, (np.nan, np.nan)  # parallel or coincident (treat as no intersection)

    # Solve for intersection using line parametric form
    pre  = (x1*y2 - y1*x2)
    post = (x3*y4 - y3*x4)
    xi = (pre * (x3 - x4) - (x1 - x2) * post) / den
    yi = (pre * (y3 - y4) - (y1 - y2) * post) / den

    # Check if intersection lies within both segments (inclusive)
    def _within(a, b, c):
        # c is between a and b within a small tolerance
        lo, hi = (a, b) if a <= b else (b, a)
        return (c >= lo - 1e-12) and (c <= hi + 1e-12)

    if _within(x1, x2, xi) and _within(y1, y2, yi) and _within(x3, x4, xi) and _within(y3, y4, yi):
        return True, (xi, yi)
    return False, (np.nan, np.nan)


def detect_small_loop_crossings_phase_plane(
    yaw_angle_deg, ang_vel_deg_s,
    peak_idx, end_idx,
    return_all_candidates=False    # if True, return all intersections (without near-zero filter) in debug
):
    """
    Detect 'small loop' crossings near the x-axis (ω ≈ 0, above zero) on the phase plane.

    Inputs
    ------
    yaw_angle_deg : (N,) array
        Yaw angle (x-axis of the phase portrait).
    ang_vel_deg_s : (N,) array
        Angular velocity (y-axis of the phase portrait).
    peak_idx : array-like of int
        Indices of the stride extrema: [p0, p1, ..., pK]. You must have at least two to form B segments.
    end_idx : array-like of int
        Indices of stride ends (zero-crossings) corresponding to peak_idx: [e0, e1, ..., eK].
        Must be same length as peak_idx; each ei is the end for pi.

    Returns
    -------
    crossings : list of dict
        Each dict has:
            {
              "stride_i": i,                # stride index this loop belongs to (between peak_i and peak_{i+1})
              "segA_pair": (a, a+1),       # indices on segment A (peak_i..end_i) that formed the crossing
              "segB_pair": (b, b+1),       # indices on segment B (end_i..peak_{i+1}) that formed the crossing
              "xy": (xi, yi)               # intersection point in phase plane
            }
        The first crossing found (in index order) per stride is returned; if multiple exist,
        only the first is kept (typical 'single small loop').

    debug (optional) if return_all_candidates=True:
        {
            "candidates": [ (i, a, b, xi, yi), ... ]   # all raw intersections, before near-zero filter
        }
    """
    yaw = np.asarray(yaw_angle_deg, dtype=float)
    vel = np.asarray(ang_vel_deg_s, dtype=float)
    p = np.asarray(peak_idx, dtype=int)
    e = np.asarray(end_idx, dtype=int)

    N = yaw.size
    crossings = []
    all_cands = []

    # For stride i, we examine segments:
    #   A: polyline from p[i] .. e[i]
    #   B: polyline from e[i] .. p[i+1]

    for i in range(p.size):
        if i == p.size-1:
            pi, ei, pnext = int(p[i]), int(e[i]), len(yaw)
        else:
            pi, ei, pnext = int(p[i]), int(e[i]), int(p[i+1])

        # Sanity/bounds
        if not (0 <= pi < N and 0 <= ei < N and 0 <= pnext < N):
            continue

        # Build consecutive segment endpoints for polyline A and B
        # A edges: (k, k+1) for k in [pi .. ei-1]
        # B edges: (m, m+1) for m in [ei .. pnext-1]
        found_for_stride = False

        # 1. Find x-range overlap first
        xAmin, xAmax = yaw[pi:ei + 1].min(), yaw[pi:ei + 1].max()
        xBmin, xBmax = yaw[ei:pnext + 1].min(), yaw[ei:pnext + 1].max()
        x_overlap_min = max(xAmin, xBmin)
        x_overlap_max = min(xAmax, xBmax)

        if x_overlap_min >= x_overlap_max:
            continue  # no horizontal overlap → no crossing possible

        # 2. Then only iterate edges that have endpoints within this overlap
        for k in range(pi, ei):
            if (max(yaw[k], yaw[k + 1]) < x_overlap_min) or (min(yaw[k], yaw[k + 1]) > x_overlap_max):
                continue
            x1, y1 = yaw[k],     vel[k]
            x2, y2 = yaw[k + 1], vel[k + 1]

            # quick AABB overlap rejection with a small tolerance
            x1min, x1max = (x1, x2) if x1 <= x2 else (x2, x1)
            y1min, y1max = (y1, y2) if y1 <= y2 else (y2, y1)

            for m in range(ei+1, pnext):
                if (max(yaw[m], yaw[m + 1]) < x_overlap_min) or (min(yaw[m], yaw[m + 1]) > x_overlap_max):
                    continue
                x3, y3 = yaw[m],     vel[m]
                x4, y4 = yaw[m + 1], vel[m + 1]

                # quick overlap check in x and y (as you requested)
                x3min, x3max = (x3, x4) if x3 <= x4 else (x4, x3)
                y3min, y3max = (y3, y4) if y3 <= y4 else (y4, y3)

                # boxes overlap?
                if (x1max < x3min) or (x3max < x1min) or (y1max < y3min) or (y3max < y1min):
                    continue  # no overlap → cannot intersect

                # precise segment intersection
                intersects, (xi, yi) = _segments_intersect((x1, y1), (x2, y2), (x3, y3), (x4, y4))
                if not intersects:
                    continue

                # store all candidates if needed
                if return_all_candidates:
                    all_cands.append((i, k, m, xi, yi))

                # keep only near-zero and above zero (small loop above x-axis)
                # if require_above_zero and yi <= 0:
                #     continue
                # if np.abs(yi) > y_close_thresh:
                #     continue

                # accept the first valid crossing for this stride
                crossings.append({
                    "stride_i": i,
                    "segA_pair": (k, k + 1),
                    "segB_pair": (m, m + 1),
                    "xy": (float(xi), float(yi))
                })
                found_for_stride = True
                break  # stop scanning B edges for this A edge

            if found_for_stride:
                break  # stop scanning A edges; we already found one small loop

    if return_all_candidates:
        return crossings, {"candidates": all_cands}
    return crossings
