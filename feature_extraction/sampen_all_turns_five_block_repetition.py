"""
Pipeline (five-block turn variant) — same role as sampen_m_r_curves_entropyhub_duplicate_turn.py,
but each turn is **not** extended with extend_turn_segment_shifted(min_duration).

Instead, **every** detected turn is replaced by **N_BLOCKS = 5** stitched copies (1 original + 4 repeats)
using shifted junctions (duplicate_seg_shifted_n_blocks), then Sample Entropy, max_error, and
rel_sampen_error are computed on that long segment (per channel, m, r).

0) Optional Pass 1: AR(BIC) on the five-block segments — set RUN_PASS1_AR_BIC = True; saves m* CSVs.
1) Full recompute: long CSV over **all** participant–session–turns (IMU loaded once per session in ``main()``).
   SampEn is computed **one channel at a time**; each channel is written to its own CSV under
   ``sampen_five_block_by_channel/``, then tables are merged for aggregates and plots (lower peak memory).
2) Median SampEn / max error / relative SampEn error per channel and m; save aggregate CSVs + plots.

Output directory: .../SampEn_m_r_five_block_turn/
"""

import gc
import os
import sys
from pathlib import Path
from typing import Optional

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from glob import glob
from utils.tools import apply_acc_g_to_ms2
from algorithms.turn_detection import turn_detection_algorithms as alg
from utils.sampen_error_entropyhub import (
    max_error_column_name,
    rel_sampen_error_column_name,
    sampen_max_and_rel_errors_vs_r,
)

try:
    from statsmodels.tsa.ar_model import ar_select_order
except ImportError:
    ar_select_order = None

# =======================
# Paths & I/O
# =======================
dataset_dir = project_root / "datasets" / "Public_FoG_dataset"
imu_dir = dataset_dir / "IMU"
meta_csv = dataset_dir / "PDFEinfo.csv"
out_dir = (
    project_root
    / "outputs"
    / "FoG_dataset_outputs"
    / "analysis"
    / "feature analysis"
    / "movecomplex_optimal_parameter"
    / "SampEn_m_r_five_block_turn"
)
plots_bic_dir = out_dir / "plots_bic_m_star"
out_dir.mkdir(parents=True, exist_ok=True)
plots_bic_dir.mkdir(parents=True, exist_ok=True)

raw_list = [
    "Time [s]",
    "ACC ML [g]",
    "ACC AP [g]",
    "ACC SI [g]",
    "GYR ML [deg/s]",
    "GYR AP [deg/s]",
    "GYR SI [deg/s]",
]
rename_list = ["timestamp", "ax", "ay", "az", "gx", "gy", "gz"]

CH_ORDER = ["ax", "ay", "az", "gx", "gy", "gz"]
CH_LABEL = {"ax": "AX", "ay": "AY", "az": "AZ", "gx": "GX", "gy": "GY", "gz": "GZ"}
LABELS = list(CH_LABEL.values())

R_VALUES = np.round(np.arange(0.1, 1.0 + 1e-9, 0.1), 2)
R_VALUES_BIC = np.round(np.arange(0.05, 1.0 + 1e-9, 0.05), 2)
# m grid for SampEn: non-None = use this list; None = use 1..max(AR BIC m*) per Pass 1 (requires RUN_PASS1_AR_BIC)
M_STAR_MANUAL = [1, 2, 3, 4, 5, 6]
RUN_PASS1_AR_BIC = False  # True: run AR(BIC) on five-block segments, save m* tables, then SampEn

PLOT_MARKERSIZE = 3

sample_frequency = 128
intra_turn_threshold = 3
tau = 1
AR_MAXLAG = 20
MIN_LEN_AR = 40

IMU_COLS = ["ax", "ay", "az", "gx", "gy", "gz"]

N_EXTRA_REPEATS = 4
N_BLOCKS = 1 + N_EXTRA_REPEATS


def turn_wall_duration_s(seg: pd.DataFrame) -> float:
    t = seg["timestamp"].values.astype(float)
    return float(t[-1] - t[0]) if len(t) >= 2 else 0.0


def duplicate_seg_shifted_n_blocks(seg: pd.DataFrame, n_blocks: int) -> pd.DataFrame:
    seg = seg.copy().reset_index(drop=True)
    if seg.empty or n_blocks < 1:
        return seg
    if n_blocks == 1:
        return seg
    if len(seg) < 2:
        return seg

    period = float(seg["timestamp"].iloc[-1] - seg["timestamp"].iloc[0])
    if period <= 0:
        return seg

    extended = seg.copy()
    for n_dup in range(1, n_blocks):
        last_row = extended.iloc[-1]
        block = seg.copy()
        for c in IMU_COLS:
            block[c] = block[c].astype(float) + float(last_row[c] - seg[c].iloc[0])
        block["timestamp"] = seg["timestamp"].astype(float) + period * n_dup
        block = block.iloc[1:].reset_index(drop=True)
        extended = pd.concat([extended, block], ignore_index=True)
    return extended


def ar_order_bic(segment: np.ndarray, maxlag: int) -> int:
    if ar_select_order is None:
        return 1
    segment = np.asarray(segment, dtype=float).ravel()
    n = len(segment)
    if n < maxlag + 5:
        maxlag = max(1, n - 5)
    if maxlag < 1:
        return 1
    try:
        res = ar_select_order(segment, maxlag=maxlag, ic="bic", trend="c")
        lags = res.ar_lags
        return int(max(lags)) if lags is not None and len(lags) > 0 else 1
    except Exception:
        return 1


def fes_to_group(score) -> str:
    try:
        return "Low FoF" if int(score) < 23 else "High FoF"
    except Exception:
        return None


def compute_max_error_from_df(df: pd.DataFrame, m_value: int, r_values: np.ndarray) -> dict:
    """Per channel: median max_error across turns at each r."""
    col = max_error_column_name(df)
    out = {}
    for ch in LABELS:
        max_err_vals = []
        df_chm = df[(df["channel"] == ch) & (df["m"] == m_value)]
        if col is None:
            for _r in r_values:
                max_err_vals.append(np.nan)
            out[ch] = (r_values, np.array(max_err_vals, dtype=float))
            continue
        for r in r_values:
            sub = df_chm[df_chm["r"] == float(r)]
            vals = sub[col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            max_err_vals.append(float(np.median(vals)) if vals.size > 0 else np.nan)
        out[ch] = (r_values, np.array(max_err_vals, dtype=float))
    return out


def compute_relative_sampen_error_from_df(df: pd.DataFrame, m_value: int, r_values: np.ndarray) -> dict:
    col = rel_sampen_error_column_name(df)
    out = {}
    for ch in LABELS:
        err_vals = []
        df_chm = df[(df["channel"] == ch) & (df["m"] == m_value)]
        if col is None:
            for _r in r_values:
                err_vals.append(np.nan)
            out[ch] = (r_values, np.array(err_vals, dtype=float))
            continue
        for r in r_values:
            sub = df_chm[df_chm["r"] == float(r)]
            vals = sub[col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            err_vals.append(float(np.median(vals)) if vals.size > 0 else np.nan)
        out[ch] = (r_values, np.array(err_vals, dtype=float))
    return out


def plot_max_error_curves(max_error_dict_by_m: dict, out_path: str, title_suffix: str):
    ncols, nrows = 3, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 8), dpi=150, sharex=True, sharey=False)
    axes = axes.ravel()
    for idx, ch in enumerate(LABELS):
        ax = axes[idx]
        for m_val, ch_dict in max_error_dict_by_m.items():
            r, max_err_y = ch_dict[ch]
            ax.plot(r, max_err_y, marker="o", markersize=PLOT_MARKERSIZE, label=f"m={m_val}")
        ax.set_title(ch)
        ax.set_xlabel("r")
        ax.set_ylabel("Max error (median)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_relative_sampen_error_curves(
    err_dict_by_m: dict, out_path: str, title_suffix: str
):
    ncols, nrows = 3, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 8), dpi=150, sharex=True, sharey=False)
    axes = axes.ravel()
    for idx, ch in enumerate(LABELS):
        ax = axes[idx]
        for m_val, edict in err_dict_by_m.items():
            r, Ev = edict[ch]
            ax.plot(r, Ev, marker="o", markersize=PLOT_MARKERSIZE, label=f"m={m_val}")
        ax.set_title(ch)
        ax.set_xlabel("r")
        ax.set_ylabel(r"Relative sample entropy error (median)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_max_error_and_rel_to_csv(max_error_dict_by_m: dict, rel_err_dict_by_m: dict, out_dir_path: str):
    max_error_rows = []
    rel_rows = []
    for m_val, ch_dict in max_error_dict_by_m.items():
        for ch in LABELS:
            r_vals, me_vals = ch_dict[ch]
            for r, me in zip(r_vals, me_vals):
                max_error_rows.append(
                    {"channel": ch, "m": int(m_val), "r": float(r), "max_error": float(me)}
                )
    for m_val, edict in rel_err_dict_by_m.items():
        for ch in LABELS:
            r_vals, e_vals = edict[ch]
            for r, e in zip(r_vals, e_vals):
                rel_rows.append(
                    {
                        "channel": ch,
                        "m": int(m_val),
                        "r": float(r),
                        "relative_sampen_error": float(e),
                    }
                )
    if max_error_rows:
        pd.DataFrame(max_error_rows).to_csv(
            os.path.join(out_dir_path, "max_error_per_channel_m_r.csv"), index=False
        )
        print(f"Saved max error table -> {out_dir_path}/max_error_per_channel_m_r.csv")
    if rel_rows:
        pd.DataFrame(rel_rows).to_csv(
            os.path.join(out_dir_path, "relative_sampen_error_per_channel_m_r.csv"),
            index=False,
        )
        print(
            f"Saved relative SampEn error table -> {out_dir_path}/relative_sampen_error_per_channel_m_r.csv"
        )


def run_pass1_ar_bic_five_block(sessions: list):
    """AR(BIC) on five-block segments (same geometry as SampEn recompute)."""
    m_star = {ch: 1 for ch in CH_ORDER}
    ar_m_rows = []

    if ar_select_order is None:
        print("Warning: statsmodels not found; AR order selection skipped.")
        return m_star, ar_m_rows

    print("Pass 1: AR(BIC) per channel on five-block turn segments...")

    for sess in sessions:
        participant = sess["participant"]
        session_number = sess["session"]
        imu = sess["imu"]
        turns = sess["turns"]

        for turn_idx, (t0, t1) in enumerate(turns, start=1):
            seg = imu[(imu["timestamp"] >= t0) & (imu["timestamp"] <= t1)]
            if seg.empty:
                continue
            seg0 = seg.copy().reset_index(drop=True)
            turn_duration_s = turn_wall_duration_s(seg0)
            seg = duplicate_seg_shifted_n_blocks(seg0, N_BLOCKS)
            if seg.empty:
                continue

            for ch in CH_ORDER:
                x = seg[ch].to_numpy(dtype=float)
                if x.size < MIN_LEN_AR:
                    continue
                maxlag = min(AR_MAXLAG, max(1, x.size - 5))
                if maxlag < 1:
                    continue
                order = ar_order_bic(x, maxlag)
                m_star[ch] = max(m_star[ch], order)
                ar_m_rows.append(
                    {
                        "participant": participant,
                        "session": session_number,
                        "turn_id": turn_idx,
                        "channel": CH_LABEL[ch],
                        "m_selected": order,
                        "turn_duration_s": float(turn_duration_s),
                        "n_extra_repeats": int(N_EXTRA_REPEATS),
                        "n_blocks": int(N_BLOCKS),
                    }
                )

    for ch in CH_ORDER:
        m_star[ch] = max(1, min(m_star[ch], AR_MAXLAG))
        print(f"  {ch} ({CH_LABEL[ch]}): m* = {m_star[ch]}")

    return m_star, ar_m_rows


LONG_TABLE_COLUMNS = [
    "participant",
    "session",
    "turn_id",
    "t_start",
    "t_end",
    "n_samples",
    "turn_duration_s",
    "n_extra_repeats",
    "n_blocks",
    "n_duplicate_cycles",
    "repetition_scheme",
    "fof_score",
    "fof_group",
    "channel",
    "m",
    "r",
    "sampen",
    "max_error",
    "rel_sampen_error",
]


def recompute_sampen_five_block_and_save(
    sessions: list, m_values, r_values: np.ndarray, out_csv: str, out_dir_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Per-channel SampEn: for each channel, accumulate rows, save ``sampen_five_block_by_channel/<ch>.csv``,
    then concatenate to ``out_csv`` (full long table).
    """
    m_values = np.atleast_1d(np.asarray(m_values, dtype=int)).ravel()
    m_values = np.unique(m_values)
    r_vec = np.asarray(r_values, dtype=float)

    base = Path(out_dir_path) if out_dir_path else Path(out_csv).parent
    chunk_dir = base / "sampen_five_block_by_channel"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    for ch in CH_ORDER:
        rows: list = []
        ch_label = CH_LABEL[ch]
        for sess in sessions:
            participant = sess["participant"]
            session_number = sess["session"]
            imu = sess["imu"]
            turns = sess["turns"]
            fof_score = sess["fof_score"]
            fof_group = sess["fof_group"]

            for turn_idx, (t0, t1) in enumerate(turns, start=1):
                seg = imu[(imu["timestamp"] >= t0) & (imu["timestamp"] <= t1)]
                if seg.empty:
                    continue
                seg0 = seg.copy().reset_index(drop=True)
                turn_duration_s = turn_wall_duration_s(seg0)
                seg = duplicate_seg_shifted_n_blocks(seg0, N_BLOCKS)
                if seg.empty:
                    continue
                n_samples = int(len(seg))

                x = seg[ch].to_numpy(dtype=float)
                for m_val in m_values:
                    if x.size < (m_val + 2):
                        continue
                    S, ME, REL = sampen_max_and_rel_errors_vs_r(
                        x, int(m_val), r_vec, int(tau), parallel_workers=11
                    )
                    for r, val, me, rel in zip(r_vec, S, ME, REL):
                        if not np.isfinite(val):
                            continue
                        rows.append(
                            {
                                "participant": participant,
                                "session": session_number,
                                "turn_id": turn_idx,
                                "t_start": float(t0),
                                "t_end": float(t1),
                                "n_samples": n_samples,
                                "turn_duration_s": float(turn_duration_s),
                                "n_extra_repeats": int(N_EXTRA_REPEATS),
                                "n_blocks": int(N_BLOCKS),
                                "n_duplicate_cycles": int(N_EXTRA_REPEATS),
                                "repetition_scheme": "five_block",
                                "fof_score": fof_score,
                                "fof_group": fof_group,
                                "channel": ch_label,
                                "m": int(m_val),
                                "r": float(r),
                                "sampen": float(val),
                                "max_error": float(me) if np.isfinite(me) else np.nan,
                                "rel_sampen_error": float(rel) if np.isfinite(rel) else np.nan,
                            }
                        )

        part_path = chunk_dir / f"{ch}.csv"
        df_ch = pd.DataFrame(rows, columns=LONG_TABLE_COLUMNS) if rows else pd.DataFrame(columns=LONG_TABLE_COLUMNS)
        df_ch.to_csv(part_path, index=False)
        print(f"Saved per-channel table -> {part_path} ({len(df_ch)} rows)")
        del rows, df_ch
        gc.collect()

    parts = [chunk_dir / f"{ch}.csv" for ch in CH_ORDER]
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(out_csv, index=False)
    print(f"Merged SampEn m={list(m_values)} long table -> {out_csv} ({len(df)} rows)")
    return df


def compute_median_sampen_from_df(df: pd.DataFrame, m_values: np.ndarray, r_values: np.ndarray) -> dict:
    out = {}
    for ch in LABELS:
        out[ch] = {}
        for m_val in m_values:
            med_vals = []
            df_chm = df[(df["channel"] == ch) & (df["m"] == int(m_val))]
            for r in r_values:
                vals = df_chm[df_chm["r"] == float(r)]["sampen"].to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                med_vals.append(float(np.median(vals)) if vals.size > 0 else np.nan)
            out[ch][int(m_val)] = (r_values, np.array(med_vals, dtype=float))
    return out


def plot_sampen_vs_r_curves(
    median_sampen_by_ch: dict, m_values: np.ndarray, out_path: str, title_suffix: str
):
    ncols, nrows = 3, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 8), dpi=150, sharex=True, sharey=False)
    axes = axes.ravel()
    for idx, ch in enumerate(LABELS):
        ax = axes[idx]
        for m_val in m_values:
            if m_val not in median_sampen_by_ch[ch]:
                continue
            r, med = median_sampen_by_ch[ch][m_val]
            ax.plot(r, med, marker="o", label=f"m={m_val}", markersize=PLOT_MARKERSIZE)
        ax.set_title(ch)
        ax.set_xlabel("r")
        ax.set_ylabel("Sample Entropy (median)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=300)
    plt.close()


def main():
    if not os.path.exists(meta_csv):
        raise FileNotFoundError(f"Meta CSV not found: {meta_csv}")
    meta = pd.read_csv(meta_csv)

    # --- Load all participant–session IMU once; downstream steps only consume `sessions` (no re-read) ---
    sessions = []
    for id_name in meta["ID"].unique():
        participant = id_name[-2:]
        parti_files = sorted(glob(str(imu_dir / f"SUB{participant}_[0-9]*.txt")))
        for file in parti_files:
            session_number = int(os.path.basename(file).split("_")[1].split(".")[0])
            try:
                session_data = pd.read_csv(file, delimiter="\t")
            except Exception:
                continue
            if not set(raw_list).issubset(session_data.columns):
                continue
            imu = session_data[raw_list].copy()
            imu.columns = rename_list
            apply_acc_g_to_ms2(imu)
            imu["dt"] = imu["timestamp"].diff().fillna(0)
            score_series = meta.loc[
                (meta["ID"] == f"PDFE{participant}"),
                f"Session {session_number} - FES-I (score)",
            ]
            fof_score = score_series.values[0] if len(score_series) > 0 else np.nan
            fof_group = fes_to_group(fof_score) if pd.notna(fof_score) else None
            turns, _, _ = alg.detect_turns_benchmark_adjusted_v1(
                imu, sample_frequency, intra_turn_threshold
            )
            sessions.append(
                {
                    "participant": participant,
                    "session": session_number,
                    "imu": imu,
                    "turns": turns,
                    "fof_score": fof_score,
                    "fof_group": fof_group,
                }
            )
    print(f"Loaded {len(sessions)} participant-session IMU records (single disk read each).")

    # Optional Pass 1: AR(BIC) order selection on five-block segments (same geometry as SampEn)
    m_star = {ch: 1 for ch in CH_ORDER}
    ar_m_rows: list = []
    if RUN_PASS1_AR_BIC:
        m_star, ar_m_rows = run_pass1_ar_bic_five_block(sessions)
        m_star_rows = [
            {"channel": CH_LABEL[ch], "channel_key": ch, "m_star": m_star[ch]}
            for ch in CH_ORDER
        ]
        pd.DataFrame(m_star_rows).to_csv(
            os.path.join(str(out_dir), "ar_bic_m_star_per_channel.csv"), index=False
        )
        print(f"Saved AR BIC m* -> {out_dir}/ar_bic_m_star_per_channel.csv")

        if ar_m_rows:
            df_ar_m = pd.DataFrame(ar_m_rows)
            ar_m_long_csv = os.path.join(str(out_dir), "ar_bic_m_distribution_long.csv")
            df_ar_m.to_csv(ar_m_long_csv, index=False)
            print(f"Saved AR BIC m distribution (long) -> {ar_m_long_csv}")
            summary_rows = []
            for ch in CH_ORDER:
                label = CH_LABEL[ch]
                sub = df_ar_m[df_ar_m["channel"] == label]["m_selected"]
                if len(sub) == 0:
                    continue
                summary_rows.append(
                    {
                        "channel": label,
                        "count": len(sub),
                        "mean": float(sub.mean()),
                        "std": float(sub.std()),
                        "min": int(sub.min()),
                        "max": int(sub.max()),
                        "p50": float(sub.quantile(0.50)),
                        "p75": float(sub.quantile(0.75)),
                        "p90": float(sub.quantile(0.90)),
                    }
                )
            if summary_rows:
                pd.DataFrame(summary_rows).to_csv(
                    os.path.join(str(out_dir), "ar_bic_m_distribution_summary.csv"),
                    index=False,
                )
                print(
                    f"Saved AR BIC m distribution summary -> {out_dir}/ar_bic_m_distribution_summary.csv"
                )

    bic_csv = os.path.join(str(out_dir), "sampen_turn_grid_long_m1_to_mstar_five_block.csv")

    if M_STAR_MANUAL is not None:
        m_values_bic = np.atleast_1d(np.asarray(M_STAR_MANUAL, dtype=int)).ravel()
        m_values_bic = np.unique(m_values_bic)
    else:
        if not RUN_PASS1_AR_BIC:
            print(
                "Warning: M_STAR_MANUAL is None but RUN_PASS1_AR_BIC is False; "
                "using m = 1..6. Set RUN_PASS1_AR_BIC=True or set M_STAR_MANUAL."
            )
            m_values_bic = np.arange(1, 7, dtype=int)
        else:
            m_star_upper = max(1, min(max(m_star.values()), AR_MAXLAG))
            m_values_bic = np.arange(1, m_star_upper + 1, dtype=int)
    r_values_bic = R_VALUES_BIC
    print(f"Five-block pipeline: m = {list(m_values_bic)}, r = 0.05..1 step 0.05, N_BLOCKS={N_BLOCKS}")

    df_bic = recompute_sampen_five_block_and_save(
        sessions, m_values_bic, r_values_bic, bic_csv, out_dir_path=str(out_dir)
    )

    median_sampen_by_ch = compute_median_sampen_from_df(df_bic, m_values_bic, r_values_bic)
    max_error_dict_by_m = {}
    rel_err_dict_by_m = {}
    for m_val in m_values_bic:
        max_error_dict_by_m[m_val] = compute_max_error_from_df(
            df_bic, m_value=m_val, r_values=r_values_bic
        )
        rel_err_dict_by_m[m_val] = compute_relative_sampen_error_from_df(
            df_bic, m_value=m_val, r_values=r_values_bic
        )
    save_max_error_and_rel_to_csv(max_error_dict_by_m, rel_err_dict_by_m, str(out_dir))

    title_suffix = f"(five-block, m={list(m_values_bic)}, r=0.05–1 step 0.05)"
    plot_sampen_vs_r_curves(
        median_sampen_by_ch,
        m_values_bic,
        out_path=os.path.join(str(plots_bic_dir), "median_sampen_vs_r_per_channel.png"),
        title_suffix=title_suffix,
    )
    plot_max_error_curves(
        max_error_dict_by_m,
        out_path=os.path.join(str(plots_bic_dir), "max_error_vs_r_per_channel.png"),
        title_suffix=title_suffix,
    )
    plot_relative_sampen_error_curves(
        rel_err_dict_by_m,
        out_path=os.path.join(str(plots_bic_dir), "relative_sampen_error_vs_r_per_channel.png"),
        title_suffix=title_suffix,
    )
    print(f"Saved plots to {plots_bic_dir}")
    print("All tasks completed.")


if __name__ == "__main__":
    main()
