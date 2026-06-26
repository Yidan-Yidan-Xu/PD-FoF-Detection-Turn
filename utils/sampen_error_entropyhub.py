"""
Lake et al. 2002 (Appendix B) — conditional probability CP = A/B, variance Vcp from EntropyHub,
and maximum relative error used for picking (m, r):

  max( σ_CP/CP , σ_CP / (-log(CP)·CP) )

where σ_CP = sqrt(Vcp). See EntropyHub SampEn(..., Vcp=True) and Lake 2002.

Per time series and fixed (m, r): with Vcp=True, one CP, one Vcp, then max-error and relative
SampEn-error scalars. With vcp=False, only SampEn is returned (vectorized over r when using
sampen_max_and_rel_errors_vs_r).

Callers should pass the raw (or detrended) series: EntropyHub defines r as a fraction of the
signal standard deviation (Chebyshev tolerance ``r * std(x)``), not z-scored unit-variance data.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import EntropyHub as EH


def _parallel_worker_count(parallel_workers: int) -> int:
    """
    parallel_workers: 1 = sequential only;
    >=2 = cap to min(parallel_workers, cpu count).
    """
    if parallel_workers <= 1:
        return 1
    cpu = os.cpu_count()
    # print(f"CPU count: {cpu}")
    return min(int(parallel_workers), cpu)


def _sampen_entropy_vs_r_no_vcp(
    x: np.ndarray, m_val: int, r_vec: np.ndarray, tau: int
) -> np.ndarray:
    """
    Fast path: one EH.SampEn call with vector r, no variance (same pattern as legacy sampen_vs_r).
    """
    x = np.asarray(x, dtype=float).ravel()
    r_vec = np.asarray(r_vec, dtype=float).reshape(-1)
    n = len(r_vec)
    if x.size < int(m_val) + 2:
        return np.full(n, np.nan)
    r_abs = _scaled_r_by_std(x, r_vec)
    out = np.empty(n, dtype=float)
    try:
        s = EH.SampEn(x, m=int(m_val), r=r_abs, tau=int(tau))[0]
        s = np.array(s, dtype=float).reshape(-1)
        out[:] = s
    except Exception:
        out[:] = np.nan
        for j, r in enumerate(r_abs):
            try:
                v = EH.SampEn(x, m=int(m_val), r=float(r), tau=int(tau))[0]
                out[j] = float(np.atleast_1d(v)[-1])
            except Exception:
                out[j] = np.nan
    return out


def _scaled_r_by_std(x: np.ndarray, r):
    """
    EntropyHub accepts an absolute radius threshold; this project uses r as
    a coefficient and converts to absolute tolerance via r * std(x).
    """
    std_x = float(np.std(np.asarray(x, dtype=float).ravel()))
    return np.asarray(r, dtype=float) * std_x


def max_error_from_cp_vcp(cp: float, vcp: float) -> float:
    """Max relative error: max(σ/CP, σ/(-log(CP)·CP)), σ = sqrt(Vcp)."""
    if not np.isfinite(cp) or cp <= 0:
        return np.nan
    if not np.isfinite(vcp) or vcp < 0:
        return np.nan
    sig = float(np.sqrt(vcp))
    if sig <= 0:
        return 0.0
    t1 = sig / cp
    neg_log = -np.log(cp)
    if neg_log <= 1e-12:
        return t1
    t2 = sig / (neg_log * cp)
    return float(max(t1, t2))


def relative_sampen_error_from_cp_vcp(cp: float, vcp: float) -> float:
    """Second term only: σ_CP / (-log(CP)·CP)."""
    if not np.isfinite(cp) or cp <= 0:
        return np.nan
    if not np.isfinite(vcp) or vcp < 0:
        return np.nan
    sig = float(np.sqrt(vcp))
    neg_log = -np.log(cp)
    if neg_log <= 1e-12:
        return np.nan
    return float(sig / (neg_log * cp))

def calc_max_relative_error(Vcp, A, B):
    if B[-1]==0:
        max_relative_error = 0
    elif (A[-1] == 0) or (A[-1]/B[-1] == 1):
        max_relative_error = np.nan
    else:
        CP = A[-1]/B[-1]
        sd = np.sqrt(abs(Vcp))
        max_relative_error = np.amax([sd/CP, sd/(-np.log(CP)*CP)])
        
    return max_relative_error

def calc_samp_relative_error(Vcp, A, B):
     if B[-1]==0:
        SampEn_relative_error = 0
     elif A[-1] == 0:
        SampEn_relative_error = np.nan
     else:
        CP = A[-1]/B[-1]
        sd = np.sqrt(abs(Vcp))
        SampEn_relative_error = sd/CP
        
     return SampEn_relative_error


def sampen_one_r_max_and_rel_errors(
    x: np.ndarray, m_val: int, r: float, tau: int, *, vcp: bool = True
) -> tuple[float, float, float]:
    """
    One sequence, one (m, r). Returns (sampen, max_error, rel_sampen_error).

    If vcp=False: SampEn only (fast); max_error and rel_sampen_error are NaN.
    If vcp=True: EntropyHub SampEn(..., Vcp=True); index m_val in S/A/B for embedding dimension m_val.
    """
    x = np.asarray(x, dtype=float).ravel()
    if x.size < int(m_val) + 2:
        return np.nan, np.nan, np.nan
    r_abs = float(_scaled_r_by_std(x, r))
    if not vcp:
        out = EH.SampEn(x, m=int(m_val), r=r_abs, tau=int(tau))
        S = np.asarray(out[0], dtype=float).ravel()
        i = int(m_val)
        return float(S[i]), np.nan, np.nan

    out = EH.SampEn(x, m=int(m_val), r=r_abs, tau=int(tau), Vcp=True)
    S, A, B, extra = out[0], out[1], out[2], out[3]
    Vcp, _Ka, _Kb = extra
    i = int(m_val)

    s_i = float(S[i])
    B_i = float(B[i])
    A_i = float(A[i])

    vcp_f = float(Vcp)
    me = calc_max_relative_error(vcp_f, A, B)
    rel = calc_samp_relative_error(vcp_f, A, B)
    return s_i, me, rel


def _sampen_one_r_job(args: tuple[int, np.ndarray, int, float, int]) -> tuple[int, float, float, float, float, float]:
    """
    Process-safe worker: run one SampEn calculation for a single r.
    Returns (index, sampen, max_error, rel_error, elapsed_s, r).
    """
    j, x, m_val, r, tau = args
    t0 = time.time()
    s, me, rel = sampen_one_r_max_and_rel_errors(x, m_val, float(r), tau, vcp=True)
    dt = time.time() - t0
    return j, s, me, rel, dt, float(r)


def sampen_max_and_rel_errors_vs_r(
    x: np.ndarray,
    m_val: int,
    r_vec: np.ndarray,
    tau: int,
    *,
    vcp: bool = True,
    parallel_workers: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vector of r: (sampen[r], max_error[r], rel_sampen_error[r]).

    If vcp=True (default): one EntropyHub call per r with Vcp=True (Lake errors).
    If vcp=False: one vectorized SampEn over r (no variance); max_error and rel_sampen_error are NaN.

    parallel_workers (only used when vcp=True): default 4; 1 = serial loop; >=2 = use at most that many
    worker processes. This avoids Python-thread GIL limits for CPU-bound workloads.
    """
    x = np.asarray(x, dtype=float).ravel()
    r_vec = np.asarray(r_vec, dtype=float).reshape(-1)
    n = len(r_vec)
    if not vcp:
        s_out = _sampen_entropy_vs_r_no_vcp(x, m_val, r_vec, tau)
        me_out = np.full(n, np.nan)
        rel_out = np.full(n, np.nan)
        return s_out, me_out, rel_out

    s_out = np.full(n, np.nan)
    me_out = np.full(n, np.nan)
    rel_out = np.full(n, np.nan)

    nw = _parallel_worker_count(parallel_workers)
    if nw <= 1:
        for j, r in enumerate(r_vec):
            t0 = time.time()
            s, me, rel = sampen_one_r_max_and_rel_errors(x, m_val, float(r), tau, vcp=True)
            dt = time.time() - t0
            # print(
            #     f"sampen_max_and_rel_errors_vs_r: j={j}/{n - 1} r={float(r)} "
            #     f"dt={dt:.4f}s s={s} me={me} rel={rel}"
            # )
            s_out[j] = s
            me_out[j] = me
            rel_out[j] = rel
        return s_out, me_out, rel_out

    job_args = [(j, x, int(m_val), float(r), int(tau)) for j, r in enumerate(r_vec)]
    with ProcessPoolExecutor(max_workers=nw) as ex:
        for j, s, me, rel, dt, r in ex.map(_sampen_one_r_job, job_args):
            # print(
            #     f"sampen_max_and_rel_errors_vs_r [parallel]: j={j}/{n - 1} r={r} "
            #     f"dt={dt:.4f}s s={s} me={me} rel={rel}"
            # )
            s_out[j] = s
            me_out[j] = me
            rel_out[j] = rel
    return s_out, me_out, rel_out


def max_error_column_name(df) -> str | None:
    """CSV column for per-sequence max error: prefer `max_error`, else legacy `lake_max_error`."""
    if "max_error" in df.columns:
        return "max_error"
    return None


def rel_sampen_error_column_name(df) -> str | None:
    """CSV column for σ_CP/(-log(CP)·CP): prefer `rel_sampen_error`, else legacy `lake_rel_sampen_error`."""
    if "rel_sampen_error" in df.columns:
        return "rel_sampen_error"
    return None
