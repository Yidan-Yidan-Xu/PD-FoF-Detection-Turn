import numpy as np
from sklearn.decomposition import NMF
import pandas as pd
from antropy import sample_entropy
import nolds
import EntropyHub as EH

def compute_vaf(X, rank=3, seed=42):
    model = NMF(n_components=rank, init='random', random_state=seed, max_iter=1000)
    W = model.fit_transform(np.maximum(X, 0))  # ensure non-negative
    H = model.components_
    X_hat = np.dot(W, H)
    sse = np.sum((X - X_hat) ** 2)
    sst = np.sum((X - np.mean(X)) ** 2)
    vaf = 1 - sse / sst
    return vaf


def compute_vaf_avg_over_repeats(
    X_time_by_channels,
    rank: int,
    n_repeats: int = 5,
    base_seed: int = 42,
):
    """
    Mean VAF for a given matrix and rank by repeating NMF with different random seeds.

    Matches ``FA_VAF_find_optimal_rank.py`` / turn-level pipeline:

    - ``X_time_by_channels`` is ``(T, C)`` (time × channels, e.g. ax…gz).
    - If ``T > C``, transpose to ``(C, T)`` before NMF (channels × time).
    - If any values are negative, shift by global min so the matrix is non-negative.
    - Average ``compute_vaf`` over ``n_repeats`` seeds ``base_seed, base_seed+1, ...``.
    """
    X = np.asarray(X_time_by_channels, dtype=float)
    if X.size == 0:
        return float("nan")
    # If compute_vaf expects (channels × time), transpose when time is the long axis
    X_use = X.T.copy() if X.shape[0] > X.shape[1] else X.copy()
    min_val = X_use.min()
    if min_val < 0:
        X_use = X_use - min_val
    vafs = []
    for i in range(int(n_repeats)):
        seed = int(base_seed) + i
        vafs.append(compute_vaf(X_use, rank=int(rank), seed=seed))
    return float(np.mean(vafs))


def extract_movement_complexity_features_original(session_data_windows):
    features = {}

    # --- Movement complexity within each turn ---
    channel_names = ['ax', 'ay', 'az', 'gx', 'gy', 'gz']
    sampen_per_channel = {ch: [] for ch in channel_names}

    for window in session_data_windows:
        for i, ch in enumerate(channel_names):
            series = window[ch]  # Get the time series of this channel
            try:
                sampen_per_channel[ch].append(sample_entropy(series))
            except:
                sampen_per_channel[ch].append(np.nan)

    # Average for each channel
    features.update({f'sampen_{ch}': sampen_per_channel[ch] for ch in channel_names})

    turns_vaf = []

    # --- VAF from NMF on each turn (2D matrix: time × channel) ---
    for i, win in enumerate(session_data_windows):
        matrix = win.to_numpy()
        vaf = compute_vaf(matrix, rank=3)
        turns_vaf.append(vaf)

    features['vaf_nmf3'] = turns_vaf

    return pd.DataFrame(features)

def extract_movement_complexity_features(
    session_data_windows,
    *,
    sampen_m=2,
    sampen_r=0.2,
    sampen_tau=1,
    vaf_rank=3,
    include_maxlyap_dfa=True,
):
    """
    Extract movement complexity features per window.

    Parameters
    ----------
    session_data_windows : list[pd.DataFrame]
        Each window is a DataFrame with columns: ['ax','ay','az','gx','gy','gz'].
    sampen_m, sampen_r, sampen_tau : int / float
        EntropyHub SampEn embedding dimension, tolerance, and delay.
    vaf_rank : int
        NMF rank for VAF (column name: ``vaf_nmf{vaf_rank}``).
    include_maxlyap_dfa : bool
        If True, compute max Lyapunov and DFA per channel (slow).

    Returns
    -------
    pd.DataFrame
        One row per window with columns:
          - sampen_ax/ay/az/gx/gy/gz
          - maxlyap_* / dfa_* (only if include_maxlyap_dfa)
          - vaf_nmf{vaf_rank}
    """
    features = {}

    channel_names = ['ax', 'ay', 'az', 'gx', 'gy', 'gz']
    sampen_per_channel = {ch: [] for ch in channel_names}
    maxlyap_per_channel = {ch: [] for ch in channel_names}
    dfa_per_channel = {ch: [] for ch in channel_names}

    m = int(sampen_m)
    r = float(sampen_r)
    tau = int(sampen_tau)
    vaf_col = f"vaf_nmf{int(vaf_rank)}"

    for win in session_data_windows:
        for ch in channel_names:
            x = win[ch].to_numpy(dtype=float)

            # Sample Entropy (EntropyHub); r is fraction of std(x)
            try:
                S = EH.SampEn(x, m=m, r=r, tau=tau)[0]
                val = S[-1] if isinstance(S, (list, np.ndarray)) else float(S)
                sampen_per_channel[ch].append(float(val))
            except Exception:
                sampen_per_channel[ch].append(np.nan)

            if include_maxlyap_dfa:
                # Maximum Lyapunov exponent
                try:
                    maxlyap_per_channel[ch].append(
                        nolds.lyap_r(x, emb_dim=6, lag=1, min_tsep=10, trajectory_len=20)
                    )
                except Exception:
                    maxlyap_per_channel[ch].append(np.nan)

                # Detrended Fluctuation Analysis
                try:
                    dfa_per_channel[ch].append(nolds.dfa(x))
                except Exception:
                    dfa_per_channel[ch].append(np.nan)

    # Assemble per-channel features
    features.update({f'sampen_{ch}': sampen_per_channel[ch] for ch in channel_names})
    if include_maxlyap_dfa:
        features.update({f'maxlyap_{ch}': maxlyap_per_channel[ch] for ch in channel_names})
        features.update({f'dfa_{ch}': dfa_per_channel[ch] for ch in channel_names})

    # VAF from NMF
    turns_vaf = []
    for win in session_data_windows:
        try:
            matrix = win.to_numpy()
            vaf = compute_vaf(matrix, rank=int(vaf_rank))
            turns_vaf.append(vaf)
        except Exception:
            turns_vaf.append(np.nan)
    features[vaf_col] = turns_vaf

    return pd.DataFrame(features)