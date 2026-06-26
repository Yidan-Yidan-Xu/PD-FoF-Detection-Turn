"""
Aggregate turn-level features to participant-session level from a turn table.

Input (default):
    outputs/FoG_dataset_outputs/ACII results/features_combined/turn_features_combined_fillnan0.csv

Outputs (default, controlled by booleans below):
1) Session mean table:
    outputs/FoG_dataset_outputs/ACII results/features_combined/turn_features_combined_fillnan0_session_mean.csv
2) Session random-turn table:
    outputs/FoG_dataset_outputs/ACII results/features_combined/turn_features_combined_fillnan0_session_random_turn.csv
3) ICC table (feature vs fof_score on session-mean table, R ``irr::icc``):
    outputs/FoG_dataset_outputs/ACII results/features_combined/turn_features_combined_fillnan0_session_mean_icc_vs_fof.csv
4) ICC table after z-score standardization of each pair (feature, fof_score):
    outputs/FoG_dataset_outputs/ACII results/features_combined/turn_features_combined_fillnan0_session_mean_icc_vs_fof_zscore.csv
5) ICC table (feature vs fof_score on session-random-turn table, R ``irr::icc``):
    outputs/FoG_dataset_outputs/ACII results/features_combined/turn_features_combined_fillnan0_session_random_turn_icc_vs_fof.csv
6) ICC table after z-score standardization on session-random-turn table:
    outputs/FoG_dataset_outputs/ACII results/features_combined/turn_features_combined_fillnan0_session_random_turn_icc_vs_fof_zscore.csv
7) Session mean/median/std/range table:
    session_mean_median_turn_features_combined_fillnan0.csv
    Columns: participant, session, n_turns, fof_score, fof_group,
    then per turn feature: {feat}_mean, {feat}_median, {feat}_std, {feat}_range
8) Session mean/median vs FoF correlation table (optional, separate toggle):
    session_median_mean_feature_correlation_results/session_median_mean_feature_correlation_all_features.csv
    One row per feature: mean/median each 5 cols + sign-consistency check; one shared
    turn_Is_significant_{Bonferroni} column at the end. Bonferroni applied separately for
    mean and median (m=#features each).
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from utils.corr_fof import compute_turn_correlations_core

IN_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "FoG_dataset_outputs"
    / "ACII results"
    / "features_combined"
    / "turn_features_combined_fillnan0.csv"
)
OUT_CSV = IN_CSV.with_name("turn_features_combined_fillnan0_session_mean.csv")
OUT_RANDOM_CSV = IN_CSV.with_name("turn_features_combined_fillnan0_session_random_turn.csv")
OUT_ICC_CSV = IN_CSV.with_name("turn_features_combined_fillnan0_session_mean_icc_vs_fof.csv")
OUT_ICC_Z_CSV = IN_CSV.with_name("turn_features_combined_fillnan0_session_mean_icc_vs_fof_zscore.csv")
OUT_RANDOM_ICC_CSV = IN_CSV.with_name("turn_features_combined_fillnan0_session_random_turn_icc_vs_fof.csv")
OUT_RANDOM_ICC_Z_CSV = IN_CSV.with_name("turn_features_combined_fillnan0_session_random_turn_icc_vs_fof_zscore.csv")
OUT_MEAN_MEDIAN_CSV = IN_CSV.with_name("session_mean_median_turn_features_combined_fillnan0.csv")
FEATURES_COMBINED_DIR = IN_CSV.parent
TURN_CORR_CSV = (
    FEATURES_COMBINED_DIR
    / "turn_feature_correlation_results"
    / "turn_feature_correlation_all_features.csv"
)
SESSION_MEDIAN_MEAN_CORR_DIR = (
    FEATURES_COMBINED_DIR / "session_median_mean_feature_correlation_results"
)
SESSION_MEDIAN_MEAN_CORR_CSV = (
    SESSION_MEDIAN_MEAN_CORR_DIR / "session_median_mean_feature_correlation_all_features.csv"
)
TURN_CORR_BONF_COL = "Is_significant_0.000178"
TURN_CORR_SIG_COL = f"turn_{TURN_CORR_BONF_COL}"
CORR_ALPHA = 0.05
SESSION_CORR_EXCLUDE_COLS = ["participant", "session", "fof_score", "fof_group", "n_turns"]
RANDOM_SEED = 42

# Toggle outputs
GENERATE_SESSION_MEAN_CSV = False
GENERATE_SESSION_RANDOM_TURN_CSV = False
GENERATE_SESSION_MEAN_MEDIAN_CSV = True
GENERATE_SESSION_MEAN_MEDIAN_CORR = True
GENERATE_ICC_CSV = False
GENERATE_ICC_ZSCORE_CSV = False
GENERATE_RANDOM_TURN_ICC_CSV = False
GENERATE_RANDOM_TURN_ICC_ZSCORE_CSV = False
ICC_SIGNIFICANCE_ALPHA = 0.05


def _compute_icc_with_r_irr(
    out_df: pd.DataFrame,
    id_cols: List[str],
    out_path: Path,
    *,
    apply_zscore: bool = False,
) -> pd.DataFrame:
    """
    Compute ICC per feature vs fof_score using R ``irr::icc`` with:
        model="oneway", type="consistency", unit="single"
    """
    if "fof_score" not in out_df.columns:
        raise SystemExit("fof_score column is required for ICC output.")

    id_cols_set = set(id_cols + ["n_turns", "fof_score"])
    feature_cols = [
        c
        for c in out_df.columns
        if c not in id_cols_set and pd.api.types.is_numeric_dtype(out_df[c])
    ]
    if not feature_cols:
        raise SystemExit("No numeric feature columns found for ICC.")

    work_df = out_df[id_cols + ["fof_score"] + feature_cols].copy()

    with tempfile.TemporaryDirectory(prefix="icc_r_") as td:
        td_path = Path(td)
        in_csv = td_path / "session_mean_for_icc.csv"
        out_csv = td_path / "icc_out.csv"
        r_script = td_path / "run_icc.R"

        work_df.to_csv(in_csv, index=False, encoding="utf-8")

        r_code = r'''
suppressWarnings(suppressMessages(library(irr)))

in_csv <- commandArgs(trailingOnly=TRUE)[1]
out_csv <- commandArgs(trailingOnly=TRUE)[2]
z_flag <- commandArgs(trailingOnly=TRUE)[3]
use_z <- as.logical(z_flag)

df <- read.csv(in_csv, check.names=FALSE)
id_cols <- c("participant", "session")
feat_cols <- setdiff(colnames(df), c(id_cols, "n_turns", "fof_score"))

rows <- list()
k <- 1
for (feat in feat_cols) {
  x <- suppressWarnings(as.numeric(df[[feat]]))
  y <- suppressWarnings(as.numeric(df[["fof_score"]]))
  if (isTRUE(use_z)) {
    x <- as.numeric(scale(x))
    y <- as.numeric(scale(y))
  }
  ok <- is.finite(x) & is.finite(y)
  n_ok <- sum(ok)
  if (n_ok < 2) {
    rows[[k]] <- data.frame(
      feature=feat,
      icc_type="icc(model='oneway', type='consistency', unit='single')",
      input_scale=ifelse(isTRUE(use_z), "zscore", "raw"),
      n_targets=n_ok,
      icc=NA_real_,
      lbound=NA_real_,
      ubound=NA_real_,
      F=NA_real_,
      df1=NA_real_,
      df2=NA_real_,
      p_value=NA_real_,
      stringsAsFactors=FALSE
    )
    k <- k + 1
    next
  }
  ratings <- cbind(x[ok], y[ok])
  fit <- tryCatch(
    irr::icc(
      ratings,
      model="oneway",
      type="consistency",
      unit="single"
    ),
    error=function(e) NULL
  )
  if (is.null(fit)) {
    rows[[k]] <- data.frame(
      feature=feat,
      icc_type="icc(model='oneway', type='consistency', unit='single')",
      input_scale=ifelse(isTRUE(use_z), "zscore", "raw"),
      n_targets=n_ok,
      icc=NA_real_,
      lbound=NA_real_,
      ubound=NA_real_,
      F=NA_real_,
      df1=NA_real_,
      df2=NA_real_,
      p_value=NA_real_,
      stringsAsFactors=FALSE
    )
  } else {
    rows[[k]] <- data.frame(
      feature=feat,
      icc_type="icc(model='oneway', type='consistency', unit='single')",
      input_scale=ifelse(isTRUE(use_z), "zscore", "raw"),
      n_targets=n_ok,
      icc=as.numeric(fit$value),
      lbound=as.numeric(fit$lbound),
      ubound=as.numeric(fit$ubound),
      F=as.numeric(fit$Fvalue),
      df1=as.numeric(fit$df1),
      df2=as.numeric(fit$df2),
      p_value=as.numeric(fit$p.value),
      stringsAsFactors=FALSE
    )
  }
  k <- k + 1
}

out <- do.call(rbind, rows)
out <- out[order(out$feature), , drop=FALSE]
write.csv(out, out_csv, row.names=FALSE)
'''
        r_script.write_text(r_code, encoding="utf-8")

        try:
            subprocess.run(
                ["Rscript", str(r_script), str(in_csv), str(out_csv), str(apply_zscore)],
                check=True,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError as e:
            raise SystemExit(
                "Rscript not found. Please install R and ensure Rscript is in PATH."
            ) from e
        except subprocess.CalledProcessError as e:
            raise SystemExit(
                "R ICC step failed. Ensure R package 'irr' is installed.\n"
                f"stdout:\n{e.stdout}\n\nstderr:\n{e.stderr}"
            ) from e

        icc_df = pd.read_csv(out_csv)

    p = pd.to_numeric(icc_df.get("p_value"), errors="coerce")
    m = int(p.notna().sum())
    bonf_thr = (float(ICC_SIGNIFICANCE_ALPHA) / m) if m > 0 else float("nan")
    if m > 0 and pd.notna(bonf_thr):
        thr_txt = f"{bonf_thr:.3g}"
        sig_col = f"Is_significant_{thr_txt}"
        icc_df[sig_col] = (p < bonf_thr).fillna(False)
    else:
        sig_col = "Is_significant_nan"
        icc_df[sig_col] = False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    icc_df.to_csv(out_path, index=False, encoding="utf-8")
    return icc_df


def _aggregate_session_mean_median_std_range(
    df: pd.DataFrame,
    id_cols: List[str],
    feature_cols: List[str],
) -> pd.DataFrame:
    """Per session: mean, median, std, range for each feature column."""
    grouped = df.groupby(id_cols, sort=False)
    parts: List[pd.DataFrame] = []
    for col in feature_cols:
        g = grouped[col]
        parts.append(
            pd.DataFrame(
                {
                    f"{col}_mean": g.mean(),
                    f"{col}_median": g.median(),
                    f"{col}_std": g.std(ddof=1),
                    f"{col}_range": g.max() - g.min(),
                }
            )
        )
    out = pd.concat(parts, axis=1).reset_index()
    return out


def _build_session_mean_median_table(
    df: pd.DataFrame,
    id_cols: List[str],
    feature_cols: List[str],
) -> pd.DataFrame:
    """
    Build session-level table with metadata + 4 stats per turn feature.

    Output columns (in order):
        participant, session, n_turns, fof_score, fof_group,
        {feat}_mean, {feat}_median, {feat}_std, {feat}_range  (for each feat)
    """
    stat_df = _aggregate_session_mean_median_std_range(df, id_cols, feature_cols)

    n_turns_df = (
        df.groupby(id_cols, as_index=False)
        .size()
        .rename(columns={"size": "n_turns"})
    )
    label_cols = [c for c in ["fof_score", "fof_group"] if c in df.columns]
    label_df = (
        df.groupby(id_cols, as_index=False)[label_cols].first()
        if label_cols
        else None
    )

    out = stat_df.merge(n_turns_df, on=id_cols, how="left")
    if label_df is not None:
        out = out.merge(label_df, on=id_cols, how="left")

    meta_cols = id_cols + ["n_turns"] + label_cols
    stat_cols = [
        f"{feat}_{stat}"
        for feat in feature_cols
        for stat in ("mean", "median", "std", "range")
    ]
    out = out[meta_cols + stat_cols].sort_values(id_cols).reset_index(drop=True)
    return out


def _feature_cols_from_mean_median_columns(columns: Sequence[str]) -> List[str]:
    """Infer base turn feature names from saved mean/median/std/range columns."""
    meta = set(SESSION_CORR_EXCLUDE_COLS)
    feature_cols: List[str] = []
    for col in columns:
        if col in meta or not col.endswith("_mean"):
            continue
        base = col[: -len("_mean")]
        if (
            f"{base}_median" in columns
            and f"{base}_std" in columns
            and f"{base}_range" in columns
        ):
            feature_cols.append(base)
    return feature_cols


def _load_or_build_session_mean_median_table(
    df: pd.DataFrame,
    id_cols: List[str],
    feature_cols: List[str],
    *,
    force_rebuild: bool,
) -> Tuple[pd.DataFrame, List[str], str]:
    """
    Load an existing session mean/median table or build it from turn data.
    Returns (table, feature_cols, source) where source is ``csv`` or ``turn``.
    """
    if not force_rebuild and OUT_MEAN_MEDIAN_CSV.is_file():
        mean_median_df = pd.read_csv(OUT_MEAN_MEDIAN_CSV)
        loaded_feature_cols = _feature_cols_from_mean_median_columns(mean_median_df.columns)
        if not loaded_feature_cols:
            raise SystemExit(f"No feature columns found in {OUT_MEAN_MEDIAN_CSV}")
        print(f"[session mean/median] Loaded existing table: {OUT_MEAN_MEDIAN_CSV}")
        return mean_median_df, loaded_feature_cols, "csv"

    mean_median_df = _build_session_mean_median_table(df, id_cols, feature_cols)
    print(f"[session mean/median] Built from turn table: {IN_CSV}")
    return mean_median_df, feature_cols, "turn"


def _load_turn_correlation_lookup() -> tuple[dict[str, bool], dict[str, float]]:
    """Return turn-level Bonferroni significance and Spearman coeff keyed by feature name."""
    if not TURN_CORR_CSV.is_file():
        print("Warning: turn correlation table not found, turn significance set to False.")
        return {}, {}

    turn_corr = pd.read_csv(TURN_CORR_CSV)
    if TURN_CORR_BONF_COL not in turn_corr.columns:
        raise SystemExit(
            f"Turn correlation table missing column {TURN_CORR_BONF_COL!r}: {TURN_CORR_CSV}"
        )
    if "Spearman_coeff" not in turn_corr.columns:
        raise SystemExit(
            f"Turn correlation table missing column 'Spearman_coeff': {TURN_CORR_CSV}"
        )

    def _to_bool(value: object) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().upper() == "TRUE"
        return bool(value)

    sig_map = {
        str(feat): _to_bool(val)
        for feat, val in turn_corr.set_index("Feature")[TURN_CORR_BONF_COL].items()
    }
    rho_map = {
        str(feat): float(val)
        for feat, val in pd.to_numeric(
            turn_corr.set_index("Feature")["Spearman_coeff"], errors="coerce"
        ).items()
        if pd.notna(val)
    }
    return sig_map, rho_map


def _stat_corr_wide_part(
    raw_corr: pd.DataFrame,
    feature_cols: List[str],
    stat: str,
    bonf_col: str,
) -> pd.DataFrame:
    """Map long corr output for one stat (mean/median) to wide columns prefixed by stat."""
    base_map = {f"{feat}_{stat}": feat for feat in feature_cols}
    out = raw_corr.copy()
    out["Feature"] = out["Feature"].map(base_map)
    out = out.rename(
        columns={
            "Spearman_coeff": f"{stat}_Spearman_coeff",
            "p_value": f"{stat}_p_value",
            "Is_significant_0.05": f"{stat}_Is_significant_0.05",
            bonf_col: f"{stat}_{bonf_col}",
        }
    )
    keep_cols = [
        "Feature",
        f"{stat}_Spearman_coeff",
        f"{stat}_p_value",
        f"{stat}_Is_significant_0.05",
        f"{stat}_{bonf_col}",
    ]
    return out[keep_cols]


def _add_sign_consistency_with_turn(
    corr_df: pd.DataFrame,
    stat: str,
    turn_rho_map: dict[str, float],
) -> None:
    """
    If turn Bonferroni significant and session {stat} raw-0.05 significant,
    check whether Spearman rho signs match between turn and session {stat}.
    """
    out_col = f"{stat}_sign_consistent_with_turn"
    eligible = corr_df[TURN_CORR_SIG_COL] & corr_df[f"{stat}_Is_significant_0.05"]
    turn_rho = corr_df["Feature"].map(turn_rho_map)
    session_rho = corr_df[f"{stat}_Spearman_coeff"]

    consistent = pd.Series(pd.NA, index=corr_df.index, dtype="boolean")
    ok = eligible & session_rho.notna() & turn_rho.notna()
    consistent.loc[ok] = (session_rho[ok].gt(0) & turn_rho[ok].gt(0)) | (
        session_rho[ok].lt(0) & turn_rho[ok].lt(0)
    ) | (session_rho[ok].eq(0) & turn_rho[ok].eq(0))
    corr_df[out_col] = consistent


def _print_session_corr_summary(corr_df: pd.DataFrame) -> None:
    mean_bonf_col = next(
        (c for c in corr_df.columns if c.startswith("mean_Is_significant_") and c != "mean_Is_significant_0.05"),
        None,
    )
    median_bonf_col = next(
        (
            c
            for c in corr_df.columns
            if c.startswith("median_Is_significant_") and c != "median_Is_significant_0.05"
        ),
        None,
    )
    print(
        f"Saved session mean/median correlation: {SESSION_MEDIAN_MEAN_CORR_CSV}\n"
        f"Rows (features): {len(corr_df)}\n"
        f"  mean  α=0.05: {int(corr_df['mean_Is_significant_0.05'].sum())}"
        + (f", Bonferroni ({mean_bonf_col}): {int(corr_df[mean_bonf_col].sum())}" if mean_bonf_col else "")
        + (
            f", sign-consistent w/ turn: {int(corr_df['mean_sign_consistent_with_turn'].sum())}"
            if "mean_sign_consistent_with_turn" in corr_df.columns
            else ""
        )
        + f"\n  median α=0.05: {int(corr_df['median_Is_significant_0.05'].sum())}"
        + (f", Bonferroni ({median_bonf_col}): {int(corr_df[median_bonf_col].sum())}" if median_bonf_col else "")
        + (
            f", sign-consistent w/ turn: {int(corr_df['median_sign_consistent_with_turn'].sum())}"
            if "median_sign_consistent_with_turn" in corr_df.columns
            else ""
        )
        + (
            f"\n  turn ({TURN_CORR_SIG_COL}): {int(corr_df[TURN_CORR_SIG_COL].sum())}"
            if TURN_CORR_SIG_COL in corr_df.columns
            else ""
        )
    )


def _compute_session_mean_median_correlations(
    mean_median_df: pd.DataFrame,
    feature_cols: List[str],
) -> pd.DataFrame:
    """Spearman correlation of session mean/median features vs FoF score (wide table)."""
    if "fof_score" not in mean_median_df.columns:
        raise SystemExit("fof_score column is required for session mean/median correlation.")

    mean_cols = [f"{feat}_mean" for feat in feature_cols]
    median_cols = [f"{feat}_median" for feat in feature_cols]

    mean_corr, _, _ = compute_turn_correlations_core(
        mean_median_df,
        exclude_cols=SESSION_CORR_EXCLUDE_COLS,
        alpha=CORR_ALPHA,
        feature_cols=mean_cols,
    )
    median_corr, _, _ = compute_turn_correlations_core(
        mean_median_df,
        exclude_cols=SESSION_CORR_EXCLUDE_COLS,
        alpha=CORR_ALPHA,
        feature_cols=median_cols,
    )

    mean_bonf_col = next(
        c for c in mean_corr.columns if c.startswith("Is_significant_") and c != "Is_significant_0.05"
    )
    median_bonf_col = next(
        c for c in median_corr.columns if c.startswith("Is_significant_") and c != "Is_significant_0.05"
    )

    turn_sig_map, turn_rho_map = _load_turn_correlation_lookup()
    mean_part = _stat_corr_wide_part(mean_corr, feature_cols, "mean", mean_bonf_col)
    median_part = _stat_corr_wide_part(median_corr, feature_cols, "median", median_bonf_col)

    corr_df = mean_part.merge(median_part, on="Feature", how="outer")
    corr_df[TURN_CORR_SIG_COL] = corr_df["Feature"].map(lambda f: turn_sig_map.get(f, False))

    _add_sign_consistency_with_turn(corr_df, "mean", turn_rho_map)
    _add_sign_consistency_with_turn(corr_df, "median", turn_rho_map)

    corr_df = corr_df[
        [
            "Feature",
            "mean_Spearman_coeff",
            "mean_p_value",
            "mean_Is_significant_0.05",
            f"mean_{mean_bonf_col}",
            "mean_sign_consistent_with_turn",
            "median_Spearman_coeff",
            "median_p_value",
            "median_Is_significant_0.05",
            f"median_{median_bonf_col}",
            "median_sign_consistent_with_turn",
            TURN_CORR_SIG_COL,
        ]
    ]
    corr_df.sort_values(
        by="mean_Spearman_coeff",
        key=lambda s: s.abs(),
        ascending=False,
        inplace=True,
    )

    SESSION_MEDIAN_MEAN_CORR_DIR.mkdir(parents=True, exist_ok=True)
    corr_df.to_csv(SESSION_MEDIAN_MEAN_CORR_CSV, index=False, encoding="utf-8")
    return corr_df


def main() -> None:
    if not any(
        [
            GENERATE_SESSION_MEAN_CSV,
            GENERATE_SESSION_RANDOM_TURN_CSV,
            GENERATE_SESSION_MEAN_MEDIAN_CSV,
            GENERATE_SESSION_MEAN_MEDIAN_CORR,
            GENERATE_ICC_CSV,
            GENERATE_ICC_ZSCORE_CSV,
            GENERATE_RANDOM_TURN_ICC_CSV,
            GENERATE_RANDOM_TURN_ICC_ZSCORE_CSV,
        ]
    ):
        raise SystemExit("All output flags are False. Nothing to generate.")

    need_mean_median_table = GENERATE_SESSION_MEAN_MEDIAN_CSV or GENERATE_SESSION_MEAN_MEDIAN_CORR
    can_load_mean_median_csv = (
        GENERATE_SESSION_MEAN_MEDIAN_CORR
        and not GENERATE_SESSION_MEAN_MEDIAN_CSV
        and OUT_MEAN_MEDIAN_CSV.is_file()
    )
    need_turn_input = any(
        [
            GENERATE_SESSION_MEAN_CSV,
            GENERATE_SESSION_RANDOM_TURN_CSV,
            GENERATE_SESSION_MEAN_MEDIAN_CSV,
            GENERATE_ICC_CSV,
            GENERATE_ICC_ZSCORE_CSV,
            GENERATE_RANDOM_TURN_ICC_CSV,
            GENERATE_RANDOM_TURN_ICC_ZSCORE_CSV,
        ]
    ) or (need_mean_median_table and not can_load_mean_median_csv)

    id_cols = ["participant", "session"]
    df = pd.DataFrame()
    feature_cols: List[str] = []
    if need_turn_input:
        if not IN_CSV.is_file():
            raise SystemExit(f"Input CSV not found: {IN_CSV}")

        df = pd.read_csv(IN_CSV)
        required = {"participant", "session"}
        if not required.issubset(df.columns):
            raise SystemExit(
                f"Input CSV must contain columns {sorted(required)!r}. Got: {list(df.columns)!r}"
            )

        ignore_cols = {"turn_id"}
        numeric_cols: List[str] = [
            c
            for c in df.columns
            if c not in id_cols
            and c not in ignore_cols
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        if not numeric_cols:
            raise SystemExit("No numeric feature columns found to aggregate.")

        label_cols = [c for c in ["fof_score", "fof_group"] if c in df.columns]
        feature_cols = [c for c in numeric_cols if c not in label_cols]

    mean_median_df = pd.DataFrame()
    session_corr_df = pd.DataFrame()
    mean_median_source = ""
    mm_feature_cols: List[str] = []
    if need_mean_median_table:
        mean_median_df, mm_feature_cols, mean_median_source = _load_or_build_session_mean_median_table(
            df,
            id_cols,
            feature_cols,
            force_rebuild=GENERATE_SESSION_MEAN_MEDIAN_CSV,
        )

        if GENERATE_SESSION_MEAN_MEDIAN_CSV:
            OUT_MEAN_MEDIAN_CSV.parent.mkdir(parents=True, exist_ok=True)
            mean_median_df.to_csv(OUT_MEAN_MEDIAN_CSV, index=False, encoding="utf-8")

        if GENERATE_SESSION_MEAN_MEDIAN_CORR:
            session_corr_df = _compute_session_mean_median_correlations(
                mean_median_df, mm_feature_cols
            )

    if not need_turn_input:
        print("Done.")
        if GENERATE_SESSION_MEAN_MEDIAN_CORR:
            print("Session mean/median source: existing CSV")
            _print_session_corr_summary(session_corr_df)
        return

    out_df = (
        df.groupby(id_cols, as_index=False)[numeric_cols]
        .mean()
        .sort_values(id_cols)
        .reset_index(drop=True)
    )

    # Optional bookkeeping column.
    n_turns_df = (
        df.groupby(id_cols, as_index=False)
        .size()
        .rename(columns={"size": "n_turns"})
    )
    out_df = out_df.merge(n_turns_df, on=id_cols, how="left")

    # Put n_turns after identifiers.
    cols = id_cols + ["n_turns"] + [c for c in out_df.columns if c not in set(id_cols + ["n_turns"])]
    out_df = out_df[cols]

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    if GENERATE_SESSION_MEAN_CSV:
        out_df.to_csv(OUT_CSV, index=False, encoding="utf-8")

    # Random one-turn-per-session table (reproducible).
    random_df = pd.DataFrame()
    need_random_turn_table = any(
        [
            GENERATE_SESSION_RANDOM_TURN_CSV,
            GENERATE_RANDOM_TURN_ICC_CSV,
            GENERATE_RANDOM_TURN_ICC_ZSCORE_CSV,
        ]
    )
    if need_random_turn_table:
        random_df = (
            df.groupby(id_cols, group_keys=False)
            .sample(n=1, random_state=RANDOM_SEED)
            .sort_values(id_cols)
            .reset_index(drop=True)
        )
        if "turn_id" in random_df.columns:
            random_df = random_df.rename(columns={"turn_id": "selected_turn_id"})
        random_df = random_df.merge(n_turns_df, on=id_cols, how="left")
        cols_random = id_cols + ["n_turns"] + [c for c in random_df.columns if c not in set(id_cols + ["n_turns"])]
        random_df = random_df[cols_random]
    if GENERATE_SESSION_RANDOM_TURN_CSV:
        random_df.to_csv(OUT_RANDOM_CSV, index=False, encoding="utf-8")

    # ICC per feature vs FoF score (run anyway even though constructs differ).
    icc_df = pd.DataFrame()
    icc_z_df = pd.DataFrame()
    random_icc_df = pd.DataFrame()
    random_icc_z_df = pd.DataFrame()
    if GENERATE_ICC_CSV:
        icc_df = _compute_icc_with_r_irr(
            out_df=out_df, id_cols=id_cols, out_path=OUT_ICC_CSV, apply_zscore=False
        )
    if GENERATE_ICC_ZSCORE_CSV:
        icc_z_df = _compute_icc_with_r_irr(
            out_df=out_df, id_cols=id_cols, out_path=OUT_ICC_Z_CSV, apply_zscore=True
        )
    if GENERATE_RANDOM_TURN_ICC_CSV:
        random_icc_df = _compute_icc_with_r_irr(
            out_df=random_df,
            id_cols=id_cols,
            out_path=OUT_RANDOM_ICC_CSV,
            apply_zscore=False,
        )
    if GENERATE_RANDOM_TURN_ICC_ZSCORE_CSV:
        random_icc_z_df = _compute_icc_with_r_irr(
            out_df=random_df,
            id_cols=id_cols,
            out_path=OUT_RANDOM_ICC_Z_CSV,
            apply_zscore=True,
        )

    print("Done.")
    if GENERATE_SESSION_MEAN_CSV:
        print(
            f"Saved session-mean table: {OUT_CSV}\n"
            f"Rows (participant-session): {len(out_df)}\n"
            f"Averaged numeric features: {len(numeric_cols)}"
        )
    if GENERATE_SESSION_RANDOM_TURN_CSV:
        print(
            f"Saved session-random-turn table: {OUT_RANDOM_CSV}\n"
            f"Rows (participant-session): {len(random_df)}\n"
            f"Random seed: {RANDOM_SEED}"
        )
    if GENERATE_ICC_CSV:
        print(
            f"Saved ICC table: {OUT_ICC_CSV}\n"
            f"Rows (features): {len(icc_df)}"
        )
    if GENERATE_ICC_ZSCORE_CSV:
        print(
            f"Saved ICC z-score table: {OUT_ICC_Z_CSV}\n"
            f"Rows (features): {len(icc_z_df)}"
        )
    if GENERATE_RANDOM_TURN_ICC_CSV:
        print(
            f"Saved random-turn ICC table: {OUT_RANDOM_ICC_CSV}\n"
            f"Rows (features): {len(random_icc_df)}"
        )
    if GENERATE_RANDOM_TURN_ICC_ZSCORE_CSV:
        print(
            f"Saved random-turn ICC z-score table: {OUT_RANDOM_ICC_Z_CSV}\n"
            f"Rows (features): {len(random_icc_z_df)}"
        )
    if GENERATE_SESSION_MEAN_MEDIAN_CSV:
        print(
            f"Saved session mean/median/std/range table: {OUT_MEAN_MEDIAN_CSV}\n"
            f"Rows (participant-session): {len(mean_median_df)}\n"
            f"Features (4 stats each): {len(mm_feature_cols)}"
        )
    if GENERATE_SESSION_MEAN_MEDIAN_CORR:
        source_label = "existing CSV" if mean_median_source == "csv" else "turn table"
        print(f"Session mean/median source: {source_label}")
        _print_session_corr_summary(session_corr_df)


if __name__ == "__main__":
    main()

