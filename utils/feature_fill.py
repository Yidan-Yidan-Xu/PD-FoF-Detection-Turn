"""Missing-value convention for multi-window turn features.

Physical zeros belong in **feature extraction** (``else: 0``). Remaining NaNs are
**true missing** and are listed in ``feature_extraction/feature_fill_mapping.csv``
(``fill_value=-5``). Statistical analysis leaves them as NaN (pairwise Spearman).
AutoGluon / mi-MLP fill them with ``SCALED_MISSING_SENTINEL`` after scaling.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILL_MAPPING_CSV = (
    PROJECT_ROOT / "feature_extraction" / "feature_fill_mapping.csv"
)
CURRENT_ONLY_DIR = (
    PROJECT_ROOT / "outputs" / "multi_window_turn_features" / "current_only"
)
STATS_DROP_FEATURES = frozenset({"window_duration"})
METADATA_COLUMNS = frozenset(
    {
        "participant",
        "session",
        "turn_id",
        "fof_score",
        "fof_group",
        "subject_id",
        "session_number",
        "n_turns",
        "selected_turn_id",
    }
)
SCALED_MISSING_SENTINEL = -5.0


def find_turn_features_csv(setup_dir: Path) -> Path:
    """Pick ``turn_features_<n>.csv`` with largest feature-count suffix if multiple exist."""
    files = sorted(setup_dir.glob("turn_features_*.csv"))
    if not files:
        raise FileNotFoundError(f"No turn_features_*.csv under {setup_dir}")

    def feat_count(p: Path) -> int:
        try:
            return int(p.stem.split("_")[-1])
        except ValueError:
            return -1

    return max(files, key=feat_count)


def load_feature_fill_mapping(csv_path: Optional[Path] = None) -> Dict[str, str]:
    """Return ``{feature: fill_value}`` from ``feature_fill_mapping.csv`` (empty if missing)."""
    path = csv_path or DEFAULT_FILL_MAPPING_CSV
    mapping: Dict[str, str] = {}
    if not path.is_file():
        return mapping
    mdf = pd.read_csv(path)
    if not {"feature", "fill_value"}.issubset(mdf.columns):
        raise ValueError(f"{path} must contain columns feature, fill_value")
    for _, row in mdf.iterrows():
        mapping[str(row["feature"]).strip()] = str(row["fill_value"]).strip()
    return mapping


def numeric_feature_columns(
    df: pd.DataFrame,
    extra_exclude: Sequence[str] = (),
) -> list[str]:
    exclude = set(METADATA_COLUMNS) | set(extra_exclude) | set(STATS_DROP_FEATURES)
    return [
        c
        for c in df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
    ]


def apply_physical_zero_fills(
    df: pd.DataFrame,
    mapping: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Fill mapping ``fill_value >= 0`` in original units (event-did-not-occur zeros).

    True-missing columns (negative sentinel / unlisted) are left as NaN.
    """
    out = df.copy()
    mapping = mapping if mapping is not None else load_feature_fill_mapping()
    if not mapping:
        print(
            f"[warn] {DEFAULT_FILL_MAPPING_CSV} not found; "
            "not filling physical zeros from mapping."
        )
        return out
    n_filled = 0
    for col, rule in mapping.items():
        if col not in out.columns:
            continue
        try:
            val = float(rule)
        except ValueError:
            continue
        if val < 0:
            continue
        s = pd.to_numeric(out[col], errors="coerce")
        n_filled += int(s.isna().sum())
        out[col] = s.fillna(val)
    if n_filled:
        print(f"Filled {n_filled} physical-zero NaNs from feature_fill_mapping.csv")
    return out


def load_current_only_turn_features_for_stats() -> tuple[Path, pd.DataFrame]:
    """Load ``current_only`` turn features; drop ``window_duration``; do not impute NaNs."""
    try:
        csv_path = find_turn_features_csv(CURRENT_ONLY_DIR)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"{exc}. Extract it with: "
            "python feature_extraction/multi_window_turn_features.py --setups current_only"
        ) from exc
    df = pd.read_csv(csv_path)
    drop = [c for c in STATS_DROP_FEATURES if c in df.columns]
    if drop:
        df = df.drop(columns=drop)
    return csv_path, df
