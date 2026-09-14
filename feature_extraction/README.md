# Feature extraction pipeline

Run from the repository root:

1. `VAF_find_optimal_rank.py` — optional VAF rank analysis
2. `sampen_all_turns_five_block_repetition.py` — optional SampEn (m, r) selection curves (`outputs/sampen/`)
3. `multi_window_turn_features.py` — **main entry**; turn-level features, 6 window strategies (`outputs/multi_window_turn_features/*.csv`). Use `--setups current_only` for statistical analysis.

True-missing features (LOSO fill `-5` after scaling) are listed in `feature_fill_mapping.csv`.

Supporting modules (loaded by step 3; extractors reused, not their output folders):

- `generate_turn_feature_tables.py`
- `generate_phase_plane_turn_feat_table_with_raw_signal.py`

Those two scripts can also be run on their own; they write current-turn-only tables to `outputs/session_turn_features/` and `outputs/phase_plane_turn_features/`. The multi-window pipeline does not write there.

Turn algorithms live in `algorithms/` (not duplicated here).
