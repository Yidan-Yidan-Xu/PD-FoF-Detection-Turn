# Feature extraction pipeline

Run from the repository root:

1. `FA_VAF_find_optimal_rank.py` — optional VAF rank analysis
2. `FA_multi_window_turn_features.py` — **main entry**; writes 6 window-setup CSVs

Supporting modules (loaded by step 2):

- `FA_generate_session_turn_feature_tables_v2.py`
- `FA_generate_phase_plane_turn_feat_table_with_raw_signal_v2.py`
- `sampen_all_turns_five_block_repetition.py`

Turn algorithms live in `algorithms/` (not duplicated here).
