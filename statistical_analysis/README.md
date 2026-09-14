# Statistical analysis

Optional scripts for session-level feature–FoF Spearman correlation and linear mixed models (LMM), after aggregating `current_only` turns within each participant×session.

Input is the **current-turn** multi-window table (`outputs/multi_window_turn_features/current_only/`), with `window_duration` dropped. Physical zeros are written at feature extraction; remaining NaNs are true missing and are **not** imputed (Spearman and LMM drop them pairwise). AutoGluon / mi-MLP fill those NaNs with `-5` after scaling.

Extract that table first:

```bash
python feature_extraction/multi_window_turn_features.py --setups current_only
python statistical_analysis/aggregate_turn_features_session_mean.py
python statistical_analysis/linear_mixed_model.py
```

| Script | Description |
|--------|-------------|
| `FA_corr_feature_FoF_score.py` | Optional turn-level Spearman (sign-consistency check for session results) |
| `aggregate_turn_features_session_mean.py` | Session mean / median aggregation; session-level Spearman vs FoF; optional ICC (requires R `irr`) |
| `linear_mixed_model.py` | Session-level LMM: `fof_score ~ z(feature) + (1 \| participant)` on mean and median |

LMM writes to `outputs/statistical_analysis/lmm_results/`. Run from the repository root.
