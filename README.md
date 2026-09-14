# pd-fof-detection-turn

Code for *Fear of Falling in Parkinson's: Automatic Detection and Quantifying Movement Characteristics during Turn Actions*.

Turn-level IMU features (signal statistics, SampEn, VAF, phase-plane characteristics) under six temporal window strategies, then LOSO classification of high vs low FoF with AutoGluon tabular models and mi-MLP (FES-I ≥ 23). Statistical analysis (session-level Spearman and LMM) uses the current-turn window only.

## Repository layout

```
algorithms/            Turn detection, midstance stride detection, turn-step and turn reversal crossing detection based on phase-plane plots
data_process/          IMU windowing helpers
utils/                 Feature extractors, SampEn, metrics, missing-value helpers
models/                mi-MLP model definition
feature_extraction/    Turn-level feature tables (6 window strategies)
statistical_analysis/  Session-level feature–FoF Spearman and LMM
experiments/
  autogluon/           AutoGluon tabular-model LOSO
  mimlp/               mi-MLP LOSO
```

## Data

This repository does **not** include the dataset files. The dataset [*A public dataset of video, acceleration, angular velocity, and clinical scales in individuals with Parkinson's disease during the turning-in-place task*](https://doi.org/10.6084/m9.figshare.14984667) is available on figshare.

**Citation:**

> Boari, Daniel (2021). A public dataset of video, acceleration, angular velocity, and clinical scales in individuals with Parkinson's disease during the turning-in-place task. figshare. Dataset. https://doi.org/10.6084/m9.figshare.14984667.v7

After download, place the files locally at `datasets/Public_FoG_dataset/` (`IMU/`, `PDFEinfo.csv`) as expected by the feature-extraction scripts, or edit the `dataset_dir` paths in those scripts.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduction (from repository root)

```bash
# 1) Optional: VAF rank search
python feature_extraction/VAF_find_optimal_rank.py

# 2) Extract turn-level features (6 window strategies)
python feature_extraction/multi_window_turn_features.py

# 3) Session-level stats (current-turn window only)
python feature_extraction/multi_window_turn_features.py --setups current_only
python statistical_analysis/aggregate_turn_features_session_mean.py
python statistical_analysis/linear_mixed_model.py

# 4) AutoGluon LOSO
python experiments/autogluon/training_LOSO_autogluon_feature_prune.py

# 5) mi-MLP LOSO (6 window strategies)
python experiments/mimlp/mi_MLP_training_LOSO_winset.py
```

Outputs are written under `outputs/`.

| Path | Contents |
|------|----------|
| `outputs/vaf/` | VAF rank analysis |
| `outputs/sampen/` | SampEn curves for selecting (m, r) |
| `outputs/multi_window_turn_features/*.csv` | Turn-level features (6 window strategies) |
| `outputs/autogluon_loso/` | AutoGluon LOSO (6 window strategies) |
| `outputs/autogluon_loso_feature_prune/` | Feature-prune experiments |
| `outputs/mimlp_loso/` | mi-MLP LOSO (6 window strategies) |
| `outputs/statistical_analysis/` | Session mean/median tables and Spearman |
| `outputs/statistical_analysis/lmm_results/` | Session-level LMM |

The multi-window pipeline reuses extractors from `generate_turn_feature_tables.py` and `generate_phase_plane_turn_feat_table_with_raw_signal.py`, and writes one combined CSV per window strategy. Running those two scripts by themselves writes current-turn-only tables to `outputs/session_turn_features/` and `outputs/phase_plane_turn_features/`; the multi-window pipeline does not write there.

## Notes

- Binary label: `FES-I 01`; cutoff `FOF_CUTOFF = 23` in `experiments/autogluon/training_LOSO_autogluon.py`.
- Run all commands from the repository root.
