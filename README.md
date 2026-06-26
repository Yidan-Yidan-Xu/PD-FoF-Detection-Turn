# pd-fof-detection-turn

Code for *Fear of Falling in Parkinson's: Automatic Detection and Quantifying Movement Characteristics during Turn Actions*.

IMU turn-level feature extraction and LOSO classification (AutoGluon + mi-MLP) using FES-I score (binary cutoff ≥ 23).

## Repository layout

```
algorithms/          Turn detection, turn-step, and phase-plane crossing algorithms
data_process/        IMU windowing and stride helpers (`data_process.py`)
utils/               Feature extractors and metrics
models/              MLP model definition
feature_extraction/  IMU → turn-level feature tables (main pipeline)
statistical_analysis/  Spearman correlation, session aggregation, ICC
experiments/
  autogluon/         AutoGluon LOSO + shared config
  mimlp/             Multi-instance MLP LOSO experiments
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
python feature_extraction/FA_VAF_find_optimal_rank.py

# 2) Build multi-window turn feature tables (6 temporal setups)
python feature_extraction/FA_multi_window_turn_features.py

# 3) AutoGluon LOSO
python experiments/autogluon/training_LOSO_autogluon_feature_prune.py

# 4) mi-MLP LOSO (all window setups)
python experiments/mimlp/mi_MLP_training_LOSO_winset.py
```

Outputs are written under `outputs/` (e.g. `outputs/multi_window_turn_features/` for feature CSVs).

| Path | Contents |
|------|----------|
| `outputs/vaf/` | VAF rank analysis |
| `outputs/sampen/` | Sample-entropy curves |
| `outputs/session_turn_features/` | Standalone session turn features |
| `outputs/phase_plane_turn_features/` | Standalone phase-plane features |
| `outputs/multi_window_turn_features/` | Main multi-window feature CSVs (6 setups) |
| `outputs/autogluon_loso/` | AutoGluon LOSO runs |
| `outputs/autogluon_loso_feature_prune/` | Feature-prune experiments |
| `outputs/mimlp_loso/` | mi-MLP LOSO (all window setups) |
| `outputs/features_combined/` | Combined / session-aggregated tables |

## Notes

- Binary label: `FES-I 01`; cutoff `FOF_CUTOFF = 23` in `experiments/autogluon/training_LOSO_autogluon.py`.
- Feature CSV path: `outputs/multi_window_turn_features/`.
- Run all commands from the repository root.
