# ARSU Labs - Bilinear Feature Imitating Networks for Human Activity Recognition

Code of "Cross Dataset Generalization with Feature Imitating Networks for Human Activity Recognition" (Azamat
Amanbay, Sungat Serikbay, Sari Saba-Sadiya) and of its extension.

## Abstract

Machine learning applications for wearable intelligence, such as human activity recognition, are hindered by low
generalization to unseen subjects, and large variability across hardware and configurations. In this work we
demonstrate that Feature Imitating Networks outperform competing baselines not only under the standard train/test
split, but also in generalization to unseen subjects under extreme data scarcity conditions, as well as to other
datasets entirely. Overall, these results highlight that Feature Imitating Networks can be a promising alternative
direction for real-world wearable applications, which is increasingly dominated by large, task-agnostic foundation
models.

## Architecture

<p align="center">
  <img src="fin_arch.png" width="90%" alt="Architecture of the bilinear FIN">
  <br>
  <em>Each axis of a window is z-scored and passed through the bilinear FIN: two linear convolutions, their
element-wise product, its mean over time and a dense layer. The axis embeddings are concatenated with standardized
statistical features and classified by a dense head with dropout.</em>
</p>

**BiFIN** is the architecture. **BiTFIN** (Bilinear *Tiny* FIN) is its smallest variant: circular convolutions, so
that the trained FIN is exactly `ReLU(|FFT(z)|² L + c)` and runs as one real FFT and one matrix per axis.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Raw datasets go to `datasets/` (not in git): `WISDM_ar_v1.1/`, `MotionSense/B_Accelerometer_data/`,
`DAGHAR/standardized_view/`. Windows are cut on first use and cached in `data_processing/cache/`.

## Layout

| folder | contents |
|---|---|
| `data_processing/` | raw files to windows: `wisdm.py`, `motionsense.py`, `daghar.py`, activity names, cache |
| `bifin/` | the model: `config.py` (sizes, presets), `targets.py` (imitated features), `features.py` (statistical features), `model.py`, `spectral.py` (FFT + matrix form), `cost.py`, `train.py` |
| `baseline/` | `tinyhar.py`, `tinierhar.py`, `cnn_ignatov.py` (PyTorch) and `classical/` (kNN, logistic regression, random forest, XGBoost) |
| `protocols/` | which windows train and test, and the recipe: `cross_dataset.py`, `within_dataset.py`, `scarcity.py`, `daghar_lodo.py`; `models.py` prepares each model for a protocol |
| `results/` | one JSON (+ NPZ with predictions and curves) per protocol / variant / model / seed |
| `figures/` | paper figures from `results/` into `figures/out/*.eps` |
| `tests/` | `python tests/test_equivalence.py`: windows, features, spectral form and parameter counts |

## Running experiments

```bash
python run.py cross_dataset --model bifin --seeds 42 0 1 2 3                  # WISDM <-> MotionSense
python run.py cross_dataset --model cnn_ignatov --direction m2w --rates       # also tested at 10 / 5 / 2 / 1 Hz
python run.py scarcity --model bifin --random-init --seeds 0 1 2 3 4          # 7 labelled WISDM users
python run.py daghar_lodo --model bitfin --features acc7 --seeds 0 1 2        # DAGHAR leave-one-dataset-out
python run.py within_dataset --model xgb --features temporal --dataset wisdm
python tables.py                                                              # results/ -> RESULTS.md
python figures/scarcity.py                                                    # figures/out/scarcity.eps
```

`python run.py --help` lists the model options (`--width --kernel --emb --head --circular --features --pooling
--random-init`); each protocol has its own options (`python run.py daghar_lodo -h`). Finished runs are skipped
unless `--force`.

### Protocols

- **Cross-dataset** (10 s windows at 20 Hz, accelerometer): WISDM users 1-26 -> all MotionSense users (and WISDM
  27-36); MotionSense users 1-18 -> all WISDM users (and MotionSense 19-24). Training windows also rotated 180° about
  y; 60 epochs, last epoch.
- **Within-dataset**: WISDM users 1-26 / 27-36, MotionSense users 1-17 / 18-24.
- **Data scarcity**: 7 random WISDM users train, 2 validate, the other 27 test (user 30 excluded from the draw);
  150 epochs; last and best-validation epoch.
- **DAGHAR leave-one-dataset-out** (Napoli & Borin): 3 s windows, accelerometer + gyroscope, train on five datasets,
  test on the sixth; domain-balanced batches, 5000 steps, best source-validation checkpoint.

Results of the earlier Keras scripts are kept in `results/` with the suffix `-keras` (and `-old` for earlier
PyTorch baselines), next to runs of the current code.
