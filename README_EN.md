# dsp-drift-lab

[简体中文](README.md) | English

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/Drwho9726/dsp-drift-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Drwho9726/dsp-drift-lab/actions/workflows/ci.yml)

A reproducible research release of signal-processing experiments on the public UCI gas-sensor drift dataset: filtering, drift compensation and detection. Metrics are produced by scripts from synthetic signals and the public dataset.

Three experiments:

- **Filtering**: moving average, sliding median and 1-D Kalman; synthetic truth enables RMSE.
- **Drift compensation**: batch 1 as reference; baseline and per-feature affine regression; 6-class accuracy before/after.
- **Detection and estimation**: matched filter + ROC/AUC on a synthetic pulse, and binary gas detection on real data.

> The dataset is research-only and is **not redistributed**. `scripts/download_data.py` downloads it from UCI into local `data/raw/` (git-ignored).

## Dataset

**Gas Sensor Array Drift Dataset**, UCI Machine Learning Repository (ID 224).

| Item | Detail |
|---|---|
| Size | 13,910 measurements; 16 chemical sensors; 128 features; 6 gases; 10 batches; 36 months |
| License | Research use only; commercial use is explicitly excluded |
| Citation | A. Vergara, "Gas Sensor Array Drift Dataset", UCI ML Repository, 2012. DOI: [10.24432/C5RP6W](https://doi.org/10.24432/C5RP6W) |
| Distribution | Raw `.dat` files are not committed; only scripts, derived metrics and citations are kept |

**Run scope**: all 10 batches, 13,910 measurements, 128 features. The `batch` column keeps the original batch ids.

## Quick start

Requires Python 3.9+.

```bash
git clone https://github.com/Drwho9726/dsp-drift-lab.git
cd dsp-drift-lab

python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate

python -m pip install -e ".[dev]"
python -m pytest -q                       # 39 tests
python scripts/run_all.py --synthetic     # no dataset required
python examples/quickstart.py

# Optional: real UCI data
python scripts/download_data.py
python scripts/run_all.py
```

`scripts/download_data.py` downloads from UCI only; raw data stays in `data/raw/`. If the network is slow, run `--synthetic` first or place `batch*.dat` under `data/raw/` manually.

## Results

Environment: Python 3.14.2, NumPy 2.4.6, Windows 11. Synthetic seeds are fixed; real-data results depend on the local files.

### 1. Synthetic filter comparison

1200-point signal (two sinusoids + two steps), Gaussian noise σ = 0.2, seed 0.

| Method | Parameter | RMSE | MAE | Correlation |
|---|---|---:|---:|---:|
| None | — | 0.1957 | 0.1558 | 0.9620 |
| Moving average | w=5 | 0.0930 | 0.0726 | 0.9910 |
| Moving average | w=11 | 0.0735 | 0.0532 | 0.9943 |
| Moving average | w=21 | 0.0726 | 0.0463 | 0.9945 |
| Median | w=5 | 0.1059 | 0.0856 | 0.9886 |
| Median | w=11 | 0.0810 | 0.0633 | 0.9932 |
| Median | w=21 | **0.0696** | 0.0528 | **0.9950** |
| Kalman | q=1e-4, r=0.04 | 0.2625 | 0.2061 | 0.9242 |
| Kalman | q=1e-3, r=0.04 | 0.1295 | 0.1001 | 0.9821 |
| Kalman | q=1e-2, r=0.04 | 0.1073 | 0.0831 | 0.9880 |

**Reading**:

- Best: **median w=21**, RMSE 0.1957 → 0.0696 (−64.4%).
- Moving average/median beat no filtering for every window; median is more robust at steps.
- Kalman with `q=1e-4` is worse than no filtering: the process noise is too small to track the steps. Kalman is not automatically better; its parameters must match the signal dynamics.

### 2. Real feature trace

Batch 1, feature 0 (first sensor DR), 445 samples, window 11:

| Method | Roughness ratio | Correlation with raw |
|---|---:|---:|
| None | 1.000 | 1.000 |
| Moving average | 0.216 | 0.927 |
| Median | 0.368 | 0.952 |
| Kalman (q=1e-3, r=0.04) | 0.204 | 0.888 |

Real data has no clean reference, so this table reports roughness and correlation only — **not RMSE or accuracy**.

### 3. Real UCI drift compensation

Protocol: batch 1 is the reference; for every batch, the first 20 samples of each class form a labelled calibration set and the rest form the test set; shrinkage LDA (α=0.1) is trained on the batch-1 calibration set only.

| Batch | Test samples | Raw acc. | Baseline acc. | Regression acc. | Class-mean shift (before → after) |
|---:|---:|---:|---:|---:|---:|
| 1 | 330 | 0.939 | 0.939 | 0.939 | 0.000 → 0.000 |
| 2 | 1,142 | 0.272 | 0.438 | 0.706 | 9.918 → 3.286 |
| 3 | 1,486 | 0.308 | 0.164 | 0.423 | 28.340 → 4.730 |
| 4 | 94 | 0.181 | 0.117 | 0.383 | 30.542 → 4.862 |
| 5 | 113 | 0.265 | 0.009 | 0.611 | 20.831 → 4.683 |
| 6 | 2,186 | 0.404 | 0.378 | 0.316 | 21.449 → 4.518 |
| 7 | 3,493 | 0.217 | 0.129 | 0.283 | 18.002 → 5.259 |
| 8 | 199 | 0.256 | 0.201 | 0.281 | 11.985 → 5.341 |
| 9 | 350 | 0.423 | 0.449 | 0.260 | 14.285 → 4.973 |
| 10 | 3,480 | 0.291 | 0.276 | 0.303 | 16.026 → 5.367 |
| **Mean (2–10)** | — | **0.291** | **0.240** | **0.396** | **19.042 → 4.780** |

**Reading**:

- Regression raises mean accuracy from **29.1% to 39.6%** (+10.5 pp) and reduces class-mean shift from **19.04 to 4.78** (−74.9%).
- Baseline correction removes only an additive mean; on average it is worse than raw (24.0%). The drift is dominated by multiplicative/per-feature scale changes.
- Batches 6 and 9 regress below raw (31.6% vs 40.4%; 26.0% vs 42.3%): “works on average” does not mean “works for every batch”. Deployment needs per-batch validation.
- Chance is 16.7% for six classes; raw 29.1% is above chance but far below batch 1 (93.9%), so drift is substantial.

### 4. Detection and estimation

**Synthetic pulse**: 512-point signal, 41-point Gaussian template, delay 180, noise σ = 0.5, 200 trials. Matched-filter AUC **0.987**, delay estimate **180** (truth 180).

**Real binary detection**: train a binary shrinkage LDA on all batch-1 samples of classes 1 and 2; test on the batch-10 test set. AUC **0.767**. This is below the within-batch performance, showing that 36-month drift degrades discrimination; it remains above chance (0.5), but AUC is not an engineering false-alarm guarantee.

## Result files

| File | Content |
|---|---|
| `results/summary.json` | Key metrics, data source, environment and model level |
| `results/synthetic_filter_comparison.csv` | Synthetic filter RMSE/MAE/correlation |
| `results/synthetic_detection_roc.csv` | Synthetic pulse-detection ROC |
| `results/dataset_summary.json` | Batch/class counts and citation (no raw data) |
| `results/real_filter_trace.csv` | Real-trace roughness/correlation |
| `results/drift_accuracy.csv` | Per-batch raw/baseline/regression accuracy and class-mean shift |
| `results/real_detection_roc.csv` | Real binary-detection ROC |

## Repository layout

```text
dsp-drift-lab/
├── .github/workflows/ci.yml
├── data/                     # raw data (git-ignored, not redistributed)
├── docs/
│   ├── SCOPE.md
│   └── technical-report.md
├── examples/quickstart.py
├── results/
├── scripts/
│   ├── download_data.py
│   └── run_all.py
├── src/dsp_drift_lab/
│   ├── classifiers.py
│   ├── data.py
│   ├── detection.py
│   ├── drift.py
│   └── filters.py
├── tests/
├── CITATION.cff
├── CONTRIBUTING.md
├── LICENSE
├── NOTICE.md
├── README.md / README_EN.md
├── pyproject.toml
└── .zenodo.json
```

## Model boundaries

1. Real data has no clean reference, so the filter section reports roughness/correlation, not RMSE.
2. Drift compensation is **supervised few-shot calibration**; calibration and test subsets are disjoint, but it is not unsupervised domain adaptation.
3. Regression correction assumes per-feature affine drift; it does not handle rotations, nonlinearities, sensor failure or new gases (open set).
4. Shrinkage LDA is a linear baseline; the accuracy reflects this baseline, not the best possible method.
5. Detection has no threshold selection, cost analysis or online deployment; AUC is not an engineering metric.
6. This release contains public-dataset and synthetic experiments only; no hardware measurements are included.
7. The raw dataset is research-only; this repository does not redistribute it and grants no commercial-use rights.

Detailed formulas, protocol and error discussion: [`docs/technical-report.md`](docs/technical-report.md).

## Data, license and citation

- First-party code and documentation: MIT + NO CLAUDE License (MITNC-1.0) (`LicenseRef-MITNC-1.0`), see [LICENSE](LICENSE).
- Third-party dependencies and dataset license: see [NOTICE.md](NOTICE.md).
- Dataset: A. Vergara, *Gas Sensor Array Drift Dataset*, UCI ML Repository, 2012, DOI [10.24432/C5RP6W](https://doi.org/10.24432/C5RP6W).
- Related paper: A. Vergara et al., "Chemical gas sensor drift compensation using classifier ensembles", *Sensors and Actuators B*, 2012, doi: 10.1016/j.snb.2012.01.074.
- Citation metadata: [CITATION.cff](CITATION.cff); `.zenodo.json` is ready for a Zenodo DOI after release.
- Changelog: [CHANGELOG.md](CHANGELOG.md).

## References

1. A. Vergara, S. Vembu, T. Ayhan, M. A. Ryan, M. L. Homer, R. Huerta, "Chemical gas sensor drift compensation using classifier ensembles", *Sensors and Actuators B: Chemical*, 166–167 (2012) 320–329.
2. A. Vergara, "Gas Sensor Array Drift Dataset", UCI Machine Learning Repository, 2012, DOI 10.24432/C5RP6W.
3. R. O. Duda, P. E. Hart, D. G. Stork, *Pattern Classification*, 2nd ed., Wiley, 2001.
4. S. M. Kay, *Fundamentals of Statistical Signal Processing, Volume II: Detection Theory*, Prentice Hall, 1998.
