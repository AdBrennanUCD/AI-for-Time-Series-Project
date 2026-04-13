# Sinchana's Reproduction and Improvement Experiments

This folder contains the reproduction scripts and improvement experiments run independently on a Windows machine using Python 3.12 and sktime for dataset loading.

---

## Folder Structure

```
sinchana/
├── reproduce.py                          # Baseline reproduction on 15 UCR datasets
├── improvement1_pooling.py               # Improvement 1: Extra pooling features (PPV + MPV + Mean)
├── improvement2_normalisation.py         # Improvement 2: Feature normalisation before classifier
├── improvement3_ensemble.py              # Improvement 3: Multi-seed ensemble
└── results/
    ├── our_reproduction_results.csv           # Reproduction results vs paper
    ├── improvement1_pooling_results.csv       # Results for extra pooling experiment
    ├── improvement2_normalisation_results.csv # Results for normalisation experiment
    └── improvement3_ensemble_results.csv      # Results for ensemble experiment
```

---

## Setup

### 1. Install dependencies

```bash
pip install numpy pandas scikit-learn numba sktime
```

### 2. Download the UCR Archive

Download the UCR Time Series Classification Archive (2018) from:
```
https://timeseriesclassification.com/Downloads/Archives/Univariate2018_ts.zip
```

Extract it so the folder structure looks like:
```
data/
└── Univariate2018_ts/
    └── Univariate_ts/
        ├── GunPoint/
        │   ├── GunPoint_TRAIN.ts
        │   └── GunPoint_TEST.ts
        ├── ECG200/
        └── ...
```

### 3. Clone the MiniRocket code

Make sure the original MiniRocket code files are in a `code/` folder:
```
code/
├── minirocket.py
├── minirocket_dv.py
└── ...
```

These are available in the `minirocket/code/` folder of this repository.

---

## Running the Scripts

All scripts should be run from inside the `sinchana/` folder:

```bash
cd sinchana
```

### Step 1 — Reproduce baseline results

```bash
python reproduce.py
```

Runs MiniRocket on 15 UCR datasets and compares accuracy against the paper's published results.

Output saved to: `results/our_reproduction_results.csv`

Sample output:
```
Dataset                            Ours    Paper     Diff   Train(s)
--------------------------------------------------------------------
GunPoint                         1.0000   0.9924  +0.0076      0.09s
ECG200                           0.9000   0.8993  +0.0007      0.08s
ArrowHead                        0.9143   0.8810  +0.0333      0.08s
...
Mean accuracy  (ours):  0.8251
Mean accuracy  (paper): 0.8390
```

---

### Step 2 — Improvement 1: Extra pooling features

```bash
python improvement1_pooling.py
```

Extends MiniRocket's transform to compute PPV + MPV (Mean Positive Value) + Mean pooling, tripling the number of features from 10,000 to 30,000.

Output saved to: `results/improvement1_pooling_results.csv`

**Finding:** Mean gain of -0.04 across 10 datasets. The naive implementation introduced noise, showing that MultiRocket's gains come from tight integration inside the convolution loop.

---

### Step 3 — Improvement 2: Feature normalisation (strongest result)

```bash
python improvement2_normalisation.py
```

Applies StandardScaler and RobustScaler to z-normalise MiniRocket's PPV features before fitting RidgeClassifierCV. Evaluated across 15 UCR datasets.

Output saved to: `results/improvement2_normalisation_results.csv`

**Finding:** Mean best gain of +1.38 percentage points. Biggest improvements on datasets where MiniRocket struggles most:

| Dataset | Baseline | With StandardScaler | Gain |
|---|---|---|---|
| InlineSkate | 0.358 | 0.482 | +12.4% |
| Phoneme | 0.246 | 0.287 | +4.1% |
| Yoga | 0.873 | 0.903 | +3.0% |
| ECG200 | 0.900 | 0.920 | +2.0% |

Normalisation has no effect on datasets already near 100% accuracy (Plane, Coffee, GunPoint), confirming the benefit is concentrated where classification is hardest.

---

### Step 4 — Improvement 3: Multi-seed ensemble

```bash
python improvement3_ensemble.py
```

Runs MiniRocket 5 times with different random seeds and concatenates all feature sets (50,000 features total) before training a single RidgeClassifierCV. Evaluated on 10 small UCR datasets.

Output saved to: `results/improvement3_ensemble_results.csv`

**Finding:** Mean gain of +0.51 percentage points. Best on small datasets:

| Dataset | Single run | Ensemble x5 | Gain |
|---|---|---|---|
| BeetleFly | 0.900 | 0.950 | +5.0% |
| Beef | 0.853 | 0.867 | +1.3% |
| GunPoint | 0.997 | 1.000 | +0.3% |

---

## Key Findings

1. **Normalisation (Improvement 2) is the strongest result.** Adding StandardScaler before the Ridge classifier gives consistent gains on hard datasets at essentially zero extra compute cost. This independently validates the full-archive `scaled` finding from the team's main experiments.

2. **Extra pooling (Improvement 1) did not help** in this naive implementation. This shows that MultiRocket's pooling gains require careful integration inside the convolution loop, not just appending extra features.

3. **Ensemble (Improvement 3) gives small but consistent gains** on small datasets where single-run variance is highest.

4. **Single-resample variance is significant.** Running on a single train/test split can differ from the paper's 30-resample mean by up to 17 percentage points (e.g. FaceAll: 0.805 vs paper's 0.984). The paper's practice of averaging over 30 resamples is essential for reliable comparison.

---

## Environment

- OS: Windows 11, Python 3.12
- Key packages: numpy, pandas, scikit-learn, numba 0.50+, sktime
- Hardware: CPU only
