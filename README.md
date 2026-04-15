# AI-for-Time-Series-Project
Project to reproduce MiniRocket experiment outlined in this paper (https://arxiv.org/abs/2012.08791), as well as experiment with some potential improvements. (Dataset found at https://www.cs.ucr.edu/%7Eeamonn/time_series_data_2018/)

This repository contains an implementation of the **MiniRocket** time series classification algorithm along with several extensions based on **segmentation** and **position-dependence analysis**.

The goal of this project is to investigate whether incorporating **temporal location information** improves classification performance.

Note, due to some overlap with code, work done by Sinchana is on a seperate branch, along with her readme file.

---

## 📁 Project Structure

```
minirocket/
│
├── code/                         # Original MiniRocket implementation
├── src/                          # Utility and analysis functions
│   ├── utils.py
│   ├── position_dependence.py
│
├── datasets/                     # UCR datasets (not included)
├── results/                      # Output CSV files
│
├── run_all_datasets.py           # Run baseline MiniRocket
├── run_segmented.py              # Run segmented MiniRocket
├── detect_position_dependence.py
├── analyze_position_dependence.py
├── analyze_correlation.py
│
└── README.md
```

---

## ⚙️ Setup

### 1. Clone the repository

```bash
git clone https://github.com/AdBrennanUCD/AI-for-Time-Series-Project.git
cd minirocket
```

---

### 2. Install dependencies

```bash
pip install numpy pandas scikit-learn numba matplotlib
```

---

### 3. Download datasets

Download the **UCR Time Series Archive (2018)** and place it in the `datasets/` folder.

Each dataset should follow this structure:

```
datasets/
└── DatasetName/
    ├── DatasetName_TRAIN.tsv
    └── DatasetName_TEST.tsv
```

---

## 🚀 Running Experiments

---

### 1. Baseline: MiniRocket

Run MiniRocket on all datasets:

```bash
python run_all_datasets.py
```

Output:

```
results/results.csv
```

---

### 2. Segmented MiniRocket

Run the segmentation-based modification:

```bash
python run_segmented.py
```

Output:

```
results/segmented.csv
```

---

### 3. Adaptive Segmentation

```bash
python run_adaptive.py
```

Output:

```
results/adaptive.csv
```

---

## 🔍 Position Dependence Analysis

---

### 4. Detect position dependence

This step measures how much classification performance varies across different parts of the time series.

```bash
python detect_position_dependence.py
```

Output:

```
results/position_dependence.csv
```

---

### 5. Label datasets

Classify datasets as position-dependent or position-independent:

```bash
python analyze_position_dependence.py
```

Output:

```
results/position_dependence_labeled.csv
```

---

### 6. Correlation analysis

Compare segmentation performance against position dependence:

```bash
python analyze_correlation.py
```

This prints:

* Mean improvement for position-dependent datasets
* Mean improvement for position-independent datasets
* Dataset-level comparisons

---

## 📊 Results

The main outputs are stored in the `results/` folder:

* `results.csv` — baseline MiniRocket
* `segmented.csv` — segmented MiniRocket
* `adaptive.csv` — adaptive segmentation (if used)
* `position_dependence.csv` — raw scores
* `position_dependence_labeled.csv` — classified datasets

---

## 🧠 Key Idea

MiniRocket captures **whether patterns exist**, but not **where they occur**.

This project explores:

* Whether adding positional information improves performance
* When segmentation is beneficial
* How dataset characteristics affect results

---

## ⚠️ Notes

* Some datasets may be skipped during position analysis if they are too short for segmentation.
* MiniRocket uses **Numba**, so the first run may be slower due to compilation.
* Ensure all input data is in `float32` format to avoid runtime errors.

---

## 📌 Summary

* Segmentation introduces temporal awareness
* Performance gains are dataset-dependent
* Position-dependent datasets benefit most
* Position-independent datasets are negatively affected

---

## 📄 License

This project is for academic use.

---

## 🙌 Acknowledgements

* MiniRocket implementation by Angus Dempster et al.
* UCR Time Series Archive
