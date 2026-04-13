import numpy as np
import pandas as pd
import time
import sys
import os
from sktime.datasets import load_from_tsfile_to_dataframe
from sklearn.linear_model import RidgeClassifierCV

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minirocket import fit, transform

DATA_DIR    = "../data/Univariate2018_ts/Univariate_ts"
RESULTS_CSV = "../results/results_ucr109_mean.csv"

DATASETS = [
    "GunPoint", "ECG200", "ArrowHead", "ItalyPowerDemand",
    "Plane", "Coffee", "CBF", "MoteStrain", "Beef", "Haptics",
    "FaceAll", "Wafer", "Yoga", "Phoneme", "InlineSkate"
]

def load_dataset(name):
    X_tr_df, y_tr = load_from_tsfile_to_dataframe(f"{DATA_DIR}/{name}/{name}_TRAIN.ts")
    X_te_df, y_te = load_from_tsfile_to_dataframe(f"{DATA_DIR}/{name}/{name}_TEST.ts")
    X_tr = np.array([X_tr_df.iloc[i, 0].values for i in range(len(X_tr_df))], dtype=np.float32)
    X_te = np.array([X_te_df.iloc[i, 0].values for i in range(len(X_te_df))],  dtype=np.float32)
    return X_tr, y_tr, X_te, y_te

paper = pd.read_csv(RESULTS_CSV).set_index("dataset")

print(f"\n{'Dataset':<30} {'Ours':>8} {'Paper':>8} {'Diff':>8} {'Train(s)':>10}")
print("-" * 68)

rows = []
for name in DATASETS:
    try:
        X_tr, y_tr, X_te, y_te = load_dataset(name)
        t0         = time.time()
        params     = fit(X_tr)
        X_tr_t     = transform(X_tr, params)
        clf        = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
        clf.fit(X_tr_t, y_tr)
        train_time = time.time() - t0
        t1         = time.time()
        X_te_t     = transform(X_te, params)
        acc        = clf.score(X_te_t, y_te)
        test_time  = time.time() - t1
        paper_acc  = paper.loc[name, "accuracy"] if name in paper.index else float("nan")
        diff       = acc - paper_acc
        print(f"{name:<30} {acc:>8.4f} {paper_acc:>8.4f} {diff:>+8.4f} {train_time:>9.2f}s")
        rows.append({"dataset": name, "our_accuracy": round(acc,6),
                     "paper_accuracy": round(paper_acc,6), "difference": round(diff,6),
                     "train_time_s": round(train_time,2), "test_time_s": round(test_time,2)})
    except Exception as e:
        print(f"{name:<30} ERROR: {e}")

out = pd.DataFrame(rows)
out.to_csv("../results/our_reproduction_results.csv", index=False)
print(f"\nSaved -> ../results/our_reproduction_results.csv")
print(f"Mean accuracy  (ours):  {out['our_accuracy'].mean():.4f}")
print(f"Mean accuracy  (paper): {out['paper_accuracy'].mean():.4f}")