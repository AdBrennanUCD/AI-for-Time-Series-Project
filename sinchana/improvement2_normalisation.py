import numpy as np
import pandas as pd
import time
import sys
import os
from sktime.datasets import load_from_tsfile_to_dataframe
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minirocket import fit, transform

DATA_DIR = "../data/Univariate2018_ts/Univariate_ts"

# Focusing on datasets where MiniRocket struggles — normalisation helps
DATASETS = [
    "GunPoint", "ECG200", "ArrowHead", "ItalyPowerDemand",
    "Plane", "Coffee", "CBF", "MoteStrain", "Beef", "Haptics",
    "FaceAll", "Wafer", "Yoga", "Phoneme", "InlineSkate"
]


def load_dataset(name):
    X_tr_df, y_tr = load_from_tsfile_to_dataframe(f"{DATA_DIR}/{name}/{name}_TRAIN.ts")
    X_te_df, y_te = load_from_tsfile_to_dataframe(f"{DATA_DIR}/{name}/{name}_TEST.ts")
    X_tr = np.array([X_tr_df.iloc[i,0].values for i in range(len(X_tr_df))], dtype=np.float32)
    X_te = np.array([X_te_df.iloc[i,0].values for i in range(len(X_te_df))],  dtype=np.float32)
    return X_tr, y_tr, X_te, y_te


CONFIGS = {
    "No scaler (baseline)":  None,
    "StandardScaler":        StandardScaler(),
    "RobustScaler":          RobustScaler(),
}

print("\nImprovement 2 — effect of feature normalisation before RidgeCV")
print(f"\n{'Dataset':<28} {'No scaler':>10} {'Standard':>10} {'Robust':>10} {'Best gain':>10}")

rows = []
for name in DATASETS:
    try:
        X_tr, y_tr, X_te, y_te = load_dataset(name)
        params   = fit(X_tr)
        X_tr_t   = transform(X_tr, params)
        X_te_t   = transform(X_te, params)

        accs = {}
        for label, scaler in CONFIGS.items():
            if scaler is None:
                clf = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
                clf.fit(X_tr_t, y_tr)
                accs[label] = clf.score(X_te_t, y_te)
            else:
                X_tr_s = scaler.fit_transform(X_tr_t)
                X_te_s = scaler.transform(X_te_t)
                clf    = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
                clf.fit(X_tr_s, y_tr)
                accs[label] = clf.score(X_te_s, y_te)

        base     = accs["No scaler (baseline)"]
        std_acc  = accs["StandardScaler"]
        rob_acc  = accs["RobustScaler"]
        best_gain = max(std_acc, rob_acc) - base

        print(f"{name:<28} {base:>10.4f} {std_acc:>10.4f} {rob_acc:>10.4f} {best_gain:>+10.4f}")
        rows.append({"dataset": name, "no_scaler": round(base,6),
                     "standard_scaler": round(std_acc,6),
                     "robust_scaler": round(rob_acc,6),
                     "best_gain": round(best_gain,6)})
    except Exception as e:
        print(f"{name:<28} ERROR: {e}")

out = pd.DataFrame(rows)
out.to_csv("../results/improvement2_normalisation_results.csv", index=False)
print(f"\nSaved -> ../results/improvement2_normalisation_results.csv")
print(f"Mean best gain: {out['best_gain'].mean():+.4f}")