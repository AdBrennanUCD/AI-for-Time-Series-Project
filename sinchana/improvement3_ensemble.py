import numpy as np
import pandas as pd
import time
import sys
import os
from sktime.datasets import load_from_tsfile_to_dataframe
from sklearn.linear_model import RidgeClassifierCV

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minirocket import fit, transform

DATA_DIR = "../data/Univariate2018_ts/Univariate_ts"

# Small datasets benefit most from ensembling — high variance with single run
DATASETS = [
    "Beef", "Coffee", "Herring", "BeetleFly", "BirdChicken",
    "GunPoint", "ECG200", "ArrowHead", "Plane", "OliveOil"
]


def load_dataset(name):
    X_tr_df, y_tr = load_from_tsfile_to_dataframe(f"{DATA_DIR}/{name}/{name}_TRAIN.ts")
    X_te_df, y_te = load_from_tsfile_to_dataframe(f"{DATA_DIR}/{name}/{name}_TEST.ts")
    X_tr = np.array([X_tr_df.iloc[i,0].values for i in range(len(X_tr_df))], dtype=np.float32)
    X_te = np.array([X_te_df.iloc[i,0].values for i in range(len(X_te_df))],  dtype=np.float32)
    return X_tr, y_tr, X_te, y_te


def run_single(X_tr, y_tr, X_te, y_te, seed=0):
    np.random.seed(seed)
    params   = fit(X_tr)
    X_tr_t   = transform(X_tr, params)
    X_te_t   = transform(X_te, params)
    clf      = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
    clf.fit(X_tr_t, y_tr)
    return clf.score(X_te_t, y_te)


def run_ensemble(X_tr, y_tr, X_te, y_te, n_runs=5):
    """
    Run MiniRocket n times with different seeds.
    Concatenate all feature sets → train one Ridge on combined features.
    More features = more diverse views of the time series = lower variance.
    """
    tr_parts, te_parts = [], []
    for seed in range(n_runs):
        np.random.seed(seed)
        params = fit(X_tr)
        tr_parts.append(transform(X_tr, params))
        te_parts.append(transform(X_te, params))

    X_tr_ens = np.concatenate(tr_parts, axis=1)  # n_runs × 10k features
    X_te_ens = np.concatenate(te_parts, axis=1)
    clf      = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
    clf.fit(X_tr_ens, y_tr)
    return clf.score(X_te_ens, y_te)


print("\nImprovement 3 — ensemble (5 seeds) vs single run")
print(f"\n{'Dataset':<25} {'Single':>8} {'Ensemble×5':>11} {'Gain':>8} {'Time(s)':>9}")


rows = []
for name in DATASETS:
    try:
        X_tr, y_tr, X_te, y_te = load_dataset(name)

        # Single run baseline (average 5 seeds to get fair comparison)
        single_accs = [run_single(X_tr, y_tr, X_te, y_te, seed=s) for s in range(5)]
        acc_single  = np.mean(single_accs)

        # Ensemble
        t0          = time.time()
        acc_ens     = run_ensemble(X_tr, y_tr, X_te, y_te, n_runs=5)
        elapsed     = time.time() - t0

        gain = acc_ens - acc_single
        print(f"{name:<25} {acc_single:>8.4f} {acc_ens:>11.4f} {gain:>+8.4f} {elapsed:>8.2f}s")
        rows.append({"dataset": name, "single_mean_acc": round(acc_single,6),
                     "ensemble_acc": round(acc_ens,6), "gain": round(gain,6),
                     "time_s": round(elapsed,2)})
    except Exception as e:
        print(f"{name:<25} ERROR: {e}")

out = pd.DataFrame(rows)
out.to_csv("../results/improvement3_ensemble_results.csv", index=False)
print(f"\nSaved -> ../results/improvement3_ensemble_results.csv")
print(f"Mean gain: {out['gain'].mean():+.4f}")