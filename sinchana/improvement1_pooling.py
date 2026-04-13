import numpy as np
import pandas as pd
import time
import sys
import os
from sktime.datasets import load_from_tsfile_to_dataframe
from sklearn.linear_model import RidgeClassifierCV
from numba import njit, prange, vectorize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minirocket import fit, _fit_dilations, _quantiles

DATA_DIR = "../data/Univariate2018_ts/Univariate_ts"

DATASETS = [
    "GunPoint", "ECG200", "ArrowHead", "ItalyPowerDemand",
    "Plane", "Coffee", "CBF", "MoteStrain", "Beef", "Haptics"
]

#  kernel index combinations (same as minirocket.py)
INDICES = np.array((
    0,1,2,0,1,3,0,1,4,0,1,5,0,1,6,0,1,7,0,1,8,
    0,2,3,0,2,4,0,2,5,0,2,6,0,2,7,0,2,8,0,3,4,
    0,3,5,0,3,6,0,3,7,0,3,8,0,4,5,0,4,6,0,4,7,
    0,4,8,0,5,6,0,5,7,0,5,8,0,6,7,0,6,8,0,7,8,
    1,2,3,1,2,4,1,2,5,1,2,6,1,2,7,1,2,8,1,3,4,
    1,3,5,1,3,6,1,3,7,1,3,8,1,4,5,1,4,6,1,4,7,
    1,4,8,1,5,6,1,5,7,1,5,8,1,6,7,1,6,8,1,7,8,
    2,3,4,2,3,5,2,3,6,2,3,7,2,3,8,2,4,5,2,4,6,
    2,4,7,2,4,8,2,5,6,2,5,7,2,5,8,2,6,7,2,6,8,
    2,7,8,3,4,5,3,4,6,3,4,7,3,4,8,3,5,6,3,5,7,
    3,5,8,3,6,7,3,6,8,3,7,8,4,5,6,4,5,7,4,5,8,
    4,6,7,4,6,8,4,7,8,5,6,7,5,6,8,5,7,8,6,7,8
), dtype=np.int32).reshape(84, 3)


@njit(fastmath=True, parallel=True, cache=True)
def transform_extended(X, dilations, num_features_per_dilation, biases):
    """
    Extended transform: computes PPV + MPV + MEAN for every kernel/dilation.
    PPV  = proportion of values above bias          (original MiniRocket)
    MPV  = mean of values above bias                (new)
    MEAN = global mean of convolution output        (new)
    Result: 3x as many features as standard MiniRocket.
    """
    num_examples, input_length = X.shape
    num_kernels   = 84
    num_features  = num_kernels * np.sum(num_features_per_dilation)

    # 3 feature banks
    ppv  = np.zeros((num_examples, num_features), dtype=np.float32)
    mpv  = np.zeros((num_examples, num_features), dtype=np.float32)
    mean = np.zeros((num_examples, num_features), dtype=np.float32)

    indices = np.array((
        0,1,2,0,1,3,0,1,4,0,1,5,0,1,6,0,1,7,0,1,8,
        0,2,3,0,2,4,0,2,5,0,2,6,0,2,7,0,2,8,0,3,4,
        0,3,5,0,3,6,0,3,7,0,3,8,0,4,5,0,4,6,0,4,7,
        0,4,8,0,5,6,0,5,7,0,5,8,0,6,7,0,6,8,0,7,8,
        1,2,3,1,2,4,1,2,5,1,2,6,1,2,7,1,2,8,1,3,4,
        1,3,5,1,3,6,1,3,7,1,3,8,1,4,5,1,4,6,1,4,7,
        1,4,8,1,5,6,1,5,7,1,5,8,1,6,7,1,6,8,1,7,8,
        2,3,4,2,3,5,2,3,6,2,3,7,2,3,8,2,4,5,2,4,6,
        2,4,7,2,4,8,2,5,6,2,5,7,2,5,8,2,6,7,2,6,8,
        2,7,8,3,4,5,3,4,6,3,4,7,3,4,8,3,5,6,3,5,7,
        3,5,8,3,6,7,3,6,8,3,7,8,4,5,6,4,5,7,4,5,8,
        4,6,7,4,6,8,4,7,8,5,6,7,5,6,8,5,7,8,6,7,8
    ), dtype=np.int32).reshape(84, 3)

    for ex in prange(num_examples):
        _X = X[ex]
        A  = -_X
        G  = _X + _X + _X
        fi = 0

        for di in range(len(dilations)):
            _pad0   = di % 2
            dil     = dilations[di]
            padding = ((9 - 1) * dil) // 2
            nf      = num_features_per_dilation[di]

            C_alpha = np.zeros(input_length, dtype=np.float32)
            C_alpha[:] = A
            C_gamma = np.zeros((9, input_length), dtype=np.float32)
            C_gamma[9 // 2] = G

            start = dil
            end   = input_length - padding
            for gi in range(9 // 2):
                C_alpha[-end:] += A[:end]
                C_gamma[gi, -end:] = G[:end]
                end += dil
            for gi in range(9 // 2 + 1, 9):
                C_alpha[:-start] += A[start:]
                C_gamma[gi, :-start] = G[start:]
                start += dil

            for ki in range(num_kernels):
                fe     = fi + nf
                _pad1  = (_pad0 + ki) % 2
                i0, i1, i2 = indices[ki]
                C = C_alpha + C_gamma[i0] + C_gamma[i1] + C_gamma[i2]
                if _pad1 != 0:
                    C = C[padding:-padding]

                c_mean = np.mean(C)

                for fc in range(nf):
                    b = biases[fi + fc]
                    # PPV
                    ppv_val  = np.float32(0)
                    mpv_sum  = np.float32(0)
                    mpv_cnt  = np.int32(0)
                    for v in C:
                        if v > b:
                            ppv_val += np.float32(1)
                            mpv_sum += v
                            mpv_cnt += 1
                    n = len(C)
                    ppv[ex,  fi + fc] = ppv_val / n
                    mpv[ex,  fi + fc] = mpv_sum / mpv_cnt if mpv_cnt > 0 else np.float32(0)
                    mean[ex, fi + fc] = c_mean
                fi = fe

    # Concatenate PPV + MPV + MEAN  →  3 × 10,000 = 30,000 features
    out = np.empty((num_examples, num_features * 3), dtype=np.float32)
    out[:, :num_features]              = ppv
    out[:, num_features:2*num_features] = mpv
    out[:, 2*num_features:]            = mean
    return out


def load_dataset(name):
    X_tr_df, y_tr = load_from_tsfile_to_dataframe(f"{DATA_DIR}/{name}/{name}_TRAIN.ts")
    X_te_df, y_te = load_from_tsfile_to_dataframe(f"{DATA_DIR}/{name}/{name}_TEST.ts")
    X_tr = np.array([X_tr_df.iloc[i,0].values for i in range(len(X_tr_df))], dtype=np.float32)
    X_te = np.array([X_te_df.iloc[i,0].values for i in range(len(X_te_df))],  dtype=np.float32)
    return X_tr, y_tr, X_te, y_te


print("\nImprovement 1 — PPV + MPV + MEAN pooling vs baseline PPV only")
print(f"\n{'Dataset':<25} {'Baseline':>9} {'Extended':>9} {'Gain':>8} {'Time(s)':>9}")


rows = []
for name in DATASETS:
    try:
        X_tr, y_tr, X_te, y_te = load_dataset(name)
        params = fit(X_tr)
        dilations, num_features_per_dilation, biases = params

        # Baseline
        from minirocket import transform as ppv_transform
        clf_base = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
        clf_base.fit(ppv_transform(X_tr, params), y_tr)
        acc_base = clf_base.score(ppv_transform(X_te, params), y_te)

        # Extended
        t0       = time.time()
        X_tr_ext = transform_extended(X_tr, dilations, num_features_per_dilation, biases)
        X_te_ext = transform_extended(X_te, dilations, num_features_per_dilation, biases)
        clf_ext  = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
        clf_ext.fit(X_tr_ext, y_tr)
        acc_ext  = clf_ext.score(X_te_ext, y_te)
        elapsed  = time.time() - t0

        gain = acc_ext - acc_base
        print(f"{name:<25} {acc_base:>9.4f} {acc_ext:>9.4f} {gain:>+8.4f} {elapsed:>8.2f}s")
        rows.append({"dataset": name, "baseline_accuracy": round(acc_base,6),
                     "extended_accuracy": round(acc_ext,6), "gain": round(gain,6),
                     "time_s": round(elapsed,2)})
    except Exception as e:
        print(f"{name:<25} ERROR: {e}")

out = pd.DataFrame(rows)
out.to_csv("../results/improvement1_pooling_results.csv", index=False)
print(f"\nSaved -> ../results/improvement1_pooling_results.csv")
print(f"Mean gain: {out['gain'].mean():+.4f}")