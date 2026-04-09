import os
import time
import numpy as np
import pandas as pd

from sklearn.linear_model import RidgeClassifierCV
from code.minirocket import fit, transform

def segment_series(X, n_segments=4, min_length=50):
    n_samples, n_timesteps = X.shape
    
    # If too short, don't segment
    if n_timesteps // n_segments < min_length:
        return [X]  # fallback: no segmentation
    
    segment_length = n_timesteps // n_segments
    segments = []
    
    for i in range(n_segments):
        start = i * segment_length
        end = (i + 1) * segment_length if i < n_segments - 1 else n_timesteps
        segments.append(X[:, start:end])
    
    return segments

def choose_n_segments(X, min_length=50):
    n_timesteps = X.shape[1]

    if n_timesteps < min_length * 2:
        return 1
    elif n_timesteps < min_length * 4:
        return 2
    else:
        return 4

DATASET_PATH = "datasets"
RESULTS_PATH = "results/adaptive.csv"

results = []

datasets = sorted(os.listdir(DATASET_PATH))

for dataset in datasets:

    dataset_dir = os.path.join(DATASET_PATH, dataset)

    if not os.path.isdir(dataset_dir):
        continue

    print(f"\nRunning dataset: {dataset}")

    train_file = os.path.join(dataset_dir, f"{dataset}_TRAIN.tsv")
    test_file = os.path.join(dataset_dir, f"{dataset}_TEST.tsv")

    if not os.path.exists(train_file):
        print("Skipping (missing files)")
        continue

    # Load data
    train = np.loadtxt(train_file).astype(np.float32)
    test = np.loadtxt(test_file).astype(np.float32)

    X_train = train[:,1:].astype(np.float32)
    y_train = train[:,0].astype(np.int32)

    X_test = test[:,1:].astype(np.float32)
    y_test = test[:,0].astype(np.int32)

    X_train = np.ascontiguousarray(X_train)
    X_test = np.ascontiguousarray(X_test)

    start = time.time()

    # MiniRocket transform
    n_segments = choose_n_segments(X_train)

    print(f"Using {n_segments} segments")

    train_segments = segment_series(X_train, n_segments)
    test_segments = segment_series(X_test, n_segments)

    actual_segments = len(train_segments)

    # IMPORTANT: update segment count dynamically
    actual_segments = len(train_segments)

    train_features_list = []
    test_features_list = []

    for i in range(actual_segments):
        print(f"Processing segment {i+1}/{n_segments}")
    
        params = fit(train_segments[i])
    
        train_feat = transform(train_segments[i], params)
        test_feat = transform(test_segments[i], params)
    
        train_features_list.append(train_feat)
        test_features_list.append(test_feat)

    # Concatenate all segment features
    X_train_features = np.hstack(train_features_list)
    X_test_features = np.hstack(test_features_list)

    # Classifier
    clf = RidgeClassifierCV(alphas=np.logspace(-3,3,10))
    clf.fit(X_train_features, y_train)

    accuracy = clf.score(X_test_features, y_test)

    runtime = time.time() - start

    print(f"Accuracy: {accuracy:.4f} | Time: {runtime:.2f}s")

    results.append({
        "dataset": dataset,
        "accuracy": accuracy,
        "runtime": runtime
    })

# Save results
df = pd.DataFrame(results)
df.to_csv(RESULTS_PATH, index=False)

print("\nFinished all datasets.")