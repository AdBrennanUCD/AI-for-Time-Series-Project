import os
import numpy as np
import pandas as pd

import sys
sys.path.append("src")
from position_dependence import compute_position_dependence

DATASET_PATH = "datasets"
results = []

for dataset in sorted(os.listdir(DATASET_PATH)):
    
    dataset_dir = os.path.join(DATASET_PATH, dataset)
    
    if not os.path.isdir(dataset_dir):
        continue
    
    train_file = os.path.join(dataset_dir, f"{dataset}_TRAIN.tsv")
    test_file = os.path.join(dataset_dir, f"{dataset}_TEST.tsv")
    
    if not os.path.exists(train_file):
        continue
    
    print(f"Processing {dataset}")
    
    train = np.loadtxt(train_file)
    test = np.loadtxt(test_file)
    
    X_train = train[:,1:].astype(np.float32)
    y_train = train[:,0]
    
    X_test = test[:,1:].astype(np.float32)
    y_test = test[:,0]
    
    score = compute_position_dependence(X_train, y_train, X_test, y_test)
    
    results.append({
        "dataset": dataset,
        "position_score": score
    })

df = pd.DataFrame(results)
df.to_csv("results/position_dependence.csv", index=False)

print("Done.")