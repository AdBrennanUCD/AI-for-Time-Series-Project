import pandas as pd
import sys
sys.path.append("src")

baseline = pd.read_csv("results/results.csv")
segmented = pd.read_csv("results/segmented.csv")
position = pd.read_csv("results/position_dependence_labeled.csv")

# Merge all
df = baseline.merge(segmented, on="dataset", suffixes=("_base", "_seg"))
df = df.merge(position, on="dataset")

# Compute improvement
df["improvement"] = df["accuracy_seg"] - df["accuracy_base"]

# Split groups
pos_dep = df[df["position_dependent"] == True]
pos_indep = df[df["position_dependent"] == False]

print("\nPosition-dependent datasets:")
print("Mean improvement:", pos_dep["improvement"].mean())

print("\nPosition-independent datasets:")
print("Mean improvement:", pos_indep["improvement"].mean())

print("\nTop position-dependent datasets:")
print(pos_dep.sort_values("improvement", ascending=False).head(10))