import pandas as pd

# Load results
baseline = pd.read_csv("results/results.csv")
segmented = pd.read_csv("results/adaptive.csv")

# Merge on dataset name
merged = baseline.merge(segmented, on="dataset", suffixes=("_base", "_ada"))

# --- 1. Mean accuracy ---
mean_base = merged["accuracy_base"].mean()
mean_seg = merged["accuracy_ada"].mean()

print("Mean accuracy:")
print("MiniRocket:", round(mean_base, 4))
print("Adaptive:", round(mean_seg, 4))

# --- 2. Wins / losses ---
wins = (merged["accuracy_ada"] > merged["accuracy_base"]).sum()
losses = (merged["accuracy_ada"] < merged["accuracy_base"]).sum()
ties = (merged["accuracy_ada"] == merged["accuracy_base"]).sum()

print("\nWins:", wins)
print("Losses:", losses)
print("Ties:", ties)

# --- 3. Average improvement ---
merged["improvement"] = merged["accuracy_ada"] - merged["accuracy_base"]

print("\nAverage improvement:", round(merged["improvement"].mean(), 4))

# --- 4. Best improvements ---
print("\nTop 10 improvements:")
print(merged.sort_values("improvement", ascending=False).head(10)[
    ["dataset", "improvement"]
])

# --- 5. Worst cases ---
print("\nWorst 10 cases:")
print(merged.sort_values("improvement").head(10)[
    ["dataset", "improvement"]
])

# --- 6. Runtime comparison ---
mean_time_base = merged["runtime_base"].mean()
mean_time_seg = merged["runtime_ada"].mean()

print("\nAverage runtime:")
print("MiniRocket:", round(mean_time_base, 2), "seconds")
print("Adaptive:", round(mean_time_seg, 2), "seconds")