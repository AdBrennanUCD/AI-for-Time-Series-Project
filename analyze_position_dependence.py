import pandas as pd
import sys
sys.path.append("src")

df = pd.read_csv("results/position_dependence.csv")

# Choose threshold
threshold = 0.05

df["position_dependent"] = df["position_score"] > threshold

print(df["position_dependent"].value_counts())

df.to_csv("results/position_dependence_labeled.csv", index=False)