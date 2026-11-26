
import pandas as pd
import numpy as np

DATA_PATH = "dataset/crop_yield/validated_crop_yield.csv"

df = pd.read_csv(DATA_PATH)

print("\n======================================")
print(" AGRIVISION AI - ALL CROP DISTRIBUTION")
print("======================================")

# 1. Crop-wise yield statistics
crop_stats = df.groupby("crop")["yield"].agg(
    Records="count",
    Mean="mean",
    Median="median",
    Std="std",
    Minimum="min",
    Maximum="max"
).reset_index()

crop_stats["Mean_Median_Ratio"] = (
    crop_stats["Mean"] /
    crop_stats["Median"].replace(0, np.nan)
)

# 2. Sort crops by maximum yield
crop_stats = crop_stats.sort_values(
    "Maximum",
    ascending=False
)

print("\n--- TOP 15 CROPS BY MAXIMUM YIELD ---")

print(
    crop_stats.head(15).round(3).to_string(index=False)
)

# 3. Sort crops by mean/median ratio
print("\n--- TOP 15 CROPS BY MEAN TO MEDIAN RATIO ---")

print(
    crop_stats.sort_values(
        "Mean_Median_Ratio",
        ascending=False
    ).head(15).round(3).to_string(index=False)
)

# 4. Save report
crop_stats.to_csv(
    "notebooks/outputs/all_crop_distribution.csv",
    index=False
)

print("\nReport saved:")
print("notebooks/outputs/all_crop_distribution.csv")

print("\nDistribution analysis completed!")
