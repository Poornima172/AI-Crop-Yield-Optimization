
"""
AgriVision AI
Advanced Crop Yield Data Quality Analysis
"""

import os
import pandas as pd

# Load original dataset
DATA_PATH = "dataset/crop_yield/agridata.csv"

OUTPUT_DIR = "notebooks/outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n======================================")
print(" AGRIVISION AI - DATA QUALITY ANALYSIS")
print("======================================")

df = pd.read_csv(DATA_PATH)

# Convert numerical columns
for column in ["area", "production", "yield"]:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

# Clean text spacing
for column in ["state", "district", "crop", "season"]:
    df[column] = df[column].astype("string").str.strip()

# Remove records without a usable target or area
valid_df = df.dropna(
    subset=["crop", "year", "area", "yield"]
).copy()

valid_df = valid_df[
    (valid_df["area"] > 0) &
    (valid_df["yield"] >= 0)
].copy()

# Convert year to starting year
valid_df["year_start"] = pd.to_numeric(
    valid_df["year"].astype(str).str.extract(
        r"(\d{4})"
    )[0],
    errors="coerce"
)

valid_df = valid_df.dropna(
    subset=["year_start"]
)

valid_df["year_start"] = (
    valid_df["year_start"].astype(int)
)

print("\n1. VALID DATASET")

print("Original records:", len(df))
print("Valid records:", len(valid_df))
print("Removed records:", len(df) - len(valid_df))

print("\n2. YIELD STATISTICS")

print(valid_df["yield"].describe())

# Crop-wise statistical analysis
crop_stats = (
    valid_df.groupby("crop")["yield"]
    .agg(
        records="count",
        mean="mean",
        median="median",
        minimum="min",
        maximum="max",
        q25=lambda x: x.quantile(0.25),
        q75=lambda x: x.quantile(0.75)
    )
)

crop_stats["iqr"] = (
    crop_stats["q75"] - crop_stats["q25"]
)

crop_stats["lower_bound"] = (
    crop_stats["q25"] - 1.5 * crop_stats["iqr"]
)

crop_stats["upper_bound"] = (
    crop_stats["q75"] + 1.5 * crop_stats["iqr"]
)

crop_stats["potential_outliers"] = (
    valid_df.groupby("crop")["yield"]
    .apply(
        lambda x: (
            (x < x.quantile(0.25) -
             1.5 * (x.quantile(0.75) -
                    x.quantile(0.25))) |
            (x > x.quantile(0.75) +
             1.5 * (x.quantile(0.75) -
                    x.quantile(0.25)))
        ).sum()
    )
)

crop_stats = crop_stats.sort_values(
    "records", ascending=False
)

print("\n3. CROP-WISE YIELD STATISTICS")

print(crop_stats.to_string())

crop_stats.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "crop_yield_quality_report.csv"
    )
)

# Year analysis
print("\n4. YEAR RANGE")

print(
    "Earliest year:",
    valid_df["year_start"].min()
)

print(
    "Latest year:",
    valid_df["year_start"].max()
)

# Season analysis
print("\n5. SEASON-WISE RECORD COUNTS")

print(valid_df["season"].value_counts())

# Check area and yield correlations
print("\n6. AREA AND YIELD CORRELATION")

print(
    valid_df[["area", "yield"]].corr()
)

# Save validated data for the next phase
valid_df.to_csv(
    "dataset/crop_yield/validated_crop_yield.csv",
    index=False
)

print("\n======================================")
print(" DATA QUALITY ANALYSIS COMPLETED")
print("======================================")

print(
    "\nSaved report:",
    "notebooks/outputs/crop_yield_quality_report.csv"
)

print(
    "Saved validated dataset:",
    "dataset/crop_yield/validated_crop_yield.csv"
)
