
"""
AgriVision AI
Phase 5: Data Preprocessing and Feature Engineering
"""

import os
import pandas as pd

DATA_PATH = "dataset/crop_yield/validated_crop_yield.csv"
OUTPUT_DIR = "notebooks/outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n======================================")
print(" AGRIVISION AI - DATA PREPROCESSING")
print("======================================")

# 1. Load validated dataset
df = pd.read_csv(DATA_PATH)

print("\nDataset loaded:", df.shape)

# 2. Remove unnecessary whitespace
text_columns = ["state", "district", "crop", "season"]

for column in text_columns:
    df[column] = df[column].astype(str).str.strip()

# 3. Convert numerical columns
for column in ["area", "yield", "year_start"]:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

# 4. Remove invalid records
df = df.dropna(
    subset=[
        "state",
        "district",
        "crop",
        "season",
        "year_start",
        "area",
        "yield"
    ]
)

df = df[
    (df["area"] > 0) &
    (df["yield"] >= 0)
].copy()

# 5. Feature engineering
df["decade"] = (
    (df["year_start"] // 10) * 10
).astype(int)

# Keep only the features we intend to use.
# Production is deliberately excluded to avoid
# target leakage.

feature_columns = [
    "state",
    "district",
    "crop",
    "season",
    "year_start",
    "area"
]

target_column = "yield"

X = df[feature_columns].copy()
y = df[target_column].copy()

print("\n--- FEATURE INFORMATION ---")

print("Input features:", feature_columns)
print("Target:", target_column)

print("\nFeature dataset shape:", X.shape)
print("Target dataset shape:", y.shape)

print("\n--- CATEGORICAL FEATURES ---")

for column in [
    "state",
    "district",
    "crop",
    "season"
]:
    print(
        column,
        "unique values:",
        X[column].nunique()
    )

print("\n--- NUMERICAL FEATURES ---")

print(X[["year_start", "area"]].describe())

# 6. Save prepared data
X.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "model_features.csv"
    ),
    index=False
)

y.to_frame().to_csv(
    os.path.join(
        OUTPUT_DIR,
        "model_target.csv"
    ),
    index=False
)

print("\n--- FINAL DATASET ---")

print("Records:", len(X))
print("Features:", len(feature_columns))

print("\nPreprocessing completed successfully!")

print("Saved files inside:", OUTPUT_DIR)
