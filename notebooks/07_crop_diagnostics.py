
import pandas as pd

FEATURE_PATH = "notebooks/outputs/model_features.csv"
TARGET_PATH = "notebooks/outputs/model_target.csv"

X = pd.read_csv(FEATURE_PATH)
y = pd.read_csv(TARGET_PATH)["yield"]

comparison = pd.read_csv(
    "notebooks/outputs/improved_crop_comparison.csv"
)

# Count training and testing records for every crop
train = X[X["year_start"] <= 2009]
test = X[X["year_start"] >= 2010]

train_counts = train["crop"].value_counts()
test_counts = test["crop"].value_counts()

comparison["Training_Records"] = (
    comparison["Crop"].map(train_counts).fillna(0).astype(int)
)

comparison["Testing_Records"] = (
    comparison["Crop"].map(test_counts).fillna(0).astype(int)
)

comparison["MAE_Improvement"] = (
    comparison["Original_MAE"] -
    comparison["Improved_MAE"]
)

print("\n======================================")
print(" AGRIVISION AI - CROP DIAGNOSTICS")
print("======================================")

print("\n--- CROPS WITH HIGHEST IMPROVED MAE ---")

print(
    comparison.sort_values(
        "Improved_MAE",
        ascending=False
    ).head(15).round(4).to_string(index=False)
)

print("\n--- CROPS WITH FEWEST TRAINING RECORDS ---")

print(
    comparison.sort_values(
        "Training_Records"
    ).head(15).round(4).to_string(index=False)
)

print("\n--- CROPS WITH THE BIGGEST MAE IMPROVEMENT ---")

print(
    comparison.sort_values(
        "MAE_Improvement",
        ascending=False
    ).head(10).round(4).to_string(index=False)
)

comparison.to_csv(
    "notebooks/outputs/crop_diagnostics.csv",
    index=False
)

print("\nDiagnostics saved to notebooks/outputs/crop_diagnostics.csv")
