
import pandas as pd
import numpy as np

FEATURE_PATH = "notebooks/outputs/model_features.csv"
TARGET_PATH = "notebooks/outputs/model_target.csv"
PREDICTION_PATH = "notebooks/outputs/test_predictions.csv"

OUTPUT_PATH = "notebooks/outputs/crop_baseline_comparison.csv"

print("\n======================================")
print(" AGRIVISION AI - BASELINE COMPARISON")
print("======================================")

# 1. Load training dataset and test predictions
X = pd.read_csv(FEATURE_PATH)
y = pd.read_csv(TARGET_PATH)
predictions = pd.read_csv(PREDICTION_PATH)

# Identify target column
if "yield" in y.columns:
    target = y["yield"]
elif len(y.columns) == 1:
    target = y.iloc[:, 0]
else:
    raise ValueError("Could not identify the yield target column.")

if len(X) != len(target):
    raise ValueError("Feature and target row counts do not match.")

# 2. Reconstruct training data using the original time split
training_data = X.copy()
training_data["actual_yield"] = target.values

training_data = training_data[
    training_data["year_start"] <= 2009
]

print("\nTraining records:", len(training_data))
print("Test records:", len(predictions))

# 3. Calculate each crop's median yield from training data only
crop_medians = training_data.groupby("crop")[
    "actual_yield"
].median()

# 4. Apply baseline predictions to test records
predictions["baseline_prediction"] = (
    predictions["crop"].map(crop_medians)
)

# Identify crops without training data
missing = predictions["baseline_prediction"].isna().sum()

print("\nTest records without a crop baseline:", missing)

# Exclude records without a baseline from the comparison
comparison = predictions.dropna(
    subset=["baseline_prediction"]
).copy()

comparison["baseline_absolute_error"] = (
    comparison["actual_yield"] -
    comparison["baseline_prediction"]
).abs()

# 5. Calculate crop-wise performance
results = comparison.groupby("crop").agg(
    Records=("actual_yield", "count"),
    RandomForest_MAE=("absolute_error", "mean"),
    Baseline_MAE=("baseline_absolute_error", "mean")
).reset_index()

results["Improvement_Percent"] = (
    (results["Baseline_MAE"] - results["RandomForest_MAE"])
    / results["Baseline_MAE"].replace(0, np.nan)
) * 100

results = results.sort_values(
    "Improvement_Percent",
    ascending=False
)

# 6. Overall comparison on the same test records
rf_mae = comparison["absolute_error"].mean()
baseline_mae = comparison["baseline_absolute_error"].mean()

print("\n--- OVERALL MAE COMPARISON ---")
print(f"Random Forest MAE: {rf_mae:.4f}")
print(f"Median Baseline MAE: {baseline_mae:.4f}")

if baseline_mae > 0:
    improvement = (
        (baseline_mae - rf_mae) / baseline_mae
    ) * 100
    print(f"Random Forest improvement: {improvement:.2f}%")

# 7. Show crops where Random Forest performs best
print("\n--- TOP 15 CROPS: RANDOM FOREST IMPROVEMENT ---")
print(results.head(15).round(4).to_string(index=False))

# 8. Show crops where Random Forest performs worse
print("\n--- TOP 15 CROPS: RANDOM FOREST UNDERPERFORMANCE ---")
print(
    results.sort_values(
        "Improvement_Percent"
    ).head(15).round(4).to_string(index=False)
)

# 9. Save results
results.to_csv(OUTPUT_PATH, index=False)

print("\nReport saved:")
print(OUTPUT_PATH)

print("\nBaseline comparison completed!")
