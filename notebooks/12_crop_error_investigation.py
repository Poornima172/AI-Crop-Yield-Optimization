
import pandas as pd

FEATURE_PATH = "notebooks/outputs/model_features.csv"
TARGET_PATH = "notebooks/outputs/model_target.csv"
PREDICTION_PATH = "notebooks/outputs/test_predictions.csv"

CROPS_TO_CHECK = ["HorseGram", "Cardamom", "Cashewnut"]

print("\n======================================")
print(" AGRIVISION AI - CROP ERROR ANALYSIS")
print("======================================")

# Load data
X = pd.read_csv(FEATURE_PATH)
y = pd.read_csv(TARGET_PATH)
test = pd.read_csv(PREDICTION_PATH)

target = y["yield"] if "yield" in y.columns else y.iloc[:, 0]

if len(X) != len(target):
    raise ValueError("Feature and target row counts do not match.")

# Reconstruct training data
training = X.copy()
training["actual_yield"] = target.values

training = training[training["year_start"] <= 2009]

# Calculate training median for each crop
crop_medians = training.groupby("crop")["actual_yield"].median()

test["baseline_prediction"] = test["crop"].map(crop_medians)

# Analyze each selected crop
for crop in CROPS_TO_CHECK:

    print("\n" + "=" * 55)
    print(f"CROP: {crop}")
    print("=" * 55)

    crop_test = test[test["crop"] == crop].copy()

    if crop_test.empty:
        print("No test records found.")
        continue

    crop_train = training[training["crop"] == crop]

    print("\n--- RECORD COUNTS ---")
    print("Training records:", len(crop_train))
    print("Testing records:", len(crop_test))

    print("\n--- TRAINING YIELD DISTRIBUTION ---")
    print(
        crop_train["actual_yield"]
        .describe(percentiles=[0.25, 0.50, 0.75, 0.90])
        .round(4)
        .to_string()
    )

    print("\n--- TEST ACTUAL YIELD DISTRIBUTION ---")
    print(
        crop_test["actual_yield"]
        .describe(percentiles=[0.25, 0.50, 0.75, 0.90])
        .round(4)
        .to_string()
    )

    print("\n--- PREDICTION DISTRIBUTION ---")
    print(
        crop_test["predicted_yield"]
        .describe()
        .round(4)
        .to_string()
    )

    print("\n--- BASELINE ---")
    print(
        "Training median prediction:",
        round(crop_medians.get(crop, float("nan")), 4)
    )

    print("\n--- ERROR COMPARISON ---")

    rf_mae = (
        crop_test["actual_yield"] -
        crop_test["predicted_yield"]
    ).abs().mean()

    baseline_mae = (
        crop_test["actual_yield"] -
        crop_test["baseline_prediction"]
    ).abs().mean()

    print(f"Random Forest MAE: {rf_mae:.4f}")
    print(f"Median Baseline MAE: {baseline_mae:.4f}")

    print("\n--- YEAR-WISE RANDOM FOREST ERRORS ---")

    yearly = crop_test.groupby("year_start").agg(
        Records=("actual_yield", "count"),
        Actual_Mean=("actual_yield", "mean"),
        Predicted_Mean=("predicted_yield", "mean"),
        RF_MAE=("absolute_error", "mean")
    ).reset_index()

    print(yearly.round(4).to_string(index=False))

    print("\n--- SAMPLE PREDICTIONS ---")

    print(
        crop_test[
            [
                "state",
                "district",
                "year_start",
                "actual_yield",
                "predicted_yield",
                "baseline_prediction",
                "absolute_error"
            ]
        ].head(10).round(4).to_string(index=False)
    )

print("\n======================================")
print(" CROP ERROR INVESTIGATION COMPLETED")
print("======================================")
