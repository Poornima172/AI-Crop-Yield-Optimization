
"""
AgriVision AI
Phase 7: Detailed Model Evaluation
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

FEATURE_PATH = "notebooks/outputs/model_features.csv"
TARGET_PATH = "notebooks/outputs/model_target.csv"
MODEL_PATH = "backend/models/best_crop_yield_model.pkl"
OUTPUT_DIR = "notebooks/outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n======================================")
print(" AGRIVISION AI - MODEL EVALUATION")
print("======================================")

# 1. Load data and trained model
X = pd.read_csv(FEATURE_PATH)
y = pd.read_csv(TARGET_PATH)["yield"]

model = joblib.load(MODEL_PATH)

# 2. Recreate the same time-based test split
test_mask = X["year_start"] >= 2010

X_test = X.loc[test_mask].copy()
y_test = y.loc[test_mask].copy()

print("\nTest records:", len(X_test))

# 3. Generate predictions
predictions = model.predict(X_test)

evaluation = X_test.copy()
evaluation["actual_yield"] = y_test.values
evaluation["predicted_yield"] = predictions

evaluation["absolute_error"] = np.abs(
    evaluation["actual_yield"] -
    evaluation["predicted_yield"]
)

# 4. Overall evaluation
print("\n--- OVERALL PERFORMANCE ---")

print(
    "MAE:",
    round(mean_absolute_error(y_test, predictions), 4)
)

print(
    "RMSE:",
    round(
        np.sqrt(mean_squared_error(y_test, predictions)),
        4
    )
)

print(
    "R2 Score:",
    round(r2_score(y_test, predictions), 4)
)

print(
    "Median Absolute Error:",
    round(evaluation["absolute_error"].median(), 4)
)

# 5. Crop-wise evaluation
crop_results = []

for crop, group in evaluation.groupby("crop"):

    actual = group["actual_yield"]
    predicted = group["predicted_yield"]

    crop_results.append({
        "Crop": crop,
        "Records": len(group),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2 Score": (
            r2_score(actual, predicted)
            if len(group) >= 2
            else np.nan
        )
    })

crop_df = pd.DataFrame(crop_results)

crop_df = crop_df.sort_values(
    by="MAE",
    ascending=True
)

crop_df.to_csv(
    os.path.join(OUTPUT_DIR, "crop_wise_evaluation.csv"),
    index=False
)

print("\n--- TOP 10 CROPS BY LOWEST MAE ---")
print(crop_df.head(10).round(4).to_string(index=False))

print("\n--- 10 CROPS WITH HIGHEST MAE ---")
print(
    crop_df.sort_values(
        by="MAE",
        ascending=False
    ).head(10).round(4).to_string(index=False)
)

# 6. Save prediction comparison
evaluation.to_csv(
    os.path.join(OUTPUT_DIR, "test_predictions.csv"),
    index=False
)

print("\n--- OUTPUT FILES ---")
print("1. notebooks/outputs/crop_wise_evaluation.csv")
print("2. notebooks/outputs/test_predictions.csv")

print("\nDetailed evaluation completed successfully!")
