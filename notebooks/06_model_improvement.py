
"""
AgriVision AI
Phase 8: Model Improvement using Log Transformation
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

FEATURE_PATH = "notebooks/outputs/model_features.csv"
TARGET_PATH = "notebooks/outputs/model_target.csv"

MODEL_DIR = "backend/models"
OUTPUT_DIR = "notebooks/outputs"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n======================================")
print(" AGRIVISION AI - MODEL IMPROVEMENT")
print("======================================")

# 1. Load data
X = pd.read_csv(FEATURE_PATH)
y = pd.read_csv(TARGET_PATH)["yield"]

# 2. Time-based split
train_mask = X["year_start"] <= 2009
test_mask = X["year_start"] >= 2010

X_train = X.loc[train_mask].copy()
X_test = X.loc[test_mask].copy()

y_train = y.loc[train_mask].copy()
y_test = y.loc[test_mask].copy()

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 3. Load existing model
old_model = joblib.load(
    os.path.join(MODEL_DIR, "best_crop_yield_model.pkl")
)

old_predictions = old_model.predict(X_test)

# 4. Prepare preprocessing
categorical_features = [
    "state",
    "district",
    "crop",
    "season"
]

numerical_features = [
    "year_start",
    "area"
]

preprocessor = ColumnTransformer([
    (
        "num",
        SimpleImputer(strategy="median"),
        numerical_features
    ),
    (
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=5
            ))
        ]),
        categorical_features
    )
])

# 5. Create Random Forest pipeline
base_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        max_depth=25,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

# 6. Apply log transformation to target
improved_model = TransformedTargetRegressor(
    regressor=base_pipeline,
    func=np.log1p,
    inverse_func=np.expm1
)

# 7. Train improved model
print("\nTraining log-transformed Random Forest...")

improved_model.fit(X_train, y_train)

improved_predictions = improved_model.predict(X_test)

# 8. Evaluation function
def calculate_metrics(actual, predicted):

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2 Score": r2_score(actual, predicted),
        "Median Absolute Error": np.median(
            np.abs(actual - predicted)
        )
    }

old_metrics = calculate_metrics(
    y_test,
    old_predictions
)

new_metrics = calculate_metrics(
    y_test,
    improved_predictions
)

comparison = pd.DataFrame([
    {"Model": "Original Random Forest", **old_metrics},
    {"Model": "Log Transformed Random Forest", **new_metrics}
])

print("\n--- MODEL COMPARISON ---")
print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    os.path.join(OUTPUT_DIR, "improved_model_comparison.csv"),
    index=False
)

# 9. Crop-wise comparison
crop_results = []

for crop, indices in X_test.groupby("crop").groups.items():

    actual = y_test.loc[indices]

    old_pred = pd.Series(
        old_predictions,
        index=X_test.index
    ).loc[indices]

    new_pred = pd.Series(
        improved_predictions,
        index=X_test.index
    ).loc[indices]

    crop_results.append({
        "Crop": crop,
        "Records": len(indices),
        "Original_MAE": mean_absolute_error(
            actual, old_pred
        ),
        "Improved_MAE": mean_absolute_error(
            actual, new_pred
        )
    })

crop_comparison = pd.DataFrame(crop_results)

crop_comparison.to_csv(
    os.path.join(OUTPUT_DIR, "improved_crop_comparison.csv"),
    index=False
)

print("\n--- CROP-WISE MAE COMPARISON ---")
print(
    crop_comparison.sort_values(
        "Improved_MAE"
    ).head(10).round(4).to_string(index=False)
)

# 10. Save candidate separately
candidate_path = os.path.join(
    MODEL_DIR,
    "log_transformed_crop_yield_model.pkl"
)

joblib.dump(improved_model, candidate_path)

print("\nCandidate model saved:", candidate_path)

print("\nModel improvement experiment completed!")
