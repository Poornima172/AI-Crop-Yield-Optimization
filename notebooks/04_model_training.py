
"""
AgriVision AI
Phase 6: Machine Learning Model Training

Models:
1. Decision Tree Regressor
2. Random Forest Regressor

Uses a time-based train/test split.
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ---------------------------------
# 1. Configuration
# ---------------------------------

FEATURE_PATH = "notebooks/outputs/model_features.csv"
TARGET_PATH = "notebooks/outputs/model_target.csv"

MODEL_DIR = "backend/models"
OUTPUT_DIR = "notebooks/outputs"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n======================================")
print(" AGRIVISION AI - MODEL TRAINING")
print("======================================")

# ---------------------------------
# 2. Load prepared datasets
# ---------------------------------

X = pd.read_csv(FEATURE_PATH)
y = pd.read_csv(TARGET_PATH)["yield"]

print("\nDataset loaded:", X.shape)

# ---------------------------------
# 3. Time-based train/test split
# ---------------------------------

train_mask = X["year_start"] <= 2009
test_mask = X["year_start"] >= 2010

X_train = X.loc[train_mask].copy()
X_test = X.loc[test_mask].copy()

y_train = y.loc[train_mask].copy()
y_test = y.loc[test_mask].copy()

print("\n--- DATA SPLIT ---")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

if len(X_train) == 0 or len(X_test) == 0:
    raise ValueError("Training or testing dataset is empty.")

# ---------------------------------
# 4. Define features
# ---------------------------------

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

# ---------------------------------
# 5. Preprocessing pipeline
# ---------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=5
    ))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# ---------------------------------
# 6. Define models
# ---------------------------------

models = {
    "Decision Tree": DecisionTreeRegressor(
        max_depth=20,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=25,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}

# ---------------------------------
# 7. Train and evaluate
# ---------------------------------

for model_name, regressor in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", regressor)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[model_name] = pipeline

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

# ---------------------------------
# 8. Compare models
# ---------------------------------

results_df = pd.DataFrame(results)

print("\n--- MODEL COMPARISON ---")
print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "model_comparison.csv"
    ),
    index=False
)

# ---------------------------------
# 9. Select best model by RMSE
# ---------------------------------

best_model_name = results_df.loc[
    results_df["RMSE"].idxmin(),
    "Model"
]

best_model = trained_models[best_model_name]

model_path = os.path.join(
    MODEL_DIR,
    "best_crop_yield_model.pkl"
)

joblib.dump(best_model, model_path)

print("\n--- BEST MODEL ---")
print("Selected model:", best_model_name)
print("Saved model:", model_path)

# Save test metrics
metrics_path = os.path.join(
    OUTPUT_DIR,
    "model_metrics.txt"
)

with open(metrics_path, "w", encoding="utf-8") as file:
    file.write(results_df.to_string(index=False))
    file.write(f"\n\nBest model: {best_model_name}")

print("\nModel training completed successfully!")
