
import pandas as pd
import numpy as np

FEATURE_PATH = "notebooks/outputs/model_features.csv"
TARGET_PATH = "notebooks/outputs/model_target.csv"
PREDICTION_PATH = "notebooks/outputs/test_predictions.csv"

X = pd.read_csv(FEATURE_PATH)
y = pd.read_csv(TARGET_PATH)["yield"]

df = X.copy()
df["yield"] = y

print("\n======================================")
print(" AGRIVISION AI - COCONUT ANALYSIS")
print("======================================")

# 1. Filter Coconut records
coconut = df[df["crop"].str.lower() == "coconut"].copy()

# 2. Separate training and testing periods
train = coconut[coconut["year_start"] <= 2009]
test = coconut[coconut["year_start"] >= 2010]

print("\n--- RECORD COUNTS ---")
print("Total Coconut records:", len(coconut))
print("Training records:", len(train))
print("Testing records:", len(test))

# 3. Yield distribution
print("\n--- TRAINING YIELD STATISTICS ---")
print(train["yield"].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
))

print("\n--- TESTING YIELD STATISTICS ---")
print(test["yield"].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
))

# 4. Extreme yield records
print("\n--- TOP 15 COCONUT YIELD RECORDS ---")

print(
    coconut.nlargest(15, "yield")[
        ["state", "district", "year_start", "season", "area", "yield"]
    ].to_string(index=False)
)

# 5. Compare yearly average yield
print("\n--- COCONUT YEAR-WISE AVERAGE YIELD ---")

yearly = coconut.groupby("year_start")["yield"].agg(
    ["count", "mean", "median", "max"]
)

print(yearly.round(4).to_string())

# 6. Check original model's Coconut prediction errors
predictions = pd.read_csv(PREDICTION_PATH)

coconut_predictions = predictions[
    predictions["crop"].str.lower() == "coconut"
].copy()

print("\n--- ORIGINAL MODEL: LARGEST COCONUT ERRORS ---")

print(
    coconut_predictions.nlargest(10, "absolute_error")[
        ["state", "district", "year_start",
         "actual_yield", "predicted_yield", "absolute_error"]
    ].to_string(index=False)
)

print("\nCoconut analysis completed successfully!")
