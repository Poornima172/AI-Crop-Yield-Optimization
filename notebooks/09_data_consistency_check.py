
import pandas as pd
import numpy as np

DATA_PATH = "dataset/crop_yield/validated_crop_yield.csv"

print("\n======================================")
print(" AGRIVISION AI - DATA CONSISTENCY AUDIT")
print("======================================")

df = pd.read_csv(DATA_PATH)

# 1. Check dataset columns
print("\nAvailable columns:")
print(df.columns.tolist())

required = ["crop", "year_start", "area", "production", "yield"]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

# 2. Filter Coconut records
coconut = df[
    df["crop"].astype(str).str.strip().str.lower() == "coconut"
].copy()

# 3. Calculate yield from production and area
coconut["calculated_yield"] = (
    coconut["production"] / coconut["area"]
)

coconut["difference"] = (
    coconut["yield"] - coconut["calculated_yield"]
).abs()

print("\n--- COCONUT RECORD COUNTS ---")
print("Total records:", len(coconut))

# 4. Compare reported and calculated yield
print("\n--- REPORTED VS CALCULATED YIELD ---")

print(
    coconut[
        ["year_start", "area", "production",
         "yield", "calculated_yield", "difference"]
    ].describe().round(4)
)

# 5. Compare by year
print("\n--- YEAR-WISE CONSISTENCY ---")

year_summary = coconut.groupby("year_start").agg(
    records=("yield", "count"),
    reported_mean=("yield", "mean"),
    calculated_mean=("calculated_yield", "mean"),
    reported_median=("yield", "median"),
    calculated_median=("calculated_yield", "median"),
    max_difference=("difference", "max")
)

print(year_summary.round(4).to_string())

# 6. Find records with largest inconsistencies
print("\n--- LARGEST DIFFERENCES ---")

print(
    coconut.nlargest(15, "difference")[
        ["state", "district", "year_start",
         "area", "production", "yield",
         "calculated_yield", "difference"]
    ].to_string(index=False)
)

# 7. Save audit results
coconut.to_csv(
    "notebooks/outputs/coconut_consistency_audit.csv",
    index=False
)

print("\nAudit saved:")
print("notebooks/outputs/coconut_consistency_audit.csv")

print("\nData consistency audit completed!")
