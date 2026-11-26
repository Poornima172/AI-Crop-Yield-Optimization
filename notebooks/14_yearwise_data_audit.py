
import pandas as pd
import numpy as np

DATA_PATH = "dataset/crop_yield/validated_crop_yield.csv"

df = pd.read_csv(DATA_PATH)

print("\n======================================")
print(" AGRIVISION AI - YEAR-WISE DATA AUDIT")
print("======================================")

crops_to_check = [
    "Coconut",
    "Cashewnut",
    "HorseGram",
    "Cardamom",
    "Sugarcane"
]

for crop in crops_to_check:

    crop_df = df[df["crop"] == crop].copy()

    print("\n" + "=" * 65)
    print("CROP:", crop)
    print("=" * 65)

    if crop_df.empty:
        print("No records found.")
        continue

    # Year-wise statistics
    yearly = crop_df.groupby("year").agg(
        Records=("yield", "count"),
        Median_Area=("area", "median"),
        Median_Production=("production", "median"),
        Median_Yield=("yield", "median"),
        Mean_Yield=("yield", "mean"),
        Maximum_Yield=("yield", "max")
    ).reset_index()

    print("\n--- YEAR-WISE DISTRIBUTION ---")

    print(
        yearly.round(3).to_string(index=False)
    )

    # Check whether yield equals production / area
    valid = crop_df[
        (crop_df["area"] > 0) &
        crop_df["production"].notna()
    ].copy()

    valid["calculated_yield"] = (
        valid["production"] / valid["area"]
    )

    valid["difference"] = (
        valid["yield"] - valid["calculated_yield"]
    ).abs()

    print("\nMaximum yield calculation difference:")
    print(round(valid["difference"].max(), 8))

    # Show highest records
    print("\n--- FIVE HIGHEST YIELD RECORDS ---")

    columns = [
        "state",
        "district",
        "year",
        "season",
        "area",
        "production",
        "yield"
    ]

    print(
        crop_df.nlargest(5, "yield")[columns]
        .round(3)
        .to_string(index=False)
    )

# Check possible duplicate observation keys
print("\n" + "=" * 65)
print("DUPLICATE OBSERVATION AUDIT")
print("=" * 65)

keys = ["state", "district", "crop", "year", "season"]

duplicate_count = df.duplicated(
    subset=keys,
    keep=False
).sum()

print("Records involved in duplicate keys:", duplicate_count)

print("\nAudit completed!")
