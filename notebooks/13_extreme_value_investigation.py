
import pandas as pd

DATA_PATH = "dataset/crop_yield/validated_crop_yield.csv"

df = pd.read_csv(DATA_PATH)

print("\n======================================")
print(" AGRIVISION AI - EXTREME VALUE AUDIT")
print("======================================")

crops_to_check = [
    "HorseGram",
    "Cardamom",
    "Cashewnut",
    "Coconut"
]

for crop in crops_to_check:

    crop_df = df[df["crop"] == crop].copy()

    print("\n" + "=" * 55)
    print("CROP:", crop)
    print("=" * 55)

    if crop_df.empty:
        print("No records found.")
        continue

    q1 = crop_df["yield"].quantile(0.25)
    q3 = crop_df["yield"].quantile(0.75)
    iqr = q3 - q1

    upper_limit = q3 + (3 * iqr)

    extreme = crop_df[
        crop_df["yield"] > upper_limit
    ].sort_values("yield", ascending=False)

    print("\nTotal records:", len(crop_df))
    print("Q1:", round(q1, 4))
    print("Q3:", round(q3, 4))
    print("IQR:", round(iqr, 4))
    print("Extreme value threshold:", round(upper_limit, 4))
    print("Extreme records:", len(extreme))

    print("\n--- TOP 15 HIGHEST YIELD RECORDS ---")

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
        crop_df.sort_values(
            "yield",
            ascending=False
        )[columns].head(15).round(4).to_string(index=False)
    )

    print("\n--- EXTREME RECORDS BY YEAR ---")

    if not extreme.empty:
        print(
            extreme.groupby("year")["yield"]
            .agg(["count", "mean", "max"])
            .round(4)
            .to_string()
        )

print("\n======================================")
print(" EXTREME VALUE AUDIT COMPLETED")
print("======================================")
