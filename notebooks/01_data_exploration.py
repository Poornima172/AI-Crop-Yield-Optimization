
"""
AgriVision AI
Exploratory Data Analysis
Indian Agricultural Crop Yield Dataset
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. LOAD DATASET
# ==========================================

DATA_PATH = os.path.join(
    "dataset", "crop_yield", "agridata.csv"
)

OUTPUT_DIR = os.path.join(
    "notebooks", "outputs"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n====================================")
print(" AGRIVISION AI - DATA ANALYSIS")
print("====================================")

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")
print("Total records:", df.shape[0])
print("Total columns:", df.shape[1])


# ==========================================
# 2. DATASET INFORMATION
# ==========================================

print("\n--- DATASET INFORMATION ---")

print(df.info())

print("\n--- FIRST 5 RECORDS ---")

print(df.head())

print("\n--- STATISTICAL SUMMARY ---")

print(df.describe(include="all"))


# ==========================================
# 3. MISSING VALUES ANALYSIS
# ==========================================

print("\n--- MISSING VALUES ---")

missing_values = df.isnull().sum()

print(missing_values)

missing_values.to_csv(
    os.path.join(OUTPUT_DIR, "missing_values.csv")
)


# ==========================================
# 4. DUPLICATE RECORDS
# ==========================================

print("\n--- DUPLICATE RECORDS ---")

duplicates = df.duplicated().sum()

print("Duplicate rows:", duplicates)


# ==========================================
# 5. UNIQUE AGRICULTURAL CATEGORIES
# ==========================================

print("\n--- UNIQUE VALUES ---")

for column in ["state", "district", "crop", "season"]:

    print(
        f"{column}: {df[column].nunique()} unique values"
    )

print("\nAvailable crops:")

print(sorted(df["crop"].dropna().unique()))


# ==========================================
# 6. NUMERICAL DATA VALIDATION
# ==========================================

print("\n--- NUMERICAL VALIDATION ---")

for column in ["area", "production", "yield"]:

    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

    print(f"\n{column.upper()}")

    print("Minimum:", df[column].min())
    print("Maximum:", df[column].max())
    print("Mean:", df[column].mean())

print("\nZero or negative area records:",
      (df["area"] <= 0).sum())

print("Zero or negative yield records:",
      (df["yield"] <= 0).sum())


# ==========================================
# 7. CROP DISTRIBUTION
# ==========================================

print("\n--- TOP 10 CROPS BY RECORD COUNT ---")

crop_counts = df["crop"].value_counts().head(10)

print(crop_counts)

plt.figure(figsize=(11, 6))

crop_counts.plot(kind="bar")

plt.title("Top 10 Crops in Agricultural Dataset")
plt.xlabel("Crop")
plt.ylabel("Number of Records")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "crop_distribution.png")
)

plt.close()


# ==========================================
# 8. YIELD DISTRIBUTION
# ==========================================

valid_yield = df["yield"].dropna()

plt.figure(figsize=(10, 6))

plt.hist(valid_yield, bins=50)

plt.title("Crop Yield Distribution")
plt.xlabel("Yield")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "yield_distribution.png")
)

plt.close()


# ==========================================
# 9. AVERAGE YIELD BY CROP
# ==========================================

crop_yield = (
    df.dropna(subset=["crop", "yield"])
    .groupby("crop")["yield"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

print("\n--- TOP 10 CROPS BY AVERAGE YIELD ---")

print(crop_yield)

plt.figure(figsize=(11, 6))

crop_yield.plot(kind="bar")

plt.title("Top 10 Crops by Average Historical Yield")
plt.xlabel("Crop")
plt.ylabel("Average Yield")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "average_yield_by_crop.png")
)

plt.close()


# ==========================================
# 10. SEASON DISTRIBUTION
# ==========================================

print("\n--- SEASON DISTRIBUTION ---")

print(df["season"].value_counts())


# ==========================================
# 11. SAVE ANALYSIS SUMMARY
# ==========================================

summary = {
    "total_records": len(df),
    "total_columns": len(df.columns),
    "duplicate_records": int(duplicates),
    "unique_states": int(df["state"].nunique()),
    "unique_districts": int(df["district"].nunique()),
    "unique_crops": int(df["crop"].nunique()),
    "unique_seasons": int(df["season"].nunique()),
    "missing_yield": int(df["yield"].isnull().sum()),
    "missing_area": int(df["area"].isnull().sum())
}

pd.Series(summary).to_csv(
    os.path.join(OUTPUT_DIR, "analysis_summary.csv"),
    header=["value"]
)

print("\n====================================")
print(" DATA ANALYSIS COMPLETED SUCCESSFULLY")
print("====================================")

print("\nGenerated files are saved in:")
print(OUTPUT_DIR)
