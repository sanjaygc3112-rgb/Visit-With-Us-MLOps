import os
import sys
import pandas as pd

# --------------------------------------------------
# Dataset Path
# --------------------------------------------------
DATA_PATH = os.path.join("data", "tourism.csv")

# --------------------------------------------------
# Expected Columns
# --------------------------------------------------
EXPECTED_COLUMNS = [
    "CustomerID",
    "ProdTaken",
    "Age",
    "TypeofContact",
    "CityTier",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome",
    "PitchSatisfactionScore",
    "ProductPitched",
    "NumberOfFollowups",
    "DurationOfPitch"
]

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
try:
    df = pd.read_csv(DATA_PATH)
    print("Dataset loaded successfully.\n")
except FileNotFoundError:
    print(f"Dataset not found at: {DATA_PATH}")
    sys.exit(1)

# --------------------------------------------------
# Validate Columns
# --------------------------------------------------
print("=" * 60)
print("DATASET VALIDATION")
print("=" * 60)

missing_columns = [col for col in EXPECTED_COLUMNS if col not in df.columns]
extra_columns = [col for col in df.columns if col not in EXPECTED_COLUMNS]

if not missing_columns:
    print("All expected columns are present.")
else:
    print("Missing Columns:")
    for col in missing_columns:
        print(f" - {col}")

if extra_columns:
    print("\nExtra Columns:")
    for col in extra_columns:
        print(f" - {col}")

# --------------------------------------------------
# Dataset Summary
# --------------------------------------------------
print("\n" + "=" * 60)
print("DATASET SUMMARY")
print("=" * 60)

print(f"Number of Rows    : {df.shape[0]}")
print(f"Number of Columns : {df.shape[1]}")

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nData Types:")
print(df.dtypes)

print("\nFirst Five Records:")
print(df.head())

print("\nStatistical Summary:")
print(df.describe(include="all"))

print("\nDataset validation completed successfully.")