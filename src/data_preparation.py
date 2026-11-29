import os
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

DATA_PATH = r'E:\Desktop\Visit-With-Us-MLOps\data\tourism.csv'

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("DATA PREPARATION")
print("=" * 60)

print(f"Original Dataset Shape : {df.shape}")
# Remove unwanted columns created during CSV export
df.drop(
    columns=["Unnamed: 0"],
    errors="ignore",
    inplace=True
)

# ---------------------------------------------------
# Remove Duplicate Rows
# ---------------------------------------------------

duplicates = df.duplicated().sum()

print(f"\nDuplicate Rows Found : {duplicates}")

df.drop_duplicates(inplace=True)

# ---------------------------------------------------
# Remove Unnecessary Columns
# ---------------------------------------------------

columns_to_remove = ["CustomerID"]

for col in columns_to_remove:
    if col in df.columns:
        df.drop(columns=col, inplace=True)
        print(f"Removed Column : {col}")

# ---------------------------------------------------
# Handle Missing Values
# ---------------------------------------------------

numeric_columns = df.select_dtypes(include=["int64", "float64"]).columns

categorical_columns = df.select_dtypes(include=["object"]).columns

for col in numeric_columns:
    df[col].fillna(df[col].median(), inplace=True)

for col in categorical_columns:
    df[col].fillna(df[col].mode()[0], inplace=True)

print("\nMissing Values After Cleaning")

print(df.isnull().sum())

# ---------------------------------------------------
# Split Dataset
# ---------------------------------------------------

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["ProdTaken"]
)

# ---------------------------------------------------
# Save Dataset
# ---------------------------------------------------

os.makedirs("processed_data", exist_ok=True)

train_df.to_csv("processed_data/train.csv", index=False)

test_df.to_csv("processed_data/test.csv", index=False)

print("\nTraining Dataset Saved")

print(train_df.shape)

print("\nTesting Dataset Saved")

print(test_df.shape)

print("\nData Preparation Completed Successfully")