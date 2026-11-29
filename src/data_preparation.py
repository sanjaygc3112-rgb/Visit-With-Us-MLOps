import os
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

DATA_PATH = os.path.join("data", "tourism.csv")

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("DATA PREPARATION")
print("=" * 60)

print(f"Original Dataset Shape : {df.shape}")
# Remove unwanted columns created during CSV export
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

# ---------------------------------------------------
# Remove Duplicate Rows
# ---------------------------------------------------

duplicates = df.duplicated().sum()

print(f"\nDuplicate Rows Found : {duplicates}")

df = df.drop_duplicates()

# ---------------------------------------------------
# Remove Unnecessary Columns
# ---------------------------------------------------

columns_to_remove = ["CustomerID"]

for col in columns_to_remove:
    if col in df.columns:
        df = df.drop(columns=col)
        print(f"Removed Column : {col}")

# ---------------------------------------------------
# Handle Missing Values
# ---------------------------------------------------

numeric_columns = df.select_dtypes(include=["number"]).columns

categorical_columns = df.select_dtypes(exclude=["number"]).columns

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

for col in categorical_columns:
    df[col] = df[col].fillna(df[col].mode()[0])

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