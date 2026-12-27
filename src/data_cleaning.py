
import pandas as pd
from pathlib import Path

# Project folder location
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset paths
INPUT_FILE = BASE_DIR / "dataset" / "expenses.csv"
OUTPUT_FILE = BASE_DIR / "outputs" / "cleaned_expenses.csv"

print("=" * 50)
print("SMART EXPENSE ANALYZER - DATA CLEANING")
print("=" * 50)

# 1. Load dataset
df = pd.read_csv(INPUT_FILE)

print("\n1. ORIGINAL DATASET")
print("Total records:", len(df))
print("Total columns:", len(df.columns))

# 2. Display initial information
print("\n2. DATASET INFORMATION")
print(df.info())

print("\n3. FIRST FIVE RECORDS")
print(df.head())

# 3. Check missing values
print("\n4. MISSING VALUES")
print(df.isnull().sum())

# 4. Check duplicate records
print("\n5. DUPLICATE RECORDS")
print("Duplicates:", df.duplicated().sum())

# 5. Remove duplicate transactions
df = df.drop_duplicates(subset="transaction_id", keep="first")

# 6. Convert date column
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# 7. Convert amount column
df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

# 8. Clean text columns
for column in ["description", "payment_method", "category"]:
    df[column] = df[column].fillna("").astype(str).str.strip()

# 9. Remove invalid records
df = df.dropna(subset=["date", "amount"])

df = df[
    (df["amount"] > 0) &
    (df["description"] != "") &
    (df["payment_method"] != "") &
    (df["category"] != "")
].copy()

# 10. Sort transactions by date
df = df.sort_values("date").reset_index(drop=True)

# 11. Save cleaned dataset
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

# 12. Display final results
print("\n6. CLEANING COMPLETED")
print("Original records:", 500)
print("Cleaned records:", len(df))
print("Removed records:", 500 - len(df))

print("\n7. CLEANED DATASET")
print(df.head())

print("\n8. FINAL DATA QUALITY CHECK")
print("Missing values:\n", df.isnull().sum())
print("Duplicate transaction IDs:", df["transaction_id"].duplicated().sum())

print("\nCleaned dataset saved successfully!")
print("Location:", OUTPUT_FILE)
