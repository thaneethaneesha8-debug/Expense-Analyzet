
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Input and output paths
INPUT_FILE = BASE_DIR / "outputs" / "cleaned_expenses.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

print("=" * 55)
print("SMART EXPENSE ANALYZER - EXPLORATORY DATA ANALYSIS")
print("=" * 55)

# 1. Load cleaned dataset
df = pd.read_csv(INPUT_FILE)
df["date"] = pd.to_datetime(df["date"])

# 2. Basic dataset information
print("\n1. DATASET OVERVIEW")
print("Total transactions:", len(df))
print("Total columns:", len(df.columns))
print("Date range:", df["date"].min().date(),
      "to", df["date"].max().date())

# 3. Overall expense statistics
total_expense = df["amount"].sum()
average_expense = df["amount"].mean()
maximum_expense = df["amount"].max()
minimum_expense = df["amount"].min()
median_expense = df["amount"].median()

print("\n2. OVERALL EXPENSE STATISTICS")
print(f"Total expenditure: Rs. {total_expense:,.2f}")
print(f"Average transaction: Rs. {average_expense:,.2f}")
print(f"Maximum transaction: Rs. {maximum_expense:,.2f}")
print(f"Minimum transaction: Rs. {minimum_expense:,.2f}")
print(f"Median transaction: Rs. {median_expense:,.2f}")

# 4. Category-wise analysis
category_analysis = (
    df.groupby("category")["amount"]
    .agg(["sum", "mean", "count"])
    .sort_values("sum", ascending=False)
)

category_analysis.columns = [
    "total_amount", "average_amount", "transaction_count"
]

category_analysis["percentage"] = (
    category_analysis["total_amount"] / total_expense * 100
)

print("\n3. CATEGORY-WISE EXPENSE ANALYSIS")
print(category_analysis.round(2))

# 5. Monthly expense analysis
df["month"] = df["date"].dt.to_period("M").astype(str)

monthly_analysis = (
    df.groupby("month")["amount"]
    .agg(["sum", "mean", "count"])
    .sort_index()
)

monthly_analysis.columns = [
    "total_amount", "average_amount", "transaction_count"
]

print("\n4. MONTHLY EXPENSE ANALYSIS")
print(monthly_analysis.round(2).to_string())

# 6. Payment method analysis
payment_analysis = (
    df.groupby("payment_method")["amount"]
    .agg(["sum", "count"])
    .sort_values("sum", ascending=False)
)

payment_analysis.columns = [
    "total_amount", "transaction_count"
]

print("\n5. PAYMENT METHOD ANALYSIS")
print(payment_analysis.round(2))

# 7. Highest and lowest transactions
highest_transaction = df.loc[df["amount"].idxmax()]
lowest_transaction = df.loc[df["amount"].idxmin()]

print("\n6. HIGHEST TRANSACTION")
print(highest_transaction[
    ["date", "description", "amount", "category"]
].to_string())

print("\n7. LOWEST TRANSACTION")
print(lowest_transaction[
    ["date", "description", "amount", "category"]
].to_string())

# 8. Most frequent category
frequent_category = df["category"].value_counts()

print("\n8. MOST FREQUENT EXPENSE CATEGORIES")
print(frequent_category)

# 9. Statistical summary
print("\n9. STATISTICAL SUMMARY")
print(df["amount"].describe().round(2))

# 10. Save analysis results
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

category_analysis.to_csv(
    OUTPUT_DIR / "category_analysis.csv"
)

monthly_analysis.to_csv(
    OUTPUT_DIR / "monthly_analysis.csv"
)

payment_analysis.to_csv(
    OUTPUT_DIR / "payment_analysis.csv"
)

frequent_category.to_csv(
    OUTPUT_DIR / "category_frequency.csv",
    header=["transaction_count"]
)

print("\n" + "=" * 55)
print("EXPLORATORY DATA ANALYSIS COMPLETED!")
print("=" * 55)

print("\nAnalysis reports saved in:", OUTPUT_DIR)
