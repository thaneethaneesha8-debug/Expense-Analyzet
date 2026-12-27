
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "outputs" / "cleaned_expenses.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Sample monthly budget (for project demonstration)
MONTHLY_BUDGET = 10000

# Load cleaned dataset
df = pd.read_csv(DATA_FILE)

df["date"] = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.to_period("M").astype(str)

# Calculate monthly expenses
monthly_expenses = (
    df.groupby("month")["amount"]
    .sum()
    .reset_index()
)

monthly_expenses.rename(
    columns={"amount": "total_expenses"},
    inplace=True
)

# Compare with budget
monthly_expenses["budget"] = MONTHLY_BUDGET

monthly_expenses["remaining_budget"] = (
    monthly_expenses["budget"]
    - monthly_expenses["total_expenses"]
)

monthly_expenses["status"] = monthly_expenses[
    "total_expenses"
].apply(
    lambda amount: "Over Budget"
    if amount > MONTHLY_BUDGET
    else "Within Budget"
)

# Display results
print("\nMONTHLY BUDGET ANALYSIS")
print("=" * 50)

print(monthly_expenses.to_string(index=False))

print("\nOVERALL SUMMARY")
print("=" * 50)

print("Total expenses:", round(df["amount"].sum(), 2))
print("Average monthly expenses:",
      round(monthly_expenses["total_expenses"].mean(), 2))
print("Months over budget:",
      (monthly_expenses["status"] == "Over Budget").sum())
print("Months within budget:",
      (monthly_expenses["status"] == "Within Budget").sum())

# Save report
output_file = OUTPUT_DIR / "monthly_budget_analysis.csv"
monthly_expenses.to_csv(output_file, index=False)

print("\nBudget report saved:", output_file)
print("\nBUDGET ANALYSIS COMPLETED SUCCESSFULLY!")
