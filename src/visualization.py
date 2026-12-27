
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "outputs" / "cleaned_expenses.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_FILE)
df["date"] = pd.to_datetime(df["date"])

sns.set_theme(style="whitegrid")

# 1. Total spending by category
category_data = df.groupby("category")["amount"].sum().sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=category_data.index, y=category_data.values)
plt.title("Total Expenses by Category")
plt.xlabel("Category")
plt.ylabel("Total Amount")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "category_expenses.png")
plt.close()

# 2. Monthly spending trend
df["month"] = df["date"].dt.to_period("M").astype(str)
monthly_data = df.groupby("month")["amount"].sum()

plt.figure(figsize=(12, 6))
plt.plot(monthly_data.index, monthly_data.values, marker="o")
plt.title("Monthly Expense Trend")
plt.xlabel("Month")
plt.ylabel("Total Amount")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "monthly_expenses.png")
plt.close()

# 3. Payment method distribution
payment_data = df["payment_method"].value_counts()

plt.figure(figsize=(8, 8))
plt.pie(
    payment_data.values,
    labels=payment_data.index,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Payment Method Distribution")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "payment_methods.png")
plt.close()

# 4. Expense amount distribution
plt.figure(figsize=(10, 6))
sns.histplot(df["amount"], bins=25, kde=True)
plt.title("Expense Amount Distribution")
plt.xlabel("Amount")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "expense_distribution.png")
plt.close()

# 5. Category-wise expense boxplot
plt.figure(figsize=(11, 6))
sns.boxplot(data=df, x="category", y="amount")
plt.title("Expense Distribution by Category")
plt.xlabel("Category")
plt.ylabel("Amount")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "category_boxplot.png")
plt.close()

print("\nDATA VISUALIZATION COMPLETED!")
print("\nGenerated charts:")
for file in OUTPUT_DIR.glob("*.png"):
    print(file.name)
