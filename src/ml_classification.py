
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "outputs" / "cleaned_expenses.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("SMART EXPENSE ANALYZER - MACHINE LEARNING")
print("=" * 60)

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_FILE)

X = df["description"].astype(str).str.lower().str.strip()
y = df["category"].astype(str).str.strip()

print("\n1. DATASET INFORMATION")
print("Total transactions:", len(df))
print("Unique descriptions:", X.nunique())
print("Total categories:", y.nunique())

print("\nAvailable categories:")
print(sorted(y.unique()))

# ==========================================
# 3. TRAIN AND TEST SPLITTING
# ==========================================

splitter = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=X)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

print("\n2. TRAINING DATA")
print("Training records:", len(X_train))
print(y_train.value_counts().sort_index())

print("\n3. TESTING DATA")
print("Testing records:", len(X_test))
print(y_test.value_counts().sort_index())

# ==========================================
# 4. BUILD MACHINE LEARNING PIPELINE
# ==========================================

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=2.0,
            random_state=42
        )
    )
])

# ==========================================
# 5. TRAIN MODEL
# ==========================================

print("\n4. TRAINING MACHINE LEARNING MODEL...")

model.fit(X_train, y_train)

print("Training completed successfully!")

# ==========================================
# 6. PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# 7. MODEL EVALUATION
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n5. MODEL PERFORMANCE")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\n6. CLASSIFICATION REPORT")

report_text = classification_report(
    y_test,
    y_pred,
    labels=model.classes_,
    zero_division=0
)

print(report_text)

# ==========================================
# 8. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

cm_df = pd.DataFrame(
    cm,
    index=model.classes_,
    columns=model.classes_
)

cm_df.to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)

# ==========================================
# 9. SAVE TEST PREDICTIONS
# ==========================================

prediction_results = pd.DataFrame({
    "description": X_test.values,
    "actual_category": y_test.values,
    "predicted_category": y_pred
})

prediction_results.to_csv(
    OUTPUT_DIR / "ml_test_predictions.csv",
    index=False
)

# ==========================================
# 10. SAVE CLASSIFICATION REPORT
# ==========================================

report_dict = classification_report(
    y_test,
    y_pred,
    labels=model.classes_,
    zero_division=0,
    output_dict=True
)

report_df = pd.DataFrame(report_dict).transpose()

report_df.to_csv(
    OUTPUT_DIR / "classification_report.csv"
)

# ==========================================
# 11. SAVE TRAINED MODEL
# ==========================================

MODEL_FILE = MODEL_DIR / "expense_classifier.pkl"

joblib.dump(model, MODEL_FILE)

# ==========================================
# 12. TEST NEW EXPENSE DESCRIPTIONS
# ==========================================

print("\n7. SAMPLE NEW PREDICTIONS")

new_expenses = [
    "restaurant dinner",
    "bus travel",
    "programming book",
    "electricity payment",
    "movie ticket",
    "doctor consultation",
    "online clothes shopping",
    "petrol refill"
]

new_predictions = model.predict(new_expenses)

for description, category in zip(
    new_expenses,
    new_predictions
):
    print(f"{description:30} -> {category}")

# ==========================================
# 13. SAVE MODEL SUMMARY
# ==========================================

summary = {
    "total_transactions": len(df),
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "number_of_categories": y.nunique(),
    "accuracy": accuracy
}

pd.DataFrame([summary]).to_csv(
    OUTPUT_DIR / "model_summary.csv",
    index=False
)

# ==========================================
# 14. FINAL OUTPUT
# ==========================================

print("\n8. GENERATED FILES")

print("Trained model:", MODEL_FILE)
print("Confusion matrix: outputs/confusion_matrix.csv")
print("Test predictions: outputs/ml_test_predictions.csv")
print("Classification report: outputs/classification_report.csv")
print("Model summary: outputs/model_summary.csv")

print("\n" + "=" * 60)
print("MACHINE LEARNING COMPLETED SUCCESSFULLY!")
print("=" * 60)
