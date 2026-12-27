
import unittest
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class TestExpenseAnalyzer(unittest.TestCase):

    def test_cleaned_dataset_exists(self):
        file = BASE_DIR / "outputs" / "cleaned_expenses.csv"
        self.assertTrue(file.exists())

    def test_dataset_has_no_missing_values(self):
        file = BASE_DIR / "outputs" / "cleaned_expenses.csv"
        df = pd.read_csv(file)
        self.assertEqual(df.isnull().sum().sum(), 0)

    def test_dataset_has_required_columns(self):
        file = BASE_DIR / "outputs" / "cleaned_expenses.csv"
        df = pd.read_csv(file)

        required = [
            "transaction_id", "date", "description",
            "amount", "payment_method", "category"
        ]

        for column in required:
            self.assertIn(column, df.columns)

    def test_expense_amounts_are_positive(self):
        file = BASE_DIR / "outputs" / "cleaned_expenses.csv"
        df = pd.read_csv(file)
        self.assertTrue((df["amount"] > 0).all())

    def test_ml_model_exists(self):
        file = BASE_DIR / "models" / "expense_classifier.pkl"
        self.assertTrue(file.exists())

    def test_ml_model_prediction(self):
        file = BASE_DIR / "models" / "expense_classifier.pkl"
        model = joblib.load(file)

        prediction = model.predict(["restaurant dinner"])
        self.assertEqual(len(prediction), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
