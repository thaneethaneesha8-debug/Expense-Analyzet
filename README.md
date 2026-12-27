# Smart Expense Analyzer

### Python | Data Analytics | Machine Learning

## 1. Project Overview

Smart Expense Analyzer is a Python-based data analytics and machine learning project designed to analyze expense transactions, identify spending patterns, classify expenses into different categories, and compare monthly expenses with a sample budget.

The project uses data preprocessing, exploratory data analysis, machine learning, and visualization techniques to generate meaningful insights from expense data.

## 2. Objectives

- Clean and preprocess expense datasets.
- Analyze expense patterns using Exploratory Data Analysis.
- Classify expenses using Machine Learning.
- Visualize spending patterns through charts.
- Compare monthly expenses with a sample budget.
- Generate reports for better understanding of expense data.

## 3. Features

- Data cleaning and preprocessing
- Missing value and duplicate checking
- Category-wise expense analysis
- Monthly expense analysis
- Machine Learning expense classification
- Payment method visualization
- Expense distribution analysis
- Monthly budget comparison
- Automated testing

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| Joblib | Model saving and loading |

## 5. Expense Categories

The system classifies transactions into seven categories:

1. Food
2. Shopping
3. Transport
4. Education
5. Healthcare
6. Entertainment
7. Bills

## 6. Machine Learning Algorithm

The project uses:

- **TF-IDF Vectorizer:** Converts transaction descriptions into numerical text features.
- **Logistic Regression:** Predicts the expense category based on transaction descriptions.

The trained model is saved as `expense_classifier.pkl`.

The model uses a small synthetic dataset and is intended for educational demonstration. Its predictions may require improvement with more diverse training data.

## 7. Data Visualizations

The project generates five visualizations:

1. Category-wise Expense Bar Chart
2. Monthly Expense Trend
3. Payment Method Pie Chart
4. Expense Amount Distribution Histogram
5. Category-wise Expense Boxplot

All charts are saved in the `outputs` folder.

## 8. Budget Analysis

The budget analysis module:

- Calculates monthly expenses.
- Compares expenses against a sample monthly budget of ₹10,000.
- Identifies months over budget.
- Calculates remaining budget.
- Generates a monthly budget report.

Output file: `monthly_budget_analysis.csv`

## 9. Project Structure

```text
Smart-Expense-Analyzer/
│
├── dataset/
│   └── expenses.csv
│
├── models/
│   └── expense_classifier.pkl
│
├── outputs/
│   ├── cleaned_expenses.csv
│   ├── category_analysis.csv
│   ├── monthly_analysis.csv
│   ├── payment_analysis.csv
│   ├── category_frequency.csv
│   ├── confusion_matrix.csv
│   ├── ml_test_predictions.csv
│   ├── classification_report.csv
│   ├── model_summary.csv
│   ├── category_expenses.png
│   ├── monthly_expenses.png
│   ├── payment_methods.png
│   ├── expense_distribution.png
│   ├── category_boxplot.png
│   └── monthly_budget_analysis.csv
│
├── src/
│   ├── data_cleaning.py
│   ├── eda_analysis.py
│   ├── ml_classification.py
│   ├── visualization.py
│   └── budget_analysis.py
│
├── tests/
│   └── test_project.py
│
├── README.md
└── requirements.txt
```

## 10. Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project folder:

```bash
cd Smart-Expense-Analyzer
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## 11. Execution

Run the Python scripts in the following order:

```bash
python src/data_cleaning.py
python src/eda_analysis.py
python src/ml_classification.py
python src/visualization.py
python src/budget_analysis.py
```

## 12. Testing

The project uses Python's built-in `unittest` framework.

Run:

```bash
python -m unittest discover -s tests -v
```

**Testing Result:** All 6 automated tests passed successfully.

## 13. Dataset Information

The project uses a synthetic dataset containing 500 sample expense transactions.

Dataset columns:

- Transaction ID
- Date
- Description
- Amount
- Payment Method
- Category

The dataset is created for educational and demonstration purposes and does not contain real personal financial information.

## 14. Future Enhancements

- Improve classification performance using larger datasets.
- Develop an interactive expense dashboard.
- Add support for uploading custom datasets.
- Generate detailed expense reports.
- Explore additional machine learning algorithms.

## 15. Conclusion

Smart Expense Analyzer demonstrates how Python, data analytics, visualization, and machine learning can be combined to process expense transactions and identify spending patterns.

The project provides practical experience in data preprocessing, exploratory analysis, machine learning model development, visualization, budget analysis, and software testing.

---

**Project:** Smart Expense Analyzer  
**Domain:** Artificial Intelligence and Data Science  
**Programming Language:** Python  
**Purpose:** Academic and Educational Project