# Customer Churn Data Exploration & Prediction Analysis

## Objective
Explore customer churn data, identify important patterns, and build a basic classification model to understand potential customer churn.

## Dataset
This project uses a **reproducible synthetic telecom-style customer churn dataset** created for educational analysis. It contains realistic customer demographics, services, contract details, billing information, and a churn target.

- Raw rows: 4,008
- Cleaned unique rows: 4,000
- Columns: 22
- Target: `Churn`

> The dataset is synthetic. Do not interpret the results as findings about a real company.

## Project Structure

```text
customer_churn_project/
├── data/
│   ├── customer_churn_raw.csv
│   └── customer_churn_cleaned.csv
├── notebook/
│   └── customer_churn_analysis.ipynb
├── visualizations/
│   ├── 01_churn_distribution.png
│   ├── 02_churn_by_contract.png
│   ├── 03_churn_by_internet_service.png
│   ├── 04_tenure_by_churn.png
│   ├── 05_monthly_charges_by_churn.png
│   ├── 06_churn_by_payment_method.png
│   ├── 07_confusion_matrix.png
│   ├── 08_roc_curve.png
│   └── 09_model_feature_importance.png
├── model/
│   └── churn_logistic_regression.joblib
├── reports/
│   ├── important_features.csv
│   ├── model_evaluation_report.md
│   └── findings_summary.md
├── churn_analysis.py
├── requirements.txt
└── README.md
```

## Workflow
1. Load and inspect the dataset.
2. Remove duplicate records.
3. Convert numeric fields and handle missing values.
4. Perform churn-focused exploratory data analysis.
5. Visualize important customer and billing patterns.
6. Encode categorical variables and scale numeric variables.
7. Split data into training and test sets using stratification.
8. Train a balanced Logistic Regression classifier.
9. Evaluate accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and ROC curve.
10. Interpret model coefficients to identify important churn-related features.

## Model Results

| Metric | Score |
|---|---:|
| Accuracy | 0.732 |
| Precision | 0.505 |
| Recall | 0.783 |
| F1 Score | 0.614 |
| ROC-AUC | 0.813 |

## Key Findings
- Month-to-month contracts are associated with substantially higher churn.
- Fiber optic users show elevated churn risk.
- Electronic check is a higher-risk payment method.
- Lower tenure is associated with churn.
- Lack of tech support and online security increases predicted churn likelihood.
- The baseline model provides a useful, interpretable churn-risk benchmark.

## How to Run

```bash
pip install -r requirements.txt
python churn_analysis.py
```

Or open:

```text
notebook/customer_churn_analysis.ipynb
```

## Tools Used
- Python
- pandas
- NumPy
- Matplotlib
- scikit-learn
- Joblib
- Jupyter Notebook

## GitHub Upload
Create a new GitHub repository named, for example:

`customer-churn-data-exploration-prediction`

Upload the contents of this folder to the repository root.
