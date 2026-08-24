"""
Customer Churn Data Exploration & Prediction Analysis
Reproducible end-to-end source code.

Run:
    python churn_analysis.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report,
    ConfusionMatrixDisplay, RocCurveDisplay
)

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
FIG = BASE / "visualizations"
MODEL = BASE / "model"
REPORT = BASE / "reports"

for folder in [DATA, FIG, MODEL, REPORT]:
    folder.mkdir(exist_ok=True)

raw = pd.read_csv(DATA / "customer_churn_raw.csv")

# Cleaning
df = raw.drop_duplicates().copy()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
df["PaymentMethod"] = df["PaymentMethod"].fillna(df["PaymentMethod"].mode()[0])
df["TechSupport"] = df["TechSupport"].fillna("Unknown")
df["ChurnFlag"] = df["Churn"].map({"No": 0, "Yes": 1})
df.to_csv(DATA / "customer_churn_cleaned.csv", index=False)

# EDA charts
df["Churn"].value_counts().reindex(["No","Yes"]).plot(kind="bar", title="Customer Churn Distribution")
plt.xlabel("Churn"); plt.ylabel("Customers"); plt.tight_layout()
plt.savefig(FIG / "01_churn_distribution.png", dpi=160); plt.close()

(df.groupby("Contract")["ChurnFlag"].mean()*100).sort_values(ascending=False).plot(
    kind="bar", title="Churn Rate by Contract Type"
)
plt.ylabel("Churn Rate (%)"); plt.tight_layout()
plt.savefig(FIG / "02_churn_by_contract.png", dpi=160); plt.close()

(df.groupby("InternetService")["ChurnFlag"].mean()*100).sort_values(ascending=False).plot(
    kind="bar", title="Churn Rate by Internet Service"
)
plt.ylabel("Churn Rate (%)"); plt.tight_layout()
plt.savefig(FIG / "03_churn_by_internet_service.png", dpi=160); plt.close()

for label, group in df.groupby("Churn"):
    plt.hist(group["tenure"], bins=18, alpha=0.55, label=label)
plt.title("Tenure Distribution by Churn"); plt.xlabel("Tenure (months)")
plt.ylabel("Customers"); plt.legend(); plt.tight_layout()
plt.savefig(FIG / "04_tenure_by_churn.png", dpi=160); plt.close()

df.boxplot(column="MonthlyCharges", by="Churn")
plt.title("Monthly Charges by Churn"); plt.suptitle("")
plt.tight_layout(); plt.savefig(FIG / "05_monthly_charges_by_churn.png", dpi=160); plt.close()

(df.groupby("PaymentMethod")["ChurnFlag"].mean()*100).sort_values(ascending=False).plot(
    kind="bar", title="Churn Rate by Payment Method"
)
plt.ylabel("Churn Rate (%)"); plt.xticks(rotation=25, ha="right"); plt.tight_layout()
plt.savefig(FIG / "06_churn_by_payment_method.png", dpi=160); plt.close()

# Modeling
X = df.drop(columns=["customerID", "Churn", "ChurnFlag"])
y = df["ChurnFlag"]
num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
cat_cols = [c for c in X.columns if c not in num_cols]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
pipeline.fit(X_train, y_train)
pred = pipeline.predict(X_test)
proba = pipeline.predict_proba(X_test)[:, 1]

joblib.dump(pipeline, MODEL / "churn_logistic_regression.joblib")

print("Accuracy :", round(accuracy_score(y_test, pred), 3))
print("Precision:", round(precision_score(y_test, pred), 3))
print("Recall   :", round(recall_score(y_test, pred), 3))
print("F1       :", round(f1_score(y_test, pred), 3))
print("ROC-AUC  :", round(roc_auc_score(y_test, proba), 3))
print(classification_report(y_test, pred))

ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["No Churn","Churn"])
plt.title("Confusion Matrix"); plt.tight_layout()
plt.savefig(FIG / "07_confusion_matrix.png", dpi=160); plt.close()

RocCurveDisplay.from_predictions(y_test, proba)
plt.title("ROC Curve"); plt.tight_layout()
plt.savefig(FIG / "08_roc_curve.png", dpi=160); plt.close()

feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
coefs = pipeline.named_steps["model"].coef_[0]
imp = pd.DataFrame({"feature": feature_names, "coefficient": coefs})
imp["abs_coefficient"] = imp["coefficient"].abs()
top = imp.sort_values("abs_coefficient", ascending=False).head(15)
top.to_csv(REPORT / "important_features.csv", index=False)
