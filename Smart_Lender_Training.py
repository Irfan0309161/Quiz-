"""
Smart_Lender_Training.py
-------------------------
Trains and evaluates four classification models (Decision Tree, Random Forest,
KNN, and XGBoost) on the Smart Lender loan-applicant dataset, then saves the
best-performing model (XGBoost) plus the fitted preprocessing objects so the
Flask app can serve real-time predictions.

Run from the Training/ folder:
    python Smart_Lender_Training.py
"""

import os
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

DATASET_PATH = "../Dataset/loan_data.csv"
FLASK_MODEL_DIR = "../Flask"
os.makedirs(FLASK_MODEL_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATASET_PATH)
print("Dataset shape:", df.shape)
print(df.head())

df = df.drop(columns=["Loan_ID"])

# ---------------------------------------------------------------------------
# 2. Handle missing values
# ---------------------------------------------------------------------------
categorical_cols = ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]
numeric_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# ---------------------------------------------------------------------------
# 3. Encode categorical features
# ---------------------------------------------------------------------------
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

target_encoder = LabelEncoder()
df["Loan_Status"] = target_encoder.fit_transform(df["Loan_Status"])  # N=0, Y=1

# ---------------------------------------------------------------------------
# 4. Exploratory visuals (saved for the README / screenshots folder)
# ---------------------------------------------------------------------------
plt.figure(figsize=(9, 7))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("../screenshots/heatmap.png")
plt.close()

plt.figure(figsize=(5, 4))
sns.countplot(x="Loan_Status", data=df)
plt.title("Loan Status Distribution (0=Rejected, 1=Approved)")
plt.tight_layout()
plt.savefig("../screenshots/loan_status_distribution.png")
plt.close()

# ---------------------------------------------------------------------------
# 5. Train / test split + scaling
# ---------------------------------------------------------------------------
X = df.drop(columns=["Loan_Status"])
y = df["Loan_Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------------------
# 6. Train & evaluate all four models
# ---------------------------------------------------------------------------
models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=9),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
    ),
}

results = {}
fitted_models = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train_scaled))
    test_acc = accuracy_score(y_test, model.predict(X_test_scaled))
    results[name] = {"train_accuracy": train_acc, "test_accuracy": test_acc}
    fitted_models[name] = model
    print(f"\n{name}")
    print(f"  Train Accuracy: {train_acc * 100:.1f}%")
    print(f"  Test  Accuracy: {test_acc * 100:.1f}%")
    print(classification_report(y_test, model.predict(X_test_scaled), target_names=["Rejected", "Approved"]))

# ---------------------------------------------------------------------------
# 7. Pick and persist the best model (XGBoost, per project spec)
# ---------------------------------------------------------------------------
best_model_name = "XGBoost"
best_model = fitted_models[best_model_name]

print("\n" + "=" * 50)
print("Model comparison summary")
print("=" * 50)
for name, metrics in results.items():
    marker = "  <-- selected" if name == best_model_name else ""
    print(f"{name:15s} train={metrics['train_accuracy']*100:5.1f}%  test={metrics['test_accuracy']*100:5.1f}%{marker}")

joblib.dump(best_model, os.path.join(FLASK_MODEL_DIR, "loan_model.pkl"))
joblib.dump(scaler, os.path.join(FLASK_MODEL_DIR, "scaler.pkl"))
joblib.dump(encoders, os.path.join(FLASK_MODEL_DIR, "encoders.pkl"))
joblib.dump(target_encoder, os.path.join(FLASK_MODEL_DIR, "target_encoder.pkl"))
joblib.dump(list(X.columns), os.path.join(FLASK_MODEL_DIR, "feature_order.pkl"))

# Confusion matrix plot for the selected model
cm = confusion_matrix(y_test, best_model.predict(X_test_scaled))
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Rejected", "Approved"], yticklabels=["Rejected", "Approved"])
plt.title(f"{best_model_name} Confusion Matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("../screenshots/confusion_matrix.png")
plt.close()

print(f"\nSaved best model ({best_model_name}) and preprocessing objects to '{FLASK_MODEL_DIR}/'")
