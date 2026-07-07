"""
generate_dataset.py
--------------------
Generates a synthetic loan-applicant dataset for the Smart Lender project.
Columns mirror the classic loan-prediction schema used in the project brief:
Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome,
CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History,
Property_Area, Loan_Status.

Run this once to (re)create loan_data.csv:
    python generate_dataset.py
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 800

genders = np.random.choice(["Male", "Female"], size=N, p=[0.78, 0.22])
married = np.random.choice(["Yes", "No"], size=N, p=[0.65, 0.35])
dependents = np.random.choice(["0", "1", "2", "3+"], size=N, p=[0.55, 0.2, 0.15, 0.1])
education = np.random.choice(["Graduate", "Not Graduate"], size=N, p=[0.78, 0.22])
self_employed = np.random.choice(["Yes", "No"], size=N, p=[0.14, 0.86])
property_area = np.random.choice(["Urban", "Semiurban", "Rural"], size=N, p=[0.38, 0.38, 0.24])

applicant_income = np.random.gamma(shape=4.0, scale=1500, size=N).round(0) + 1500
coapplicant_income = np.where(
    married == "Yes",
    np.random.gamma(shape=2.0, scale=800, size=N).round(0),
    0,
)
loan_amount = (
    (applicant_income + coapplicant_income) / np.random.uniform(25, 45, size=N)
).round(0)
loan_term = np.random.choice([360, 180, 240, 300, 120], size=N, p=[0.75, 0.08, 0.07, 0.06, 0.04])
credit_history = np.random.choice([1.0, 0.0], size=N, p=[0.84, 0.16])

# --- Latent "approval score" drives Loan_Status so the data is learnable ---
score = (
    2.4 * credit_history
    + 0.00035 * applicant_income
    + 0.00035 * coapplicant_income
    - 0.0025 * loan_amount
    + 0.4 * (education == "Graduate")
    + 0.25 * (property_area == "Semiurban")
    - 0.3 * (self_employed == "Yes")
    - 0.15 * (dependents == "3+")
    + np.random.normal(0, 0.9, size=N)
)
loan_status = np.where(score > 3.15, "Y", "N")

df = pd.DataFrame(
    {
        "Loan_ID": [f"LP{100000 + i}" for i in range(N)],
        "Gender": genders,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income.astype(int),
        "CoapplicantIncome": coapplicant_income.astype(int),
        "LoanAmount": loan_amount.astype(int),
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area,
        "Loan_Status": loan_status,
    }
)

# Sprinkle a few realistic missing values (as in real-world loan datasets)
for col in ["Gender", "Married", "Dependents", "Self_Employed", "LoanAmount", "Loan_Amount_Term", "Credit_History"]:
    mask = np.random.choice([True, False], size=N, p=[0.03, 0.97])
    df.loc[mask, col] = np.nan

df.to_csv("loan_data.csv", index=False)
print(f"Saved loan_data.csv with {len(df)} rows.")
print(df["Loan_Status"].value_counts())
