"""
app.py
------
Smart Lender Flask web application.
Loads the trained XGBoost model (plus scaler / label encoders) and serves
real-time loan-approval predictions through a simple web UI.
"""

import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load trained model + preprocessing artifacts
# ---------------------------------------------------------------------------
model = joblib.load(os.path.join(BASE_DIR, "loan_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
encoders = joblib.load(os.path.join(BASE_DIR, "encoders.pkl"))
target_encoder = joblib.load(os.path.join(BASE_DIR, "target_encoder.pkl"))
feature_order = joblib.load(os.path.join(BASE_DIR, "feature_order.pkl"))

CATEGORICAL_COLS = ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    form = request.form

    raw_input = {
        "Gender": form.get("Gender"),
        "Married": form.get("Married"),
        "Dependents": form.get("Dependents"),
        "Education": form.get("Education"),
        "Self_Employed": form.get("Self_Employed"),
        "ApplicantIncome": float(form.get("ApplicantIncome", 0)),
        "CoapplicantIncome": float(form.get("CoapplicantIncome", 0)),
        "LoanAmount": float(form.get("LoanAmount", 0)),
        "Loan_Amount_Term": float(form.get("Loan_Amount_Term", 360)),
        "Credit_History": float(form.get("Credit_History", 1)),
        "Property_Area": form.get("Property_Area"),
    }

    # Encode categorical fields using the encoders fitted during training
    encoded_input = dict(raw_input)
    for col in CATEGORICAL_COLS:
        le = encoders[col]
        value = raw_input[col]
        if value not in le.classes_:
            value = le.classes_[0]  # graceful fallback for unseen categories
        encoded_input[col] = le.transform([value])[0]

    # Build the feature vector in the exact column order used at training time
    features = pd.DataFrame([[encoded_input[col] for col in feature_order]], columns=feature_order)
    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0][prediction]
    result_label = target_encoder.inverse_transform([prediction])[0]

    result = {
        "status": "Approved" if result_label == "Y" else "Rejected",
        "confidence": round(float(probability) * 100, 1),
        "inputs": raw_input,
    }

    return render_template("result.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)
