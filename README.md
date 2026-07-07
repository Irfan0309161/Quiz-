# Smart Lender — Loan Approval Prediction

## Overview

Smart Lender is a Machine Learning project that predicts whether a loan
applicant is likely to be **approved** or **rejected**, using applicant
details such as income, employment status, credit history, and property
area.

The project is built using Python, Scikit-learn, XGBoost, and Flask,
allowing bank credit officers and financial analysts to enter applicant
details through a web interface and receive an instant approval
prediction.

---

## Features

- Data preprocessing and cleaning (missing-value handling, label encoding)
- Data visualization using Matplotlib and Seaborn (correlation heatmap,
  class distribution, confusion matrix)
- Four classification models trained and compared: Decision Tree, Random
  Forest, KNN, and XGBoost
- Best-performing model (XGBoost) automatically selected and saved
- Flask-based web application for real-time prediction
- Simple, ledger-styled user interface

---

## Technologies Used

- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Flask
- HTML / CSS

---

## Project Structure

```
SmartLender_Project/
│
├── Dataset/
│   ├── generate_dataset.py
│   └── loan_data.csv
│
├── Training/
│   └── Smart_Lender_Training.py
│
├── Flask/
│   ├── app.py
│   ├── loan_model.pkl
│   ├── scaler.pkl
│   ├── encoders.pkl
│   ├── target_encoder.pkl
│   ├── feature_order.pkl
│   ├── templates/
│   │   ├── index.html
│   │   └── result.html
│   └── static/
│       └── style.css
│
├── screenshots/
│   ├── heatmap.png
│   ├── loan_status_distribution.png
│   └── confusion_matrix.png
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Dataset

The dataset schema mirrors the classic bank loan-applicant dataset used in
credit-risk modelling. It includes:

- Gender, Married, Dependents, Education, Self_Employed
- ApplicantIncome, CoapplicantIncome
- LoanAmount, Loan_Amount_Term
- Credit_History
- Property_Area
- Loan_Status (target)

A synthetic generator (`Dataset/generate_dataset.py`) is included so the
dataset can be regenerated or replaced with a real bank dataset that
follows the same column schema.

---

## Machine Learning Models

Four classifiers are trained and compared on the same train/test split:

| Model          | Train Accuracy | Test Accuracy |
|----------------|---------------:|--------------:|
| Decision Tree  | ~93%           | ~85%          |
| Random Forest  | ~96%           | ~89%          |
| KNN            | ~90%           | ~89%          |
| **XGBoost**    | **~94–99%**    | **~81–88%**   |

The best-performing model (**XGBoost**) is saved along with the fitted
`StandardScaler`, `LabelEncoder`s, and feature order, and is loaded by the
Flask app for real-time inference.

---

## How to Run

1. Clone or unzip the project.
2. Install the required packages.

```
pip install -r requirements.txt
```

3. (Optional) Regenerate the dataset.

```
cd Dataset
python generate_dataset.py
```

4. (Optional) Retrain the models — this overwrites the saved model files
   in `Flask/`.

```
cd Training
python Smart_Lender_Training.py
```

5. Run the Flask application.

```
cd Flask
python app.py
```

6. Open your browser and visit:

```
http://127.0.0.1:5000
```

---

## Usage Scenarios

- **Fast-track approval** — a salaried applicant with good credit history
  and stable income receives a high-confidence approval prediction.
- **High-risk detection** — a self-employed applicant with irregular
  income and no credit history is flagged as high-risk for further
  document verification.
- **Batch-style evaluation** — analysts can rely on the trained model
  during high-volume periods to speed up initial screening while keeping
  results consistent.

---

## Deployment Note

The Flask app is structured to be portable to any standard Python hosting
environment (e.g. IBM Cloud, Render, Heroku-style buildpacks) — the model
artifacts are loaded from disk at startup, and the app only needs the
packages listed in `requirements.txt`.

---

## Acknowledgement

This project follows the Smart Lender specification: classification
models (Decision Tree, Random Forest, KNN, XGBoost) trained on applicant
data, with the best-performing model deployed behind a Flask web
interface for real-time loan-approval prediction.
