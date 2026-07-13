# Credit Risk Intelligence Platform

An end-to-end Machine Learning project for predicting loan default risk using the LendingClub loan dataset. The project follows a complete ML engineering workflow, including data preprocessing, feature engineering, model training, explainability using SHAP, and deployment through a FastAPI inference API.

---

## Project Overview

Financial institutions face significant losses due to loan defaults. This project predicts whether a loan applicant is likely to default using historical LendingClub loan data.

The project demonstrates a complete production-oriented machine learning pipeline rather than only model training.

---

## Features

- End-to-End Machine Learning Pipeline
- Data Cleaning and Preprocessing
- Feature Engineering
- Multiple Model Comparison
- LightGBM Final Model
- SHAP Explainability
- FastAPI Prediction API
- Health Check Endpoint
- Interactive Swagger Documentation

---

## Project Workflow

```
Raw Dataset
      │
      ▼
Data Understanding
      │
      ▼
Exploratory Data Analysis
      │
      ▼
Data Preprocessing
      │
      ▼
Feature Engineering
      │
      ▼
Model Training
      │
      ▼
Model Evaluation
      │
      ▼
SHAP Explainability
      │
      ▼
FastAPI Deployment
```

---

# Project Structure

```
credit-risk-intelligence-platform/

│
├── api/
│   └── main.py
│
├── config/
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│
├── docs/
│
├── images/
│
├── models/
│   ├── best_model.joblib
│   └── preprocessing_pipeline.joblib
│
├── notebooks/
│   ├── 00_create_working_dataset.ipynb
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   ├── 06_model_evaluation.ipynb
│   └── 07_explainable_ai.ipynb
│
├── reports/
│
├── src/
│
├── tests/
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

# Dataset

**Dataset:** LendingClub Loan Dataset

The dataset contains historical information about loan applications including:

- Loan Amount
- Interest Rate
- Employment Information
- Annual Income
- Debt-to-Income Ratio
- Credit History
- FICO Score
- Home Ownership
- Loan Purpose
- Loan Status

After preprocessing:

- Rows: **297,151**
- Features: **110**
- Missing Values: **0**

---

# Feature Engineering

Engineered business features include:

- Credit History Years
- Loan Issue Year
- Loan Issue Month
- Employment Length (Years)
- FICO Score
- Loan-to-Income Ratio
- Installment-to-Income Ratio
- Revolving Balance-to-Income Ratio
- High DTI Flag
- Good Credit Flag
- Large Loan Flag
- Mortgage Holder Flag
- Multiple Inquiries Flag
- Public Record Flag
- Delinquency Flag

---

# Machine Learning Models

The following algorithms were evaluated:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM

Final deployed model:

**LightGBM Classifier**

---

# Model Explainability

The project uses SHAP (SHapley Additive Explanations) to interpret model predictions.

Explainability includes:

- SHAP Summary Plot
- Global Feature Importance
- Top Influential Features

---

# API Endpoints

## Home

```
GET /
```

Returns API status.

---

## Health Check

```
GET /health
```

Example Response

```json
{
    "status": "healthy",
    "model_loaded": true,
    "api_version": "1.0.0"
}
```

---

## Predict Loan Default

```
POST /predict
```

Example Request

```json
{
  "loan_amnt": 15000,
  "funded_amnt": 15000,
  "funded_amnt_inv": 15000,
  "term": " 36 months",
  "int_rate": 11.99,
  "installment": 498.15,
  "grade": "B",
  "sub_grade": "B3",
  "home_ownership": "RENT",
  "annual_inc": 72000,
  "verification_status": "Verified",
  "purpose": "debt_consolidation",
  "dti": 18.2,
  "delinq_2yrs": 0,
  "fico_range_low": 690,
  "fico_range_high": 694,
  "open_acc": 9,
  "revol_bal": 14500,
  "revol_util": 41.5,
  "total_acc": 22,
  "application_type": "Individual",
  "mort_acc": 1,
  "pub_rec_bankruptcies": 0,
  "loan_issue_year": 2016,
  "credit_history_years": 11,
  "loan_to_income_ratio": 0.2083,
  "installment_to_income_ratio": 0.0830
}
```

Example Response

```json
{
  "prediction": 1,
  "probability": 0.5599,
  "risk_level": "High Risk"
}
```

---

# Technologies Used

### Programming Language

- Python

### Machine Learning

- Scikit-learn
- LightGBM
- XGBoost

### Data Processing

- Pandas
- NumPy

### Visualization

- Matplotlib
- SHAP

### API

- FastAPI
- Uvicorn

### Model Serialization

- Joblib

---

# Installation

Clone the repository

```bash
git clone https://github.com/<your-username>/credit-risk-intelligence-platform.git
```

Move into the project directory

```bash
cd credit-risk-intelligence-platform
```

Create virtual environment

```bash
python -m venv .venv
```

Activate virtual environment

Windows

```bash
.venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Running the API

Start the FastAPI server

```bash
uvicorn api.main:app --reload
```

Swagger Documentation

```
http://127.0.0.1:8000/docs
```

---

# Future Improvements

- Model versioning
- Automated model retraining
- Docker containerization
- Cloud deployment
- CI/CD pipeline
- Real-time monitoring

---

# Author

**Yukti Madan**

Final Year B.Tech Computer Science Engineering

Symbiosis Institute of Technology, Nagpur

GitHub: https://github.com/yuktimadan18

LinkedIn: https://www.linkedin.com/in/yuktimadan22018/