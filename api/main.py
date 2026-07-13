from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel 
import pandas as pd
import numpy as np

# PROJECT PATHS
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "best_model.joblib"
)

# LOAD MODEL
best_model = joblib.load(MODEL_PATH)

# REQUEST SCHEMA
class LoanApplication(BaseModel):
    loan_amnt: float
    funded_amnt: float
    funded_amnt_inv: float
    term: str
    int_rate: float
    installment: float
    grade: str
    sub_grade: str
    home_ownership: str
    annual_inc: float
    verification_status: str
    purpose: str
    dti: float
    delinq_2yrs: float
    fico_range_low: float
    fico_range_high: float
    open_acc: float
    revol_bal: float
    revol_util: float
    total_acc: float
    application_type: str
    mort_acc: float
    pub_rec_bankruptcies: float
    loan_issue_year: int
    credit_history_years: float
    loan_to_income_ratio: float
    installment_to_income_ratio: float

class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    risk_level: str

# FASTAPI APPLICATION
app = FastAPI(
    title="Credit Risk Intelligence Platform",
    description="Loan Default Prediction API",
    version="1.0.0"
)

# ROOT ENDPOINT
@app.get("/")
def home():
    return {
        "message": "Credit Risk Intelligence Platform API is running successfully."
    }

# HEALTH CHECK ENDPOINT
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": True,
        "api_version": "1.0.0"
    }

# BUILD MODEL INPUT
def build_model_input(application: LoanApplication):
    expected_columns = best_model.named_steps["preprocessor"].feature_names_in_
    data = {}

    # Initialize every expected feature
    for column in expected_columns:
        data[column] = np.nan

    # User supplied values
    user_data = application.model_dump()
    for key, value in user_data.items():
        if key in data:
            data[key] = value

    # Default values for remaining features
    defaults = {
        "emp_length": "< 1 year",
        "pymnt_plan": "n",
        "zip_code": "000xx",
        "addr_state": "CA",
        "issue_d": "Jan-2016",
        "earliest_cr_line": "Jan-2000",
        "initial_list_status": "w",
        "policy_code": 1.0,
        "disbursement_method": "Cash",
        "verification_status": "Verified"
    }

    for key, value in defaults.items():
        if key in data and pd.isna(data[key]):
            data[key] = value

    # Remaining numeric columns → 0

    for column in expected_columns:
        if pd.isna(data[column]):
            data[column] = 0
    return pd.DataFrame([data])

# PREDICTION ENDPOINT
@app.post("/predict",response_model=PredictionResponse)
def predict(application: LoanApplication):
    try:
        # Build input data
        input_data = build_model_input(application)
        # Model Prediction
        prediction = best_model.predict(input_data)[0]
        probability = best_model.predict_proba(input_data)[0][1]
        # Risk Category
        risk_level = (
            "High Risk"
            if prediction == 1
            else "Low Risk"
        )
        # API Response
        return PredictionResponse(
            prediction=int(prediction),
            probability=round(float(probability), 4),
            risk_level=risk_level
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )