import os
import sqlite3
from datetime import datetime
from typing import Dict, Any, List, Optional
from contextlib import asynccontextmanager

import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# -------------------------------------------------------------------
# 1. Directory Setup & Model Artifact Loading
# -------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = BASE_DIR
DB_PATH = os.path.join(BASE_DIR, "patient_audit_log.db")

rf_model = None
xgb_model = None
scaler = None
feature_names: List[str] = []

try:
    rf_model_path = os.path.join(MODEL_DIR, "rf_lassa_model.pkl")
    xgb_model_path = os.path.join(MODEL_DIR, "xgb_lassa_model.pkl")
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")

    if os.path.exists(rf_model_path):
        rf_model = joblib.load(rf_model_path)
    if os.path.exists(xgb_model_path):
        xgb_model = joblib.load(xgb_model_path)
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)

    # Extract model feature names dynamically
    if rf_model and hasattr(rf_model, "feature_names_in_"):
        feature_names = list(rf_model.feature_names_in_)
    elif scaler and hasattr(scaler, "feature_names_in_"):
        feature_names = list(scaler.feature_names_in_)
    else:
        feature_names = [
            "Age", "Gender", "Location_Type", "Exposure_Rat_Urine_Feces", 
            "Consumed_Contaminated_Food", "Contact_Infected_Person", 
            "Is_Healthcare_Worker", "Travel_Endemic_Area", "Symptom_Fever", 
            "Symptom_Headache", "Symptom_Weakness", "Symptom_Sore_Throat", 
            "Symptom_Muscle_Pain", "Symptom_Nausea_Vomiting", "Symptom_Chest_Pain", 
            "Symptom_Abdominal_Pain", "Symptom_Diarrhea", "Symptom_Cough", 
            "Symptom_Bleeding", "Symptom_Facial_Swelling", "Symptom_Hearing_Loss"
        ]
    print(f"Loaded artifacts successfully. Using {len(feature_names)} clinical features.")

except Exception as e:
    raise RuntimeError(f"Error loading model artifacts: {e}")

# -------------------------------------------------------------------
# 2. Database Setup & Helpers
# -------------------------------------------------------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            patient_name TEXT,
            age REAL,
            model_used TEXT NOT NULL,
            risk_probability REAL NOT NULL,
            diagnosis TEXT NOT NULL,
            prediction_code INTEGER NOT NULL,
            threshold_used REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def log_prediction_to_db(patient_name: str, age: float, model_used: str, proba: float, diag: str, pred_code: int, threshold: float):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO audit_logs (timestamp, patient_name, age, model_used, risk_probability, diagnosis, prediction_code, threshold_used)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (datetime.utcnow().isoformat(), patient_name, age, model_used, proba, diag, pred_code, threshold))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Failed to log audit data: {e}")

# -------------------------------------------------------------------
# 3. FastAPI Lifecycle & Schemas
# -------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(title="Lassa Fever Clinical Diagnosis API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class FlexiblePatientInput(BaseModel):
    patient_name: Optional[str] = "Anonymous"
    patient_id: Optional[str] = None
    Age: Optional[float] = 30.0
    features: Optional[Dict[str, Any]] = None

    class Config:
        extra = "allow"  # Accepts flat feature keys sent at the payload root level

# -------------------------------------------------------------------
# 4. API Endpoints
# -------------------------------------------------------------------
@app.get("/")
def root():
    return {"message": "Lassa Fever Smart Diagnosis System API Operational."}

@app.post("/predict")
def predict_lassa_risk(
    payload: FlexiblePatientInput,
    model_choice: str = Query("rf", pattern="^(rf|xgb)$"),
    threshold: float = Query(0.5, ge=0.0, le=1.0)
):
    selected_model = rf_model if model_choice == "rf" else xgb_model
    if selected_model is None:
        raise HTTPException(status_code=500, detail=f"Model choice '{model_choice}' is not loaded.")

    # Consolidate raw payload dict into a clean feature mapping
    raw_dict = payload.model_dump()
    if payload.features and isinstance(payload.features, dict):
        merged_input = {**raw_dict, **payload.features}
    else:
        merged_input = raw_dict

    # Extract features matching the model schema
    ordered_values = []
    extracted_features = {}
    for feat in feature_names:
        val = None
        for k, v in merged_input.items():
            if k.lower() == feat.lower():
                val = v
                break
        if val is None:
            val = 0.0
        val = float(val)
        ordered_values.append(val)
        extracted_features[feat] = val

    raw_array = np.array([ordered_values])

    # Feature Scaling
    if scaler is not None:
        try:
            processed_input = scaler.transform(raw_array)
        except Exception:
            processed_input = raw_array
    else:
        processed_input = raw_array

    # Prediction & Risk Calculation
    try:
        if hasattr(selected_model, "predict_proba"):
            proba_val = float(selected_model.predict_proba(processed_input)[0][1])
        else:
            proba_val = float(selected_model.predict(processed_input)[0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction evaluation failed: {e}")

    prediction_code = 1 if proba_val >= threshold else 0
    diagnosis_label = "HIGH RISK (Positive)" if prediction_code == 1 else "LOW RISK (Negative)"
    model_name_display = "Random Forest Classifier" if model_choice == "rf" else "XGBoost Classifier"

    # Dynamic Explainability / Feature Importance
    top_factors = {}
    if hasattr(selected_model, "feature_importances_"):
        importances = selected_model.feature_importances_
        # Multiply active features by model feature importance scores for custom patient impact
        impact = {
            feat: float(importances[idx] * (1.0 if extracted_features[feat] > 0 else 0.1))
            for idx, feat in enumerate(feature_names)
        }
        sorted_factors = sorted(impact.items(), key=lambda x: x[1], reverse=True)[:5]
        top_factors = {k: round(v, 4) for k, v in sorted_factors}

    # Clinical Recommendation Engine
    if prediction_code == 1:
        recommendation = "Immediate isolation and confirmatory RT-PCR testing recommended. Initiate supportive fluid therapy and monitor vital signs closely."
    else:
        recommendation = "Low clinical probability for Lassa fever. Monitor patient symptoms and re-evaluate if symptoms escalate."

    # Patient identifier label
    patient_label = payload.patient_name or payload.patient_id or "Anonymous Patient"
    patient_age = merged_input.get("Age", 30.0)

    # Log assessment to SQLite audit database
    log_prediction_to_db(
        patient_name=patient_label,
        age=patient_age,
        model_used=model_name_display,
        proba=round(proba_val * 100, 2),
        diag=diagnosis_label,
        pred_code=prediction_code,
        threshold=threshold
    )

    return {
        "patient_name": patient_label,
        "model_used": model_name_display,
        "risk_probability": f"{proba_val * 100:.1f}%",
        "raw_probability": round(proba_val, 4),
        "prediction_code": prediction_code,
        "diagnosis": diagnosis_label,
        "recommendation": recommendation,
        "top_contributing_factors": top_factors
    }

@app.get("/audit_logs")
def get_audit_logs(limit: int = 100):
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,))
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading audit database: {e}")