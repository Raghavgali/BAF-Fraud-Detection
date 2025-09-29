from typing import Dict, Any, List, Optional
import os
import json

import mlflow
import pandas as pd
import uvicorn
from pydantic import BaseModel
from fastapi import FastAPI, status, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse


EXPECTED_COLS_PATH = os.path.join(os.path.dirname(__file__), "expected_columns.json")
with open(EXPECTED_COLS_PATH, "r") as f:
    EXPECTED_COLS = json.load(f)


# # Match notebook tracking setup
# mlflow.set_tracking_uri("http://3.220.198.70:5001/")

app = FastAPI(title="Fraud Inference API", version="0.1.0")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Goes up one level from backend/
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
INDEX_FILE = os.path.join(FRONTEND_DIR, "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")



# Prefer pyfunc to respect any saved preprocessing/signature
# try:
#     model = mlflow.pyfunc.load_model("models:/XGBoost_Prod@production")
# except Exception:
#     # Fallback for environments without registry access during local editing
#     model = None


#  Loading the model from local
try: 
    model = mlflow.pyfunc.load_model(os.path.join(os.path.dirname(__file__), "xgb_model_local"))
except Exception:
    # Fallback for model loading failures
    model = None


class InferenceRequest(BaseModel):
    # Numeric features (continuous)
    income: float
    name_email_similarity: float
    prev_address_months_count: int
    current_address_months_count: int
    customer_age: int
    days_since_request: float
    intended_balcon_amount: float
    zip_count_4w: int
    velocity_6h: float
    velocity_24h: float
    velocity_4w: float
    bank_branch_count_8w: int
    date_of_birth_distinct_emails_4w: int
    credit_risk_score: int
    email_is_free: int
    phone_home_valid: int
    phone_mobile_valid: int
    bank_months_count: int
    has_other_cards: int
    proposed_credit_limit: float
    foreign_request: int
    session_length_in_minutes: float
    keep_alive_session: int
    device_distinct_emails_8w: int
    month: int

    # Categorical features (strings in raw data per notebook)
    payment_type: str
    employment_status: str
    housing_status: str
    source: str
    device_os: str

    # Optional field seen in EDA that may be dropped
    device_fraud_count: Optional[int] = None


class InferenceResponse(BaseModel):
    response: int 


def _request_to_dataframe(req: InferenceRequest, expected_cols: Optional[List[str]] = None) -> pd.DataFrame:
    row: Dict[str, Any] = req.model_dump()

    # Drop known training-time exclusions if present
    if "device_fraud_count" in row:
        row.pop("device_fraud_count", None)

    df = pd.DataFrame([row])

    categorical_cols = df.select_dtypes(include=['object', 'bool']).columns.to_list()

    df = pd.get_dummies(df, prefix=categorical_cols)

    # If you have expected columns from signatures or training time(Future Use)
    if expected_cols is not None:
        for col in expected_cols:
            if col not in df.columns:
                df[col] = 0  # Add missing dummy columns with default 0
        df = df[expected_cols]

    return df


#  Forgot to the log the signature of the model. Won't be using in this version 
# def _get_expected_columns_from_signature() -> Optional[List[str]]:
#     try:
#         mi = mlflow.pyfunc.get_model_info("models:/XGBoost_Prod@production")
#         sig = mi.signature
#         if sig and sig.inputs and sig.inputs.input_names():
#             return list(sig.inputs.input_names())
#     except Exception:
#         return None
#     return None


@app.get("/", response_class=FileResponse)
async def serve_index():
    return FileResponse(INDEX_FILE)

@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": model is not None,
    }


# @app.get("/schema")
# async def schema() -> Dict[str, Any]:
#     cols = _get_expected_columns_from_signature()
#     return {
#         "expected_input_columns": cols,
#         "fallback_fields": list(InferenceRequest.model_fields.keys()),
#     }


@app.post("/predict", response_model=InferenceResponse)
async def predict(request: InferenceRequest) -> Dict[str, Any]:
    if model is None:
        return {"error": "Model not loaded. Check MLflow URI/permissions."}

    df = _request_to_dataframe(request, expected_cols=EXPECTED_COLS)

    preds = model.predict(df)
    # Handle numpy types and array shapes
    pred = preds[0] if hasattr(preds, "__len__") else preds
    try:
        pred_int = int(float(pred) >= 0.17)  # Custom Threshold
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return InferenceResponse(response=pred_int)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
