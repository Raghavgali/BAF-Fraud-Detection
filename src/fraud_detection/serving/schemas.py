"""Pydantic request/response models for the serving API.

TransactionPayload is the per-request validation contract - the serving-side
counterpart to data.py's pandera schema. Its fields mirror features.py: the 28
RAW columns the model consumes (4 imputed + 5 categorical + 19 passthrough).
Deliberately excluded: fraud_bool (target) and the 3 columns prepare_X drops
(device_fraud_count, prev_address_months_count, intended_balcon_amount)
"""

from pydantic import BaseModel, Field


class TransactionPayload(BaseModel):
    """One raw transaction record to score."""

    # - Bounded /normalised numerics -
    income: float = Field(ge=0.0, le=1.0)
    name_email_similarity: float = Field(ge=0.0, le=1.0)
    customer_age: int = Field(ge=0)

    # - Sentinel-bearing numerics (-1 = missing: imputed inside the model) -
    current_address_months_count: int = Field(ge=-1)
    bank_months_count: int = Field(ge=-1)
    session_length_in_minutes: float = Field(ge=-1)
    device_distinct_emails_8w: int = Field(ge=-1)

    # - Other numerics (passthrough) -
    days_since_request: float
    zip_count_4w: int
    velocity_6h: float
    velocity_24h: float
    velocity_4w: float
    bank_branch_count_8w: int
    date_of_birth_distinct_emails_4w: int
    credit_risk_score: int
    proposed_credit_limit: float
    month: int

    # - Binary Flags -
    email_is_free: int = Field(ge=0, le=1)
    phone_home_valid: int = Field(ge=0, le=1)
    phone_mobile_valid: int = Field(ge=0, le=1)
    has_other_cards: int = Field(ge=0, le=1)
    foreign_request: int = Field(ge=0, le=1)
    keep_alive_session: int = Field(ge=0, le=1)

    # - Categoricals (one-hot encoded inside the model) -
    payment_type: str
    employment_status: str
    housing_status: str
    source: str
    device_os: str

    model_config = {
        "json_schema_extra": {
            "example": {
                "income": 0.3,
                "name_email_similarity": 0.45,
                "customer_age": 40,
                "current_address_months_count": 48,
                "bank_months_count": 12,
                "session_length_in_minutes": 5.2,
                "device_distinct_emails_8w": 1,
                "days_since_request": 0.01,
                "zip_count_4w": 1500,
                "velocity_6h": 5000.0,
                "velocity_24h": 4800.0,
                "velocity_4w": 4700.0,
                "bank_branch_count_8w": 8,
                "date_of_birth_distinct_emails_4w": 5,
                "credit_risk_score": 150,
                "proposed_credit_limit": 1500.0,
                "month": 3,
                "email_is_free": 1,
                "phone_home_valid": 0,
                "phone_mobile_valid": 1,
                "has_other_cards": 0,
                "foreign_request": 0,
                "keep_alive_session": 1,
                "payment_type": "AB",
                "employment_status": "CB",
                "housing_status": "BC",
                "source": "INTERNET",
                "device_os": "windows",
            }
        }
    }


class PredictionResponse(BaseModel):
    """The scoring result returned to the caller."""

    fraud_probability: float = Field(ge=0.0, le=1.0)
    is_fraud: int = Field(ge=0, le=1)  # prob >= decision threshold
    threshold: float
    model_version: str | None = None
