"""
Separate request and response models.

Clients only send input data.
The server generates prediction results such as ID,
probability, timestamp, and model version.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict

MAX_BATCH_SIZE = 100


# ---------------------------------------------------------------------------
# Request models (what the client sends)
# ---------------------------------------------------------------------------
class CustomerInput(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "tenure_months": 2,
                "monthly_charges": 95.5,
                "total_charges": 191.0,
                "support_tickets": 4,
                "contract_type": "month-to-month",
                "internet_service": "fiber",
                "has_streaming": False,
            }
        }
    )

    tenure_months: int
    monthly_charges: float
    total_charges: float
    support_tickets: int
    contract_type: str
    internet_service: str
    has_streaming: bool


class BatchPredictionRequest(BaseModel):
    items: list[CustomerInput] = Field(..., min_length=1)


# ---------------------------------------------------------------------------
# Response models (what the client receives)
# ---------------------------------------------------------------------------
class PredictionResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "pred_3f9a1c2b",
                "churn_probability": 0.8123,
                "label": "churned",
                "threshold": 0.5,
                "model_version": "1.0.0",
                "created_at": "2026-07-12T09:00:00Z",
            }
        }
    )

    id: str
    churn_probability: float
    label: Literal["retained", "churned"]
    threshold: float
    model_version: str
    created_at: datetime
    explanation: list[dict] | None = None


class PaginationMeta(BaseModel):
    limit: int
    offset: int
    total: int


class PredictionListResponse(BaseModel):
    data: list[PredictionResponse]
    pagination: PaginationMeta


class FeatureSpec(BaseModel):
    type: str
    min: float | None = None
    max: float | None = None
    values: list[str] | None = None


class ModelInfoResponse(BaseModel):
    model_name: str
    version: str
    trained_at: str
    target: str
    classes: list[str]
    threshold: float
    features: dict[str, FeatureSpec]
    metrics: dict[str, float]


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    model_loaded: bool
    model_version: str | None = None


class ErrorDetail(BaseModel):
    field: str | None = None
    message: str


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[dict] = []


class ErrorResponse(BaseModel):
    error: ErrorBody
