"""Input contract: unknown keys rejected, unknown category values handled by the encoder."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ChurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    customerID: str | None = None
    gender: str | None
    SeniorCitizen: int | None = Field(ge=0, le=1)
    Partner: str | None
    Dependents: str | None
    tenure: int | None = Field(ge=0)
    PhoneService: str | None
    MultipleLines: str | None
    InternetService: str | None
    OnlineSecurity: str | None
    OnlineBackup: str | None
    DeviceProtection: str | None
    TechSupport: str | None
    StreamingTV: str | None
    StreamingMovies: str | None
    Contract: str | None
    PaperlessBilling: str | None
    PaymentMethod: str | None
    MonthlyCharges: float | None = Field(ge=0)
    TotalCharges: float | None = Field(ge=0)


class ChurnResponse(BaseModel):
    customerID: str | None
    churn_probability: float = Field(ge=0, le=1)
    predicted_churn: bool
    threshold: float = Field(ge=0, le=1)
    degraded: bool
    model_name: str