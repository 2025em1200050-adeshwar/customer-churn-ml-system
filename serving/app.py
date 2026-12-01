"""FastAPI endpoint; never trains or reads labels at request time."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from serving.schemas import ChurnRequest, ChurnResponse

logger = logging.getLogger(__name__)
DEFAULT_ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "churn_model.joblib"
app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")


@lru_cache(maxsize=1)
def get_artifact() -> dict:
    path = Path(os.environ.get("CHURN_ARTIFACT_PATH", str(DEFAULT_ARTIFACT)))
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact missing: {path}")
    return joblib.load(path)  # Only load trusted local artifacts; joblib uses pickle.


@app.get("/health")
def health() -> dict:
    try:
        model = get_artifact()
    except Exception:
        logger.exception("Artifact unavailable")
        raise HTTPException(status_code=503, detail="Model unavailable") from None
    return {"status": "ok", "model_name": model["model_name"]}


@app.post("/predict", response_model=ChurnResponse)
def predict(request: ChurnRequest) -> ChurnResponse:
    try:
        artifact = get_artifact()
    except Exception:
        logger.exception("Artifact unavailable")
        raise HTTPException(status_code=503, detail="Model unavailable") from None
    row = request.model_dump(exclude={"customerID"})
    frame = pd.DataFrame([row], columns=artifact["feature_columns"]).replace({None: np.nan})
    try:
        probability = float(artifact["pipeline"].predict_proba(frame)[0, 1])
        if not 0 <= probability <= 1:
            raise ValueError("Invalid probability produced by model")
        degraded = False
    except Exception:
        logger.exception("Model scoring failed; using training class prior")
        probability = float(artifact["prior"])
        degraded = True
    return ChurnResponse(
        customerID=request.customerID, churn_probability=probability,
        predicted_churn=probability >= artifact["threshold"],
        threshold=artifact["threshold"], degraded=degraded,
        model_name=artifact["model_name"],
    )