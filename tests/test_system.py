"""Data boundaries, API contract, fallback and drift smoke tests."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serving import app as api
from serving.drift import monitor, psi
from src.data_pipeline import FEATURES, NUMERIC, load_data, split_data


@pytest.fixture(scope="module")
def sample():
    X, y, ids = load_data()
    return X, y, ids, json.loads(X.iloc[0].to_json())


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as active:
        yield active


def test_splits_are_disjoint_stratified_and_leak_free(sample):
    X, y, ids, _ = sample
    train, val, test = split_data(X, y, ids)
    assert len(X) == sum(len(part[0]) for part in (train, val, test))
    assert not (set(train[2]) & set(val[2]) or set(train[2]) & set(test[2]) or set(val[2]) & set(test[2]))
    assert all(abs(part[1].mean() - y.mean()) < 0.02 for part in (train, val, test))
    assert list(X.columns) == FEATURES
    assert "Churn" not in X and "customerID" not in X


def test_health_and_prediction(client, sample):
    response = client.get("/health")
    assert response.status_code == 200
    prediction = client.post("/predict", json=sample[3])
    assert prediction.status_code == 200, prediction.text
    result = prediction.json()
    assert 0 <= result["churn_probability"] <= 1
    assert not result["degraded"]


def test_nulls_unseen_category_and_outlier(client, sample):
    payload = sample[3].copy()
    payload.update({"TotalCharges": None, "PaymentMethod": "New payment channel", "tenure": 9999})
    response = client.post("/predict", json=payload)
    assert response.status_code == 200, response.text
    assert not response.json()["degraded"]
    payload["gender"] = None
    response = client.post("/predict", json=payload)
    assert response.status_code == 200, response.text
    assert not response.json()["degraded"]


@pytest.mark.parametrize("change", [
    {"tenure": -1}, {"SeniorCitizen": 3}, {"unknown_field": "x"},
    {"MonthlyCharges": "many"},
])
def test_invalid_payloads_return_422(client, sample, change):
    assert client.post("/predict", json={**sample[3], **change}).status_code == 422


def test_missing_required_feature_return_422(client, sample):
    payload = sample[3].copy()
    del payload["Contract"]
    assert client.post("/predict", json=payload).status_code == 422


def test_scoring_fallback(monkeypatch, client, sample):
    class BrokenPipeline:
        def predict_proba(self, frame):
            raise RuntimeError("simulated failure")

    original = api.get_artifact()
    monkeypatch.setattr(api, "get_artifact", lambda: {**original, "pipeline": BrokenPipeline()})
    result = client.post("/predict", json=sample[3])
    assert result.status_code == 200
    assert result.json()["degraded"]
    assert result.json()["churn_probability"] == original["prior"]


def test_missing_artifact_returns_503(monkeypatch, client, sample):
    def missing():
        raise FileNotFoundError("simulated unavailable artifact")

    monkeypatch.setattr(api, "get_artifact", missing)
    assert client.get("/health").status_code == 503
    assert client.post("/predict", json=sample[3]).status_code == 503


def test_drift_alerts_and_missing_fraction():
    reference = {name: list(np.arange(100, dtype=float)) for name in NUMERIC}
    current = pd.DataFrame({name: np.arange(100, dtype=float) + 1000 for name in NUMERIC})
    current.loc[0, NUMERIC[0]] = np.nan
    result = monitor(reference, current)
    assert all(entry["status"] == "alert" for entry in result.values())
    assert result[NUMERIC[0]]["missing_fraction"] == 0.01
    assert psi(np.arange(100), np.arange(100)) == 0