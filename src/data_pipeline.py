"""Public data ingestion and leakage-safe, stratified splitting."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATA_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "Telco-Customer-Churn.csv"
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL


def load_data(path: Path = DATA_FILE) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Download a checksum-verified snapshot if absent; never use ID or target as inputs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(DATA_URL, timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != DATA_SHA256:
            raise ValueError("Downloaded dataset checksum mismatch; check upstream source")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("Local dataset checksum mismatch; remove file to redownload")
    df = pd.read_csv(path, dtype={"customerID": str})
    if df["customerID"].isna().any() or df["customerID"].duplicated().any():
        raise ValueError("Expected unique, non-null customer IDs")
    if df["Churn"].isna().any() or not set(df["Churn"].unique()) <= {"Yes", "No"}:
        raise ValueError("Expected a complete binary churn target")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[FEATURES].copy(), df["Churn"].eq("Yes").astype(int), df["customerID"].copy()


def split_data(
    X: pd.DataFrame, y: pd.Series, ids: pd.Series, seed: int = 42
) -> tuple[tuple[pd.DataFrame, pd.Series, pd.Series], ...]:
    """60/20/20 stratified split; preprocessing is fitted later on training only."""
    indices = range(len(y))
    train_idx, hold_idx = train_test_split(
        indices, test_size=0.4, stratify=y, random_state=seed
    )
    val_idx, test_idx = train_test_split(
        hold_idx, test_size=0.5, stratify=y.iloc[hold_idx], random_state=seed
    )
    return tuple(
        (X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True),
         ids.iloc[idx].reset_index(drop=True))
        for idx in (train_idx, val_idx, test_idx)
    )