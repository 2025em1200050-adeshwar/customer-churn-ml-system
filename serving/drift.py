"""Numeric feature drift versus training-only reference; no retraining on live data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.data_pipeline import NUMERIC


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Quantile-binned PSI with fixed reference edges and smoothing."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0 if np.all(current == reference[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference, bins=edges)[0].astype(float)
    actual = np.histogram(current, bins=edges)[0].astype(float)
    expected = (expected + 0.5) / (len(reference) + 0.5 * len(expected))
    actual = (actual + 0.5) / (len(current) + 0.5 * len(actual))
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def monitor(reference: dict[str, list[float]], current: pd.DataFrame) -> dict:
    result = {}
    for column in NUMERIC:
        before = np.asarray(reference[column], dtype=float)
        after_series = pd.to_numeric(current[column], errors="coerce")
        after = after_series.dropna().to_numpy(dtype=float)
        if len(after) < 30:
            result[column] = {"status": "insufficient_data", "observed": len(after)}
            continue
        score = psi(before, after)
        ks_pvalue = float(ks_2samp(before, after).pvalue)
        result[column] = {
            "psi": score, "ks_pvalue": ks_pvalue,
            "missing_fraction": float(after_series.isna().mean()),
            "status": "alert" if score >= 0.25 else "watch" if score >= 0.1 else "ok",
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a new unlabeled batch with training features")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/churn_model.joblib"))
    args = parser.parse_args()
    artifact = joblib.load(args.artifact)  # Trusted local artifacts only.
    batch = pd.read_csv(args.input)
    missing = set(NUMERIC) - set(batch.columns)
    if missing:
        parser.error(f"Missing required numeric columns: {sorted(missing)}")
    print(json.dumps(monitor(artifact["train_reference"], batch), indent=2))


if __name__ == "__main__":
    main()