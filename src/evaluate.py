"""Consistent classification and decision-cost evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)

from src.data_pipeline import load_data, split_data


def metrics(y: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    labels = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
    return {
        "pr_auc_average_precision": float(average_precision_score(y, probabilities)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "precision": float(precision_score(y, labels, zero_division=0)),
        "recall": float(recall_score(y, labels, zero_division=0)),
        "f1_macro": float(f1_score(y, labels, average="macro")),
        "cost_fn5_fp1": int(5 * fn + fp),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def choose_threshold(y: np.ndarray, probabilities: np.ndarray) -> float:
    """Minimize assumed FN:FP cost 5:1 on validation only; break ties by higher threshold."""
    candidates = np.linspace(0.05, 0.95, 181)
    return float(min(candidates, key=lambda t: (metrics(y, probabilities, t)["cost_fn5_fp1"], -t)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trusted artifact on the holdout test set")
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/churn_model.joblib"))
    args = parser.parse_args()
    artifact = joblib.load(args.artifact)  # Only load locally trusted artifacts.
    X, y, ids = load_data()
    (_, _, _), (_, _, _), (X_test, y_test, _) = split_data(X, y, ids)
    probabilities = artifact["pipeline"].predict_proba(X_test)[:, 1]
    print(json.dumps(metrics(y_test.to_numpy(), probabilities, artifact["threshold"]), indent=2))


if __name__ == "__main__":
    main()