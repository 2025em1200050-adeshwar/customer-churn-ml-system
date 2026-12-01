"""Fit models once; select model/threshold on validation, evaluate test once."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_pipeline import CATEGORICAL, FEATURES, NUMERIC, load_data, split_data
from src.evaluate import choose_threshold, metrics


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), NUMERIC),
            ("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore")),
            ]), CATEGORICAL),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train reproducible IBM Telco churn models")
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    X, y, ids = load_data()
    (X_train, y_train, train_ids), (X_val, y_val, val_ids), (X_test, y_test, test_ids) = split_data(X, y, ids)
    models = {
        "dummy_prior": DummyClassifier(strategy="prior"),
        "weighted_logistic": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42),
        "weighted_forest": RandomForestClassifier(
            n_estimators=180, min_samples_leaf=4, class_weight="balanced_subsample",
            n_jobs=-1, random_state=42,
        ),
    }
    validation = {}
    candidates = {}
    for name, estimator in models.items():
        pipeline = Pipeline([("preprocess", make_preprocessor()), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_val)[:, 1]
        threshold = 0.5 if name == "dummy_prior" else choose_threshold(y_val.to_numpy(), probabilities)
        validation[name] = metrics(y_val.to_numpy(), probabilities, threshold)
        candidates[name] = (pipeline, threshold)
    selected = max(
        ("weighted_logistic", "weighted_forest"),
        key=lambda name: validation[name]["pr_auc_average_precision"],
    )
    pipeline, threshold = candidates[selected]
    test_probs = pipeline.predict_proba(X_test)[:, 1]
    test_metrics = metrics(y_test.to_numpy(), test_probs, threshold)
    X_test.to_csv(args.output / "holdout_features.csv", index=False)
    artifact = {
        "pipeline": pipeline, "threshold": threshold, "prior": float(y_train.mean()),
        "feature_columns": FEATURES, "model_name": selected,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_reference": {
            col: X_train[col].dropna().astype(float).tolist() for col in NUMERIC
        },
    }
    joblib.dump(artifact, args.output / "churn_model.joblib", compress=3)
    report = {
        "dataset_rows": len(y),
        "split_rows": {"train": len(y_train), "validation": len(y_val), "test": len(y_test)},
        "split_positive_rates": {
            "train": float(y_train.mean()), "validation": float(y_val.mean()),
            "test": float(y_test.mean()),
        },
        "split_id_overlap": bool(set(train_ids) & set(val_ids) or set(train_ids) & set(test_ids) or set(val_ids) & set(test_ids)),
        "train_missing_total_charges": int(X_train["TotalCharges"].isna().sum()),
        "selected_model": selected,
        "selection_rule": "maximum validation PR-AUC among weighted models",
        "threshold_rule": "minimum validation FN*5+FP, FN:FP ratio assumed 5:1",
        "validation": validation,
        "test_selected_once": test_metrics,
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()