# Mini Production ML System — Customer Churn

Original, reproducible IBM Telco Customer Churn study for the ML Model Engineering assignment. A **cross-sectional** subscriber snapshot is scored via a validated FastAPI endpoint. No claim is made that this dataset can establish prospective temporal performance or causal effects.

## Data and provenance

- IBM public source: [Telco-Customer-Churn.csv](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv); repository [Apache 2.0 license](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/LICENSE).
- The ingestion script downloads the original 7,043-row CSV, verifies its SHA-256 hash (`16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`) and rejects corrupt local copies. Download requires network once; subsequent runs use the verified local copy.
- Target: `Churn` (`Yes` = 1). `customerID` is used for split audits only and **never** as an input. Inputs are 15 categorical and 4 numerical/binary fields; see `src/data_pipeline.py`.
- Assumed business action: prioritize retention outreach. A false negative is provisionally assigned five times the cost of a false positive; this **hypothetical** ratio requires validation with business stakeholders. A churn score is not a calibrated causal treatment effect.

## Architecture and leakage boundary

```text
IBM CSV → checksum & schema checks → stratified 60/20/20 split ┬→ train → Pipeline.fit(impute → scale/one-hot → model)
                                                              ├→ validation → model PR-AUC selection + cost threshold
                                                              └→ untouched test → one-time final metrics
                                                              ↓
                                                     trusted joblib artifact
                                                              ↓
HTTP JSON → Pydantic validation → artifact load/cache → Pipeline.predict_proba → probability, threshold, degraded flag
                                                                    ↘ scoring exception → training-prior fallback
```

Preprocessing is fitted on **training rows only** inside each scikit-learn `Pipeline`; validation, test and online requests are transform-only. Categories unknown at fit time are ignored safely; missing values are imputed using training statistics. Inference never reads target values. Since no event timestamp is present, stratification is appropriate for this dataset, but it does not prevent temporal look-ahead when used prospectively. Before real deployment, enforce an as-of snapshot and exclude any feature not known before cancellation (particularly investigate the billing timing of `TotalCharges`).

## Quickstart (Python 3.14; macOS/Linux)

Run from the repository root:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.train
.venv/bin/python -m pytest -q tests
.venv/bin/python -m serving.benchmark --requests 200 --output artifacts/benchmark.json
.venv/bin/python -m serving.drift --input artifacts/holdout_features.csv
.venv/bin/python -m report.build_report
.venv/bin/python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

The final command stays running; use a second terminal for the examples below. If `python3.14` is unavailable, install it or try a compatible Python version and resolve any version-specific wheels; the pinned packages were tested here on Python 3.14.

### Example requests

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"customerID":"demo-001","gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":1,"PhoneService":"No","MultipleLines":"No phone service","InternetService":"DSL","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":29.85,"TotalCharges":29.85}'
```

Input must include each feature, though a feature may be explicitly `null` to request train-fitted imputation. Unknown keys, negative prices/tenure and incorrect types return HTTP 422; unseen categorical values are accepted and encoded as unknown. `/health` and `/predict` return HTTP 503 when the artifact is missing. If the loaded model raises an error during scoring, `/predict` returns the **training churn prior** and `degraded=true`; this safe but low-information fallback must trigger an operational alert. Log exceptions without raw customer payloads. Load only locally trusted joblib files; pickle-based formats must never be accepted from clients.

## Measured results (seed 42, original dataset)

| Model | Validation PR-AUC | Validation cost (FN×5 + FP) |
| --- | ---: | ---: |
| Prior-only dummy (threshold 0.5) | 0.2654 | 1,870 |
| Weighted logistic | **0.6778** | **566** |
| Weighted random forest | 0.6665 | 583 |

The weighted logistic model was selected by **validation PR-AUC**, then assigned a validation-selected cost threshold of **0.38**. On the untouched **1,409-row test split**, PR-AUC was **0.6232**, ROC-AUC **0.8321**, precision **0.4538**, recall **0.8930**, macro F1 **0.6715**; TN=633, FP=402, FN=40, TP=334; assumed cost=602. This threshold prioritizes recall at the cost of substantial false positives. Results reflect one split, not uncertainty bounds or production performance. See `artifacts/metrics.json` after training for machine-readable values.

`serving.benchmark` sends 10 warmups and 200 measured sequential **in-process** TestClient HTTP requests; it records p50/p95/p99 and requests/second in `artifacts/benchmark.json`. This includes request validation and inference but **not** network, concurrent load, reverse proxy, or deployment startup. Re-run it on your machine for report figures; don't present it as deployed production latency.

`serving.drift` compares numerical distributions with train-reference PSI and KS, flags PSI ≥0.1 (watch) and ≥0.25 (alert), and reports missing fractions. The holdout-feature CSV is a **demo only**, not a future production window. KS p-values are exploratory (large samples/multiple tests can mislead). In production, monitor category shares/unseen categories, schema failures, p95/p99, 5xx/degraded rate, and delayed-label quality. Investigate sustained alerts before retraining; new labels and an independent time-ordered backtest are required.

## Repository map

| Location | Role |
| --- | --- |
| `src/data_pipeline.py` | Verified ingestion, feature/label separation, stratified split |
| `src/train.py` and `src/evaluate.py` | Train/validation selection, untouched test evaluation, artifact export |
| `serving/app.py`, `serving/schemas.py` | Online API, input contract, cached artifact, fallback |
| `serving/benchmark.py`, `serving/drift.py` | Latency profiling, numerical drift monitoring |
| `report/build_report.py` | Reproducible single-PDF generator reading measured JSON outputs |
| `tests/test_system.py` | Data, schema, edge-case, fallback, drift integration tests |
| `REPORT_DRAFT.md` (local only) | Report narrative; kept outside the public repository until finalized |

The checked-in code, `requirements.txt`, and checksum-pinned fetch reproduce the experiment and the report; generated CSVs/artifacts in `data/` and `artifacts/` and assignment handouts are excluded from Git. **Run training before starting the API or building the report**; never upload customer data or secrets to a public repo. The generated `MLME_Assignment_2025EM1200050_Adeshwar.pdf` contains clickable repository links on the title page and in Section 6; submit only that PDF to the LMS after personal review.