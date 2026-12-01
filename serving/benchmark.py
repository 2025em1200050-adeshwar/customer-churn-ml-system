"""Measure repeated end-to-end ASGI requests, excluding server startup."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from serving.app import app
from src.data_pipeline import load_data, split_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 100+ local in-process HTTP requests")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.requests < 100:
        parser.error("At least 100 measured requests are required")
    X, y, ids = load_data()
    (_, _, _), (_, _, _), (X_test, _, test_ids) = split_data(X, y, ids)
    with TestClient(app) as client:
        health = client.get("/health")
        health.raise_for_status()
        payloads = [
            {**json.loads(X_test.iloc[i].to_json()), "customerID": str(test_ids.iloc[i])}
            for i in range(len(X_test))
        ]
        for i in range(10):
            client.post("/predict", json=payloads[i]).raise_for_status()
        latencies = []
        start = time.perf_counter()
        for i in range(args.requests):
            before = time.perf_counter()
            response = client.post("/predict", json=payloads[i % len(payloads)])
            response.raise_for_status()
            if response.json()["degraded"]:
                raise RuntimeError("Benchmark encountered degraded model scoring")
            latencies.append((time.perf_counter() - before) * 1000)
        seconds = time.perf_counter() - start
    result = {
        "requests": args.requests, "mode": "sequential in-process FastAPI TestClient; no network",
        "warmup_requests": 10,
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "requests_per_second": round(args.requests / seconds, 2),
        "error_count": 0,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()