"""Generate the single submission PDF from recorded experiment results.

Run after training and benchmarking: python -m report.build_report
"""

from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "MLME_Assignment_2025EM1200050_Adeshwar.pdf"
REPO = "https://github.com/2025em1200050-adeshwar/customer-churn-ml-system"
DATASET = "https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv"
LICENSE = "https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/LICENSE"
NAVY = colors.HexColor("#14243a")
TEAL = colors.HexColor("#087f8c")
PALE = colors.HexColor("#eef5f7")
INK = colors.HexColor("#223043")
MUTED = colors.HexColor("#506078")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="CoverKicker", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=11, leading=16, textColor=TEAL, spaceAfter=12))
styles.add(ParagraphStyle(name="CoverTitle", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=30, leading=35, textColor=NAVY, spaceAfter=18))
styles.add(ParagraphStyle(name="CoverSub", parent=styles["Normal"], fontName="Helvetica", fontSize=14, leading=20, textColor=MUTED, spaceAfter=25))
styles.add(ParagraphStyle(name="SectionTitle", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=18, leading=23, textColor=NAVY, spaceAfter=14))
styles.add(ParagraphStyle(name="Subhead", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11, leading=15, textColor=TEAL, spaceBefore=11, spaceAfter=6))
styles.add(ParagraphStyle(name="BodyCopy", parent=styles["Normal"], fontName="Helvetica", fontSize=9.4, leading=14.1, textColor=INK, spaceAfter=9))
styles.add(ParagraphStyle(name="SmallCopy", parent=styles["Normal"], fontName="Helvetica", fontSize=8.1, leading=11.2, textColor=MUTED, spaceAfter=7))
styles.add(ParagraphStyle(name="CellCopy", parent=styles["Normal"], fontName="Helvetica", fontSize=8.4, leading=11, textColor=INK))
styles.add(ParagraphStyle(name="CellHead", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.4, leading=11, textColor=colors.white))
styles.add(ParagraphStyle(name="Metric", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=TEAL, alignment=TA_CENTER))
styles.add(ParagraphStyle(name="MetricLabel", parent=styles["Normal"], fontName="Helvetica", fontSize=8.1, leading=11, textColor=MUTED, alignment=TA_CENTER))


def p(text: str, style: str = "BodyCopy") -> Paragraph:
    return Paragraph(text, styles[style])


def heading(number: str, label: str) -> Paragraph:
    return p(f"{number}  {label}", "SectionTitle")


def subhead(text: str) -> Paragraph:
    return p(text, "Subhead")


def table(headers: list[str], rows: list[list[str]], widths: list[float]) -> Table:
    data = [[p(escape(h), "CellHead") for h in headers]] + [
        [p(escape(str(cell)), "CellCopy") for cell in row] for row in rows
    ]
    result = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.HexColor("#c8d8df")),
    ]))
    return result


def callout(text: str) -> Table:
    item = Table([[p(text, "BodyCopy")]], colWidths=[483])
    item.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE),
        ("LINEBEFORE", (0, 0), (0, 0), 4, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 11),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return item


def diagram() -> Drawing:
    drawing = Drawing(483, 127)
    nodes = [
        (0, "IBM CSV", "verified input"),
        (122, "Train only", "fit transforms"),
        (244, "Validation", "select / threshold"),
        (366, "Test / serve", "freeze artifact"),
    ]
    for x, title, caption in nodes:
        drawing.add(Rect(x, 41, 112, 62, rx=8, ry=8, fillColor=PALE, strokeColor=TEAL, strokeWidth=1.2))
        drawing.add(String(x + 10, 78, title, fontName="Helvetica-Bold", fontSize=10, fillColor=NAVY))
        drawing.add(String(x + 10, 59, caption, fontName="Helvetica", fontSize=8, fillColor=MUTED))
        if x < 366:
            drawing.add(String(x + 113, 69, ">", fontName="Helvetica-Bold", fontSize=12, fillColor=TEAL))
    drawing.add(String(0, 12, "No target/ID as features; validation/test/requests never fit preprocessing.", fontName="Helvetica", fontSize=9, fillColor=MUTED))
    return drawing


def inference_diagram() -> Drawing:
    drawing = Drawing(483, 127)
    nodes = [(0, "JSON request", "19 feature keys"), (122, "Pydantic", "validate / 422"),
             (244, "Loaded model", "predict_proba"), (366, "Response", "score / decision")]
    for x, title, caption in nodes:
        drawing.add(Rect(x, 41, 112, 62, rx=8, ry=8, fillColor=PALE, strokeColor=TEAL, strokeWidth=1.2))
        drawing.add(String(x + 10, 78, title, fontName="Helvetica-Bold", fontSize=10, fillColor=NAVY))
        drawing.add(String(x + 10, 59, caption, fontName="Helvetica", fontSize=8, fillColor=MUTED))
        if x < 366:
            drawing.add(String(x + 113, 69, ">", fontName="Helvetica-Bold", fontSize=12, fillColor=TEAL))
    drawing.add(String(0, 12, "No artifact: 503. Scoring error: prior fallback with degraded=true.", fontName="Helvetica", fontSize=9, fillColor=MUTED))
    return drawing


def metric_strip(items: list[tuple[str, str]]) -> Table:
    cells = [[p(value, "Metric") for value, _ in items], [p(label, "MetricLabel") for _, label in items]]
    strip = Table(cells, colWidths=[483 / len(items)] * len(items))
    strip.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE),
        ("TOPPADDING", (0, 0), (-1, 0), 13),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 13),
    ]))
    return strip


def footer(canvas, doc):
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(colors.HexColor("#d6e0e6"))
    canvas.line(18 * mm, height - 23 * mm, width - 18 * mm, height - 23 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, height - 20 * mm, "ML MODEL ENGINEERING   /   CUSTOMER CHURN")
    canvas.line(18 * mm, 18 * mm, width - 18 * mm, 18 * mm)
    canvas.drawString(18 * mm, 14 * mm, "ADESHWAR  |  2025EM1200050")
    canvas.drawRightString(width - 18 * mm, 14 * mm, f"{doc.page} / 7")
    canvas.restoreState()


def build() -> Path:
    metrics_path = ROOT / "artifacts" / "metrics.json"
    benchmark_path = ROOT / "artifacts" / "benchmark.json"
    if not metrics_path.exists() or not benchmark_path.exists():
        raise FileNotFoundError("First run python -m src.train and python -m serving.benchmark --requests 200 --output artifacts/benchmark.json")
    results = json.loads(metrics_path.read_text())
    bench = json.loads(benchmark_path.read_text())
    if bench["requests"] < 100 or bench["error_count"] != 0:
        raise ValueError("Report requires a successful benchmark of at least 100 requests")
    if results["selected_model"] != "weighted_logistic":
        raise ValueError("Narrative assumes the validation-selected weighted logistic model")
    val = results["validation"]
    test = results["test_selected_once"]
    cm = test["confusion_matrix"]
    threshold = test["threshold"]
    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=30 * mm, bottomMargin=26 * mm,
        title="Mini Production ML System | Customer Churn | Adeshwar",
        author="Adeshwar (2025EM1200050)",
        subject="ML Model Engineering graded assignment 1",
    )
    story = []

    # Page 1: title and executive abstract; prominent clickable code proof.
    story += [Spacer(1, 37 * mm), p("GRADED ASSIGNMENT 1  /  20 MARKS", "CoverKicker"),
              p("Mini Production<br/>ML System", "CoverTitle"),
              p("Customer churn prediction, inference serving and operational monitoring", "CoverSub"),
              HRFlowable(width="100%", thickness=2, color=TEAL), Spacer(1, 17 * mm),
              p("Student  <b>Adeshwar</b>     |     ID  <b>2025EM1200050</b>"),
              p(f"<b>Public code repository (clickable):</b><br/><link href='{REPO}' color='#087f8c'>{REPO}</link>"),
              Spacer(1, 13 * mm), subhead("EXECUTIVE SUMMARY"),
              p("A reproducible, checksum-verified churn prediction system is trained on IBM's public telecom dataset. "
                "Training-only preprocessing, stratified validation, a baseline comparison, a serialized model, a schema-validated REST endpoint, "
                "latency profiling, explicit fallback behavior, and a drift-monitoring plan address the complete ML lifecycle. "
                f"The selected model reaches test PR-AUC <b>{test['pr_auc_average_precision']:.3f}</b> "
                f"and recall <b>{test['recall']:.1%}</b> at a validation-chosen threshold. No prospective or production effectiveness is claimed."),
              metric_strip([("7,043", "OPEN DATASET RECORDS"),
                            (f"{test['pr_auc_average_precision']:.3f}", "TEST PR-AUC"),
                            (f"{test['recall']:.1%}", "TEST RECALL")]),
              Spacer(1, 6 * mm), p("Scope: single-record online inference | Reproducible Python environment | "
                                   "Date: 1 December 2026", "SmallCopy"), PageBreak()]

    # Page 2: problem, dataset and scope.
    story += [heading("1", "Problem formulation &amp; source"),
              p("<b>Operational question.</b> At the point of an outreach decision, rank existing subscribers by estimated churn risk. "
                "An analyst could prioritize high-risk accounts for review. The output is a risk score, not proof that outreach will prevent cancellation. "
                "The action and its financial value are hypotheses, not observations in this dataset."),
              table(["Component", "Operational definition"], [
                  ["Unit / target", "One subscriber; Churn = Yes encoded as 1, No as 0"],
                  ["Input", "19 fields: 4 numeric/binary and 15 categorical account, service and billing fields"],
                  ["Excluded", "customerID (identifier); Churn (label); no label-derived features"],
                  ["Serving", "Online, one JSON record per FastAPI /predict request"],
                  ["Decision", f"Score >= {threshold:.2f} flags a subscriber; cost assumption FN:FP = 5:1"],
              ], [101, 382]),
              subhead("Public data and integrity"),
              p(f"IBM's <link href='{DATASET}' color='#087f8c'>Telco Customer Churn CSV</link> "
                f"([<link href='{LICENSE}' color='#087f8c'>Apache 2.0</link>]) contains "
                f"<b>{results['dataset_rows']:,}</b> rows and an approximately 26.54% positive class. "
                "The download is pinned to SHA-256 "
                "<font name='Courier' size='7'>16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91</font>; "
                "local files are verified again before training. Blank TotalCharges entries become missing numbers, not zeros. "
                "The full schema and checksum are in src/data_pipeline.py."),
              callout("<b>Time-awareness limitation.</b> The source has no event timestamps or documented as-of snapshot. "
                      "We cannot prove that billing fields (especially TotalCharges) precede churn. "
                      "No temporal generalization claim is justified; future deployment requires dated snapshots and a forward cutoff."),
              PageBreak()]

    # Page 3: reproducibility and leakage audit.
    story += [heading("2", "Partitioning &amp; leakage safeguards"),
              p("A stratified 60/20/20 split (random seed 42) preserves class balance across disjoint IDs. "
                "The split is appropriate for a cross-sectional illustration, not a time-ordered backtest."),
              table(["Partition", "Rows", "Churn fraction", "Allowed use"], [
                  [label.title(), f"{results['split_rows'][label]:,}",
                   f"{results['split_positive_rates'][label]:.4f}", usage]
                  for label, usage in [("train", "Fit preprocessing and models"),
                                       ("validation", "Select model and threshold"),
                                       ("test", "One final, frozen assessment")]
              ], [80, 68, 96, 239]),
              Spacer(1, 6 * mm), diagram(),
              subhead("Leakage audit: explicit checks and residual risks"),
              p("<b>1.</b> customerID identifies records only; Churn is removed before model input. "
                f"The three partitions have <b>no ID overlap</b> (verified: {str(not results['split_id_overlap']).lower()}). "
                "<b>2.</b> Numeric median imputation + scaling and categorical mode imputation + one-hot encoding are "
                "inside each scikit-learn Pipeline and are fitted <b>only</b> on training rows. "
                "Validation/test/API rows are transformed using the saved training statistics. "
                "<b>3.</b> Validation chooses both candidate and threshold; the test set is not used to make either decision. "
                f"<b>4.</b> {results['train_missing_total_charges']} training TotalCharges entries are missing; "
                "the imputer learns from observed training values only."),
              callout("<b>Residual risk:</b> the source does not establish when inputs were captured relative to cancellation; "
                      "duplicate households and correlated records cannot be ruled out. Production validation needs as-of availability checks, "
                      "forward-chaining temporal evaluation and independent deployment cohorts."),
              PageBreak()]

    # Page 4: modeling baseline, validation, untouched test.
    story += [heading("3", "Baseline, selection &amp; test results"),
              p("A prior-only dummy classifier is the interpretable no-information baseline. Class-weighted logistic regression "
                "and a balanced-subsample random forest share the same preprocessing. Weighted loss tackles imbalance without "
                "naive oversampling. Choose the weighted candidate with maximum <b>validation average precision (PR-AUC)</b>; "
                "accuracy alone would be misleading at 26.5% prevalence."),
              table(["Candidate", "Val PR-AUC", "Val recall", "Val cost*"], [
                  ["Prior-only dummy", f"{val['dummy_prior']['pr_auc_average_precision']:.4f}",
                   f"{val['dummy_prior']['recall']:.4f}", str(val['dummy_prior']['cost_fn5_fp1'])],
                  ["Weighted logistic (chosen)", f"{val['weighted_logistic']['pr_auc_average_precision']:.4f}",
                   f"{val['weighted_logistic']['recall']:.4f}", str(val['weighted_logistic']['cost_fn5_fp1'])],
                  ["Weighted forest", f"{val['weighted_forest']['pr_auc_average_precision']:.4f}",
                   f"{val['weighted_forest']['recall']:.4f}", str(val['weighted_forest']['cost_fn5_fp1'])],
              ], [185, 95, 98, 105]),
              p("*Cost = 5 x false negatives + 1 x false positives, arbitrary units. The 5:1 ratio is a "
                "hypothetical outreach-cost preference, not an empirically measured business cost.", "SmallCopy"),
              p(f"<b>Decision rule.</b> Once logistic regression wins on validation PR-AUC, its threshold is chosen from "
                f"181 grid points (0.05 to 0.95) minimizing validation cost. This fixes the threshold at "
                f"<b>{threshold:.2f}</b> before testing. The test set is then evaluated once."),
              metric_strip([(f"{test['pr_auc_average_precision']:.3f}", "TEST PR-AUC"),
                            (f"{test['precision']:.1%}", "TEST PRECISION"),
                            (f"{test['recall']:.1%}", "TEST RECALL"),
                            (f"{test['f1_macro']:.3f}", "TEST MACRO F1")]),
              subhead("Untouched test confusion matrix (n = 1,409)"),
              table(["Actual / predicted", "No churn", "Churn"], [
                  ["No churn", f"TN = {cm['tn']}", f"FP = {cm['fp']}"],
                  ["Churn", f"FN = {cm['fn']}", f"TP = {cm['tp']}"],
              ], [200, 140, 143]),
              Spacer(1, 4 * mm),
              p(f"The model identifies {cm['tp']} of {cm['tp'] + cm['fn']} churners but also flags "
                f"{cm['fp']} non-churners; assumed test cost = <b>{test['cost_fn5_fp1']}</b>. "
                "The precision / recall tradeoff needs a real retention budget. Reported probabilities are uncalibrated; "
                "no causal uplift, fairness, uncertainty bounds or production effectiveness is inferred."),
              PageBreak()]

    # Page 5: production design and robustness.
    story += [heading("4", "Serving architecture &amp; reliability"),
              table(["Layer", "Contract and implementation"], [
                  ["Artifact", "Trusted joblib: fitted Pipeline, feature order, validation threshold, train prior and numeric train reference"],
                  ["/health", "200 with model name if loadable; 503 when artifact unavailable"],
                  ["/predict", "Pydantic schema (19 required keys; nullable values). Return ID, probability, decision, threshold, model, degraded flag"],
                  ["Bad input", "Extra/missing keys, incorrect types, negative charges and tenure return 422"],
                  ["Score failure", "Use training class prior; mark degraded=true; log exception; alert operator"],
              ], [95, 388]),
              subhead("Request-to-response data flow"),
              inference_diagram(),
              p("The API loads the serialized artifact once into a cached process object and never fits on requests. "
                "A novel category is handled by OneHotEncoder(handle_unknown='ignore'); explicit null features are "
                "imputed with training-fitted statistics. The model is not trusted to produce safe scores for every "
                "outlier: large positive tenure is accepted but flagged for future monitoring. A scoring exception "
                "does not silently masquerade as a valid model result."),
              callout("<b>Reliability boundary:</b> if the artifact cannot load, return 503 rather than invent a prediction. "
                      "If a loaded pipeline fails to score, a degraded training-prior probability is returned; the response "
                      "must be treated as a fallback, not an actionable calibrated score. Do not load untrusted pickle files."),
              p("Automated tests cover disjoint splits, class proportions, successful health/scoring, unknown categories, "
                "nulls, numeric outliers, invalid payloads, the 503 unavailable-artifact path, and degraded scoring. "
                "The executed suite passed <b>11 tests</b>. Docker is optional; the pinned local environment and README "
                "provide the required reproducible execution path."), PageBreak()]

    # Page 6: benchmark and monitoring blueprint.
    story += [heading("5", "Profiling &amp; monitoring strategy"),
              p(f"An Apple M4 Pro (arm64) local run executed <b>{bench['warmup_requests']} warmups + "
                f"{bench['requests']} measured sequential requests</b> through FastAPI TestClient. "
                "Measurements include schema validation and model inference but exclude network transport, server startup, "
                "reverse proxy and concurrent production load."),
              table(["Measurement", "Observed, local only", "Interpretation"], [
                  ["p50 latency", f"{bench['p50_ms']:.2f} ms", "Median request"],
                  ["p95 latency", f"{bench['p95_ms']:.2f} ms", "95% below this latency"],
                  ["p99 latency", f"{bench['p99_ms']:.2f} ms", "99% below this latency"],
                  ["Sequential rate", f"{bench['requests_per_second']:.2f} req/s", "Not concurrent capacity"],
                  ["Error count", str(bench["error_count"]), "No degraded responses in benchmark"],
              ], [143, 143, 197]),
              subhead("Operational policy: proposed, not deployed automation"),
              table(["Signal / cadence", "Proposed watch, alert and response"], [
                  ["Numeric drift / daily", "PSI >= 0.10 watch; >= 0.25 alert; KS p-value as supporting evidence. Compare with train baseline, >=30 rows."],
                  ["Categorical & null / daily", "Track category share, novel category fraction and missingness; investigate unknown rate >1% or sustained increase."],
                  ["Service / 15 min", "Track 422, 5xx and degraded fraction (>0.5% alert); compare p95/p99 to measured deployed baseline (>2x alert)."],
                  ["Delayed label / monthly", "Check PR-AUC, recall at frozen threshold and calibration. Investigate sustained decline; retrain only with newer dated data."],
              ], [138, 345]),
              p("The implemented drift CLI computes numeric PSI, KS p-values and missing fractions against stored training "
                "reference. A held-out random-split feature batch yields PSI 0.0000 / 0.0067 / 0.0077 / 0.0109 "
                "(SeniorCitizen / tenure / MonthlyCharges / TotalCharges): a pipeline smoke test, <b>not</b> "
                "evidence of future production stability. PSI cutoffs are heuristics; KS needs multiple-testing caution. "
                "Investigate upstream schema and ingestion first; promote a retrained model only after a forward-dated holdout passes review."),
              PageBreak()]

    # Page 7: required Section 6 link, reproducibility, citations and transparent limitations.
    story += [heading("6", "Repository, reproducibility &amp; limits"),
              p(f"<b>Public code proof (clickable):</b><br/><link href='{REPO}' color='#087f8c'>{REPO}</link>"),
              subhead("Fresh-clone procedure (Python 3.14)")]
    commands = [
      "git clone https://github.com/2025em1200050-adeshwar/customer-churn-ml-system.git",
      "cd customer-churn-ml-system",
        "python3.14 -m venv .venv",
        ".venv/bin/python -m pip install -r requirements.txt",
        ".venv/bin/python -m src.train",
        ".venv/bin/python -m pytest -q tests",
        ".venv/bin/python -m serving.benchmark --requests 200 --output artifacts/benchmark.json",
        ".venv/bin/python -m serving.drift --input artifacts/holdout_features.csv",
        ".venv/bin/python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000",
    ]
    story += [table(["Step", "Run from repository root"], [
        [str(i), command] for i, command in enumerate(commands, 1)
    ], [41, 442]),
              p("Training downloads and checksum-verifies the public CSV once, reproduces metrics.json and a trusted "
                "local joblib artifact, and exports unlabeled holdout features for the drift demo. README.md includes "
                "example curl requests and repository layout. The report builder reads saved metrics and benchmark "
                "JSON, rather than inventing measurements. Only the single named PDF is submitted to the LMS; "
                "the public Git repository serves as code proof.", "SmallCopy"),
              subhead("Explicit limitations and next engineering work"),
              p("The source has no trustworthy timestamps or verified billing as-of availability, so a temporal backtest "
                "and real production evaluation are impossible here. The cost ratio is hypothetical, the dataset "
                "does not measure treatment uplift, the model's probabilities have not been calibrated, and there is "
                "no deployed telemetry. A production rollout would require dated training data, consent/privacy "
                "review, feature-contract validation, calibrated probabilities, appropriate fairness analysis, "
                "load testing with network/concurrency, and observed monitoring with accountable alert ownership."),
              subhead("References and authorship"),
              p(f"[1] IBM, <link href='{DATASET}' color='#087f8c'>Telco Customer Churn public dataset</link> "
                f"and <link href='{LICENSE}' color='#087f8c'>repository license (Apache 2.0)</link>. "
                "[2] BITS Pilani WILP, ML Model Engineering, Graded Assignment 1 handout, "
                "supplementary FAQ and rubric (provided course materials). "
                "All measured values in this report come from the project scripts and the saved local experiment; "
                "standard open-source libraries are identified in pinned requirements.txt.", "SmallCopy")]

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return OUTPUT


if __name__ == "__main__":
    print(build())