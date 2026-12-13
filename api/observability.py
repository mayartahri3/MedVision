"""Production observability: Prometheus metrics, structured JSON logs and the prediction log.

- /metrics (Prometheus): HTTP traffic, prediction and report latency, findings by status, input
  warnings, report sources, review decisions, errors, and drift gauges (flag rate per finding
  divided by its test-set rate), recomputed at most every 30 s from the case store.
- JSON logs on stdout (one object per line), so `docker logs` can be shipped to any log stack.
- data/serving/logs/predictions.jsonl: one line per prediction with every probability and status,
  the input statistics and the model version. It is the "current" data of the Evidently drift report.
"""
from __future__ import annotations

import json
import logging
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

REG = CollectorRegistry()
LAT = (0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 13, 20, 30, 60)

HTTP_REQUESTS = Counter("cxr_http_requests_total", "HTTP requests", ["method", "route", "status"], registry=REG)
HTTP_LATENCY = Histogram("cxr_http_request_duration_seconds", "HTTP request duration", ["route"], buckets=LAT, registry=REG)
PREDICTIONS = Counter("cxr_predictions_total", "Images analysed", ["mode"], registry=REG)
PREDICT_LATENCY = Histogram("cxr_prediction_latency_seconds", "Model inference time per image", ["mode"], buckets=LAT, registry=REG)
GRADCAM_LATENCY = Histogram("cxr_gradcam_latency_seconds", "Grad-CAM time per image", buckets=LAT, registry=REG)
FINDINGS = Counter("cxr_findings_total", "Findings by status", ["finding", "status"], registry=REG)
INPUT_WARNINGS = Counter("cxr_input_warnings_total", "Images flagged as unlike the training data", registry=REG)
REPORTS = Counter("cxr_reports_total", "Draft reports by source", ["source"], registry=REG)
REPORT_LATENCY = Histogram("cxr_report_latency_seconds", "Draft report generation time", buckets=LAT, registry=REG)
REVIEWS = Counter("cxr_reviews_total", "Radiologist decisions", ["decision"], registry=REG)
QUESTIONS = Counter("cxr_rag_questions_total", "Reference questions", ["refused"], registry=REG)
ERRORS = Counter("cxr_errors_total", "Errors by stage", ["stage"], registry=REG)
ALERTS = Counter("cxr_alerts_received_total", "Alerts received from Alertmanager", ["alertname", "status"], registry=REG)
DRIFT_RATIO = Gauge("cxr_drift_flag_ratio", "Flag rate / test-set rate per finding", ["finding"], registry=REG)
DRIFT_MEAN = Gauge("cxr_drift_mean_flag_ratio", "Mean flag-rate ratio over findings (test-set rate >= 1%)", registry=REG)
DRIFT_CASES = Gauge("cxr_drift_cases", "Images in the drift window", registry=REG)
MODEL_INFO = Gauge("cxr_model_info", "Served model (value 1)", ["mode", "model", "version"], registry=REG)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "level": record.levelname,
               "logger": record.name, "msg": record.getMessage()}
        out.update(getattr(record, "fields", {}))
        if record.exc_info:
            out["error"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    log = logging.getLogger("cxr")
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(JsonFormatter())
        log.addHandler(h)
        log.setLevel(level)
        log.propagate = False
    return log


def event(log: logging.Logger, msg: str, **fields: Any) -> None:
    log.info(msg, extra={"fields": fields})


class PredictionLog:
    """Append-only JSONL of predictions (thread-safe)."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, record: dict[str, Any]) -> None:
        line = json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}, default=str)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


class DriftGauges:
    """Refreshes the drift gauges from the monitoring summary, at most every `ttl` seconds."""

    def __init__(self, summary_fn: Callable[[], dict[str, Any]], ttl: float = 30.0):
        self.summary_fn, self.ttl, self._at = summary_fn, ttl, 0.0

    def refresh(self) -> None:
        if time.time() - self._at < self.ttl:
            return
        self._at = time.time()
        try:
            s = self.summary_fn()
        except Exception:
            return
        DRIFT_CASES.set(s.get("cases", 0))
        for f in s.get("flag_rates", []):
            if f.get("ratio_positive") is not None:
                DRIFT_RATIO.labels(finding=f["label"]).set(f["ratio_positive"])
        m = s.get("drift", {}).get("mean_positive_ratio")
        DRIFT_MEAN.set(m if m is not None else 0)


def metrics_payload(drift: DriftGauges | None) -> bytes:
    if drift:
        drift.refresh()
    return generate_latest(REG)
