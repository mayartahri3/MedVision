"""Serving monitoring.

Two views of the same events:
1. MLflow, one run per server session (experiment serving.monitoring.experiment, "cxr-serving"):
   streamed metrics (latency, findings per image, report fallbacks, review decisions, RAG refusals)
   and every `snapshot_every` cases a flag-rate table, observed vs the rate seen on the test set
   (a simple drift signal: a model flagging Effusion three times more often than at test time is
   seeing different images). A background thread does the logging so a slow tracking server never
   slows a read. If MLflow is unreachable the app keeps working and /api/monitoring says why.
2. /api/monitoring: the same indicators over the whole history, from the SQLite store.
"""
from __future__ import annotations

import json
import os
import platform
import queue
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def expected_rates(models_dir: Path, modes: list[str]) -> dict[str, dict[str, dict[str, float]]]:
    """Per mode and label: test-set share of positive / uncertain calls (eval/metrics_test.csv)."""
    import pandas as pd
    out: dict[str, dict[str, dict[str, float]]] = {}
    for m in modes:
        man = json.loads((models_dir / m / "manifest.json").read_text())
        f = models_dir / m / (man.get("metrics") or "metrics_test.csv")
        if not f.exists():
            continue
        t = pd.read_csv(f, index_col=0)
        out[m] = {lab: {"positive": float(r.get("pct_positive", np.nan)), "uncertain": float(r.get("pct_uncertain", np.nan)),
                        "auroc": float(r.get("auroc", np.nan))} for lab, r in t.iterrows()}
    return out


def _pct(xs: list[float], q: float) -> float | None:
    return float(np.percentile(xs, q)) if xs else None


def _flag_table(cases: list[dict[str, Any]], expected: dict[str, dict[str, dict[str, float]]]) -> list[dict[str, Any]]:
    """Observed positive / uncertain share per label vs test-set share (weighted by the modes used)."""
    if not cases:
        return []
    labels = [f["label"] for f in cases[0]["findings"]]
    n = len(cases)
    modes = Counter(c["mode"] for c in cases)
    rows = []
    for lab in labels:
        pos = sum(1 for c in cases for f in c["findings"] if f["label"] == lab and f["status"] == "positive") / n
        unc = sum(1 for c in cases for f in c["findings"] if f["label"] == lab and f["status"] == "uncertain") / n
        exp_pos = exp_unc = 0.0
        known = 0
        for m, k in modes.items():
            e = expected.get(m, {}).get(lab)
            if e and e["positive"] == e["positive"]:
                exp_pos += e["positive"] * k; exp_unc += e["uncertain"] * k; known += k
        exp_pos, exp_unc = (exp_pos / known, exp_unc / known) if known else (None, None)
        rows.append({"label": lab, "observed_positive": round(pos, 4), "observed_uncertain": round(unc, 4),
                     "expected_positive": None if exp_pos is None else round(exp_pos, 4),
                     "expected_uncertain": None if exp_unc is None else round(exp_unc, 4),
                     "ratio_positive": round(pos / exp_pos, 2) if exp_pos else None})
    return rows


def summarize(rows: dict[str, list[dict[str, Any]]], expected: dict) -> dict[str, Any]:
    cases, reviews, questions = rows["cases"], rows["reviews"], rows["questions"]
    pred = [c["timing"].get("predict_s") for c in cases if c["timing"].get("predict_s") is not None]
    cam = [c["timing"].get("gradcam_s") for c in cases if c["timing"].get("gradcam_s") is not None]
    rep = [c["report"] for c in cases if c["report_status"] == "ready" and c["report"].get("source")]
    rep_lat = [r["latency_s"] for r in rep if r.get("latency_s") is not None]
    viol = Counter(v["type"] for r in rep for v in (r.get("violations_first") or []))
    days: Counter = Counter(c["created_at"][:10] for c in cases)
    rev_days: Counter = Counter(r["created_at"][:10] for r in reviews)
    dec = Counter(r["decision"] for r in reviews)
    edits = [r["edit_ratio"] for r in reviews if r["decision"] == "edited" and r["edit_ratio"] is not None]
    per_image = [sum(f["status"] != "negative" for f in c["findings"]) for c in cases]
    flags = _flag_table(cases, expected)
    ratios = [f["ratio_positive"] for f in flags if f["ratio_positive"] is not None and f["expected_positive"] >= 0.01]
    return {
        "cases": len(cases),
        "by_mode": dict(Counter(c["mode"] for c in cases)),
        "per_day": [{"day": d, "cases": days[d], "reviews": rev_days.get(d, 0)} for d in sorted(days)][-30:],
        "latency": {"predict_p50": _pct(pred, 50), "predict_p95": _pct(pred, 95),
                    "gradcam_p50": _pct(cam, 50), "report_p50": _pct(rep_lat, 50), "report_p95": _pct(rep_lat, 95)},
        "findings_per_image": {"mean": float(np.mean(per_image)) if per_image else None,
                               "histogram": dict(Counter(min(x, 6) for x in per_image))},
        "flag_rates": flags,
        "drift": {"mean_positive_ratio": float(np.mean(ratios)) if ratios else None,
                  "labels_over_2x": [f["label"] for f in flags if (f["ratio_positive"] or 0) >= 2 and f["expected_positive"] and f["expected_positive"] >= 0.01],
                  "min_cases": 30, "enough_cases": len(cases) >= 30},
        "reports": {"ready": len(rep), "sources": dict(Counter(r["source"] for r in rep)),
                    "violations_first": dict(viol.most_common())},
        "reviews": {"total": len(reviews), "decisions": dict(dec),
                    "approval_rate": dec["approved"] / len(reviews) if reviews else None,
                    "edit_ratio_mean": float(np.mean(edits)) if edits else None,
                    "edit_ratios": [round(e, 3) for e in edits][-200:]},
        "rag": {"questions": len(questions),
                "refusal_rate": (sum(bool(q.get("refused")) for q in questions) / len(questions)) if questions else None,
                "latency_p50": _pct([q["latency_s"] for q in questions if q.get("latency_s") is not None], 50)},
    }


class MlflowMonitor:
    """Streams serving events to one MLflow run, from a background thread (never blocks a request)."""

    def __init__(self, cfg: dict[str, Any], data_dir: Path, expected: dict, params: dict[str, Any]):
        mcfg = cfg["serving"].get("monitoring", {})
        self.enabled = bool(mcfg.get("enabled", False))
        self.every = int(mcfg.get("snapshot_every", 10))
        self.experiment = mcfg.get("experiment", "cxr-serving")
        self.data_dir, self.expected, self.params = data_dir, expected, params
        self.run_id: str | None = None
        self.uri: str | None = None
        self.error: str | None = None
        self.q: queue.Queue = queue.Queue(maxsize=10000)
        self.n = Counter()
        self.sums: dict[str, float] = {}
        self.recent_cases: list[dict[str, Any]] = []
        self.thread = threading.Thread(target=self._loop, name="mlflow-monitor", daemon=True)
        if self.enabled:
            self.thread.start()

    # ---- public API (called from request threads)
    def emit(self, kind: str, **data: Any) -> None:
        if self.enabled:
            try:
                self.q.put_nowait((kind, data))
            except queue.Full:
                pass

    def status(self) -> dict[str, Any]:
        uri = self.uri or ""
        return {"enabled": self.enabled, "run_id": self.run_id, "experiment": self.experiment,
                "tracking": "dagshub" if "dagshub" in uri else ("local sqlite" if uri.startswith("sqlite") else uri),
                "error": self.error, "events": sum(self.n.values())}

    def stop(self, timeout: float = 10.0) -> None:
        if self.enabled and self.thread.is_alive():
            self.q.put(("stop", {}))
            self.thread.join(timeout)

    # ---- worker
    def _start_run(self):
        import mlflow
        from mlflow import MlflowClient
        self.uri = os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{(self.data_dir / 'mlflow.db').as_posix()}"
        client = MlflowClient(tracking_uri=self.uri)
        exp = client.get_experiment_by_name(self.experiment)
        if exp is None:
            kw = {} if os.getenv("MLFLOW_TRACKING_URI") else \
                {"artifact_location": (self.data_dir / "mlartifacts").resolve().as_uri()}
            exp_id = client.create_experiment(self.experiment, **kw)
        else:
            exp_id = exp.experiment_id
        name = "serving-" + datetime.now().strftime("%Y%m%d-%H%M")
        run = client.create_run(exp_id, run_name=name, tags={
            "type": "serving", "host": platform.node(), "mlflow.note.content":
            "Serving session of the CXR Assistant API: latency, findings per image, flag rates vs test set "
            "(drift), report generation and radiologist reviews. Snapshots in monitoring/."})
        for k, v in self.params.items():
            client.log_param(run.info.run_id, k, str(v)[:500])
        self.client, self.run_id = client, run.info.run_id
        _ = mlflow  # imported for side effects (env config)

    def _log(self, metrics: dict[str, float], step: int) -> None:
        from mlflow.entities import Metric
        ts = int(time.time() * 1000)
        ms = [Metric(k, float(v), ts, step) for k, v in metrics.items() if v is not None and v == v]
        if ms:
            self.client.log_batch(self.run_id, metrics=ms)

    def _rate(self, key: str, hit: bool) -> float:
        self.sums[key] = self.sums.get(key, 0.0) + float(hit)
        self.sums[key + "_n"] = self.sums.get(key + "_n", 0.0) + 1
        return self.sums[key] / self.sums[key + "_n"]

    def _snapshot(self) -> None:
        flags = _flag_table(self.recent_cases, self.expected)
        if not flags:
            return
        lines = ["label,observed_positive,expected_positive,ratio_positive,observed_uncertain,expected_uncertain"]
        lines += [f"{f['label']},{f['observed_positive']},{f['expected_positive']},{f['ratio_positive']},"
                  f"{f['observed_uncertain']},{f['expected_uncertain']}" for f in flags]
        self.client.log_text(self.run_id, "\n".join(lines), "monitoring/flag_rates.csv")
        snap = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cases": len(self.recent_cases),
                "counts": dict(self.n), "flag_rates": flags}
        self.client.log_text(self.run_id, json.dumps(snap, indent=2), "monitoring/snapshot.json")
        ratios = [f["ratio_positive"] for f in flags if f["ratio_positive"] and (f["expected_positive"] or 0) >= 0.01]
        metrics = {f"positive_rate/{f['label']}": f["observed_positive"] for f in flags}
        metrics["drift/mean_positive_ratio"] = float(np.mean(ratios)) if ratios else None
        self._log(metrics, self.n["case"])

    def _handle(self, kind: str, d: dict[str, Any]) -> None:
        self.n[kind] += 1
        step = self.n[kind]
        if kind == "case":
            st = [f["status"] for f in d["findings"]]
            self.recent_cases.append({"mode": d["mode"], "findings": d["findings"]})
            self.recent_cases = self.recent_cases[-1000:]
            self._log({"latency/predict_s": d["timing"].get("predict_s"), "latency/gradcam_s": d["timing"].get("gradcam_s"),
                       "findings/positive_per_image": st.count("positive"),
                       "findings/uncertain_per_image": st.count("uncertain"),
                       "input/mean_intensity": d["timing"].get("input_mean"),
                       "input/std_intensity": d["timing"].get("input_std"),
                       "cases/total": step, f"cases/{d['mode']}": self.n["case_" + d["mode"]] + 1}, step)
            self.n["case_" + d["mode"]] += 1
            if step % self.every == 0:
                self._snapshot()
        elif kind == "report":
            src = d.get("source") or "failed"
            self._log({"report/latency_s": d.get("latency_s"),
                       "report/violations_first": d.get("violations"),
                       "report/fallback_rate": self._rate("fallback", src == "template_fallback"),
                       "report/retry_rate": self._rate("retry", src == "llm_after_retry"),
                       "report/failed_rate": self._rate("failed", src == "failed")}, step)
        elif kind == "review":
            dec = d["decision"]
            self._log({"review/approval_rate": self._rate("approved", dec == "approved"),
                       "review/edit_rate": self._rate("edited", dec == "edited"),
                       "review/rejection_rate": self._rate("rejected", dec == "rejected"),
                       "review/edit_ratio": d.get("edit_ratio") if dec == "edited" else None}, step)
        elif kind == "question":
            self._log({"rag/refusal_rate": self._rate("refused", bool(d.get("refused"))),
                       "rag/latency_s": d.get("latency_s")}, step)

    def _loop(self) -> None:
        try:
            self._start_run()
        except Exception as e:
            self.error = f"monitoring disabled: {e}"
            self.enabled = False
            return
        while True:
            kind, d = self.q.get()
            if kind == "stop":
                break
            try:
                self._handle(kind, d)
            except Exception as e:  # keep serving; report the last error
                self.error = f"{kind}: {e}"
        try:
            self._snapshot()
            self.client.set_terminated(self.run_id)
        except Exception as e:
            self.error = str(e)
