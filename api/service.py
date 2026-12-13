"""Application services: models, report generation (background), knowledge assistant, storage."""
from __future__ import annotations

import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import cv2

from api import observability as obs
from api.db import DB
from api.monitoring import MlflowMonitor, expected_rates, summarize
from cxr.config import PROJECT_ROOT, load_config
from cxr.inference import DISCLAIMER
from cxr.llm import LLMError, make_llm
from cxr.report.case import build_case
from cxr.report.generator import ReportGenerator
from cxr.serving.predictor import ServingPredictor, heatmap_rgba

ALLOWED = {".png", ".jpg", ".jpeg", ".dcm", ".dicom"}


def _path(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else PROJECT_ROOT / q


def check_input(content: bytes, ext: str, findings: list[dict[str, Any]]) -> list[str]:
    """Plain-language reasons why an image may not look like the NIH frontal X-rays the model learned from."""
    import numpy as np
    notes = []
    if ext in (".jpg", ".jpeg"):
        notes.append("compressed JPG image (hospital X-rays are usually DICOM or PNG)")
    if ext not in (".dcm", ".dicom"):
        img = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is not None:
            h, w = img.shape[:2]
            if min(h, w) < 512:
                notes.append(f"low resolution ({w} x {h} pixels)")
            if not 0.75 <= w / h <= 1.33:
                notes.append("unusual proportions, the image may be cropped")
            if img.ndim == 3 and img.shape[2] >= 3:
                b, g, r = (img[..., i].astype(np.int16) for i in range(3))
                if max(np.abs(b - g).mean(), np.abs(g - r).mean()) > 3:
                    notes.append("colour image, X-rays are greyscale (screenshot or annotated figure?)")
    pos = sum(f["status"] == "positive" for f in findings)
    if pos >= 5:
        notes.append(f"{pos} findings flagged at once, which is common with images unlike the training data")
    return notes


class _UnavailableLLM:
    """Stand-in when no API key is configured: the report generator falls back to its template."""

    def __init__(self, reason: str):
        self.reason, self.model = reason, "unavailable"

    def chat(self, *a, **k):
        raise LLMError(self.reason)


class Services:
    def __init__(self, config_path: str | None = None):
        self.cfg = load_config(config_path or os.getenv("CXR_CONFIG"))
        s = self.cfg["serving"]
        self.models_dir = _path(os.getenv("CXR_MODELS_DIR", s["models_dir"]))
        self.data_dir = _path(os.getenv("CXR_SERVING_DIR", s["data_dir"]))
        self.cases_dir = self.data_dir / "cases"
        self.cases_dir.mkdir(parents=True, exist_ok=True)
        self.db = DB(self.data_dir / "cxr.db")
        self.modes = [m for m in ("ensemble", "fast") if (self.models_dir / m / "manifest.json").exists()]
        self.default_mode = s["default_mode"] if s["default_mode"] in self.modes else (self.modes or [None])[0]
        self._predictors: dict[str, ServingPredictor] = {}
        self._lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=s["report_workers"], thread_name_prefix="report")
        self.llm_error = None
        try:
            self.report_llm = make_llm(self.cfg, "report")
            self.rag_llm = make_llm(self.cfg, "rag")
        except LLMError as e:
            self.llm_error = str(e)
            self.report_llm = self.rag_llm = _UnavailableLLM(str(e))
        self.reporter = ReportGenerator(self.report_llm, self.cfg)
        self.manifests = {m: json.loads((self.models_dir / m / "manifest.json").read_text()) for m in self.modes}
        self.expected = expected_rates(self.models_dir, self.modes)
        self.monitor = MlflowMonitor(self.cfg, self.data_dir, self.expected, params={
            **{f"model.{m}": man["name"] for m, man in self.manifests.items()},
            **{f"registry.{m}": f"{man['registry']['name']} v{man['registry']['version']}"
               for m, man in self.manifests.items() if man.get("registry")},
            "llm": f"{self.cfg['llm']['provider']}:{self.cfg['llm']['model']}"})
        self.log = obs.setup_logging()
        self.predlog = obs.PredictionLog(self.data_dir / "logs" / "predictions.jsonl")
        self.drift = obs.DriftGauges(lambda: summarize(self.db.monitoring_rows(limit=500), self.expected))
        self.alerts: list[dict[str, Any]] = []
        for m, man in self.manifests.items():
            obs.MODEL_INFO.labels(mode=m, model=man["name"],
                                  version=(man.get("registry") or {}).get("version", "run")).set(1)
        obs.event(self.log, "service started", modes=self.modes,
                  models={m: (man.get("registry") or {}).get("uri", man["name"]) for m, man in self.manifests.items()})
        self.kb = None
        self.kb_error = None
        try:
            from cxr.rag.assistant import KnowledgeAssistant
            from cxr.rag.index import HybridIndex
            self.kb = KnowledgeAssistant(HybridIndex.load(_path(self.cfg["rag"]["index_dir"])), self.rag_llm, self.cfg)
        except Exception as e:  # no index built yet
            self.kb_error = f"knowledge base not available: {e}"

    # ---- models
    def predictor(self, mode: str | None) -> ServingPredictor:
        mode = mode or self.default_mode
        if mode not in self.modes:
            raise ValueError(f"mode '{mode}' not available (have {self.modes}); run scripts/fetch_serving_models.py")
        with self._lock:
            if mode not in self._predictors:
                self._predictors[mode] = ServingPredictor(self.models_dir / mode)
        return self._predictors[mode]

    def _metrics_table(self, mode: str) -> list[dict[str, Any]]:
        import pandas as pd
        man = self.manifests[mode]
        f = self.models_dir / mode / (man.get("metrics") or "metrics_test.csv")
        if not f.exists():
            return []
        cal = json.loads((self.models_dir / mode / man["calibration"]).read_text()).get("per_label", {})
        t = pd.read_csv(f, index_col=0)
        keep = [c for c in ("n_pos", "auroc", "auroc_ci_low", "auroc_ci_high", "auprc", "sens_positive", "spec_positive",
                            "ppv_positive", "sens_not_negative", "npv_negative", "pct_positive", "pct_uncertain",
                            "ece_calibrated") if c in t]
        rows = []
        for lab, r in t[keep].iterrows():
            row = {"label": lab, **{k: (None if v != v else float(v)) for k, v in r.items()}}
            row["low_support"] = bool(cal.get(lab, {}).get("low_support", False))
            row["t_low"], row["t_high"] = cal.get(lab, {}).get("t_low"), cal.get(lab, {}).get("t_high")
            rows.append(row)
        return rows

    def info(self) -> dict[str, Any]:
        modes = {}
        for m, man in self.manifests.items():
            modes[m] = {"name": man["name"], "members": [x["experiment"] for x in man["members"]],
                        "test_auroc": man.get("test_mean_auroc"), "val_auroc": man.get("val_mean_auroc"),
                        "run_id": man.get("run_id"), "registry": man.get("registry"),
                        "per_label": self._metrics_table(m)}
        kb = self.kb.index.meta if self.kb else None
        covered: list[str] = []
        if self.kb:
            import yaml

            from cxr.rag.assistant import RETRIEVAL_EXPANSION
            man = yaml.safe_load(_path(self.cfg["rag"]["manifest"]).read_text())
            covered = sorted({l for src in man["sources"] for l in src.get("labels", [])} | set(RETRIEVAL_EXPANSION))
        return {"modes": modes, "default_mode": self.default_mode, "disclaimer": DISCLAIMER,
                "llm": {"provider": self.cfg["llm"]["provider"], "model": self.cfg["llm"]["model"],
                        "available": self.llm_error is None, "error": self.llm_error},
                "knowledge_base": {"available": self.kb is not None, "error": self.kb_error,
                                   "covered_labels": covered,
                                   **({"n_docs": kb["n_docs"], "n_chunks": kb["n_chunks"]} if kb else {})},
                "focus_labels": self.cfg["labels"]["focus"],
                "band": self.cfg["eval"]["band"]}

    def monitoring(self) -> dict[str, Any]:
        return {**summarize(self.db.monitoring_rows(), self.expected), "mlflow": self.monitor.status()}

    # ---- cases
    def create_case(self, filename: str, content: bytes, mode: str | None) -> dict[str, Any]:
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED:
            raise ValueError(f"unsupported file type {ext}; use PNG, JPG or DICOM")
        if len(content) > self.cfg["serving"]["max_upload_mb"] * 1024 * 1024:
            raise ValueError("file too large")
        pred = self.predictor(mode)
        case_id = uuid.uuid4().hex[:12]
        d = self.cases_dir / case_id
        d.mkdir(parents=True)
        src = d / f"original{ext}"
        src.write_bytes(content)
        try:
            result = pred.predict(src)
        except Exception as e:
            import shutil
            shutil.rmtree(d, ignore_errors=True)
            obs.ERRORS.labels(stage="predict").inc()
            obs.event(self.log, "prediction failed", filename=filename, error=str(e))
            raise ValueError(f"could not read the image: {e}") from e
        cv2.imwrite(str(d / "image.png"), result["image"])
        result["timing"]["input_mean"] = round(float(result["image"].mean()) / 255, 4)
        result["timing"]["input_std"] = round(float(result["image"].std()) / 255, 4)
        result["timing"]["input_check"] = check_input(content, ext, result["findings"])
        for lab, cam in result["heatmaps"].items():
            cv2.imwrite(str(d / f"heatmap_{lab}.png"), heatmap_rgba(cam))
        case = build_case(result["findings"], self.cfg, heatmaps=result["heatmaps"], label_auroc=pred.label_auroc,
                          study={"model": pred.name, "image": filename})
        record = {"id": case_id, "filename": filename, "mode": mode or self.default_mode, "model": pred.name,
                  "findings": result["findings"], "case": case, "heatmaps": sorted(result["heatmaps"]),
                  "timing": result["timing"]}
        self.db.insert_case(record)
        self.monitor.emit("case", mode=record["mode"], findings=result["findings"], timing=result["timing"])
        self._observe_prediction(case_id, record, pred)
        self.queue_report(case_id)
        return self.get_case(case_id)

    def queue_report(self, case_id: str) -> None:
        self.db.set_report(case_id, "pending", None, None)
        self.executor.submit(self._generate_report, case_id)

    def _observe_prediction(self, case_id: str, record: dict[str, Any], pred: ServingPredictor) -> None:
        t, mode = record["timing"], record["mode"]
        obs.PREDICTIONS.labels(mode=mode).inc()
        obs.PREDICT_LATENCY.labels(mode=mode).observe(t["predict_s"])
        obs.GRADCAM_LATENCY.observe(t.get("gradcam_s", 0))
        for f in record["findings"]:
            obs.FINDINGS.labels(finding=f["label"], status=f["status"]).inc()
        if t.get("input_check"):
            obs.INPUT_WARNINGS.inc()
        version = (self.manifests.get(mode, {}).get("registry") or {}).get("version")
        self.predlog.write({"case_id": case_id, "mode": mode, "model": pred.name, "model_version": version,
                            "predict_s": t["predict_s"], "input_mean": t.get("input_mean"), "input_std": t.get("input_std"),
                            "input_warnings": t.get("input_check", []),
                            "probs": {f["label"]: round(f["probability"], 5) for f in record["findings"]},
                            "status": {f["label"]: f["status"] for f in record["findings"]}})
        obs.event(self.log, "prediction", case_id=case_id, mode=mode, model_version=version, predict_s=t["predict_s"],
                  flagged=[f["label"] for f in record["findings"] if f["status"] == "positive"],
                  input_warnings=len(t.get("input_check", [])))

    # ---- alerts (Alertmanager webhook) -> continuous training
    def handle_alerts(self, payload: dict[str, Any]) -> dict[str, Any]:
        triggered = None
        for a in payload.get("alerts", []):
            name, status = a.get("labels", {}).get("alertname", "unknown"), a.get("status", payload.get("status", ""))
            obs.ALERTS.labels(alertname=name, status=status).inc()
            item = {"alertname": name, "status": status, "severity": a.get("labels", {}).get("severity"),
                    "summary": a.get("annotations", {}).get("summary"), "startsAt": a.get("startsAt")}
            self.alerts = ([item] + self.alerts)[:50]
            obs.event(self.log, "alert", **item)
            if status == "firing" and a.get("labels", {}).get("action") == "retrain":
                triggered = self.trigger_retraining(reason=f"alert {name}")
        return {"received": len(payload.get("alerts", [])), "retraining": triggered}

    def trigger_retraining(self, reason: str) -> dict[str, Any]:
        """Start the Prefect continuous-training deployment (REST API), with a cooldown."""
        import time

        import httpx
        url = os.getenv("PREFECT_API_URL")
        dep = os.getenv("CXR_CT_DEPLOYMENT", "continuous-training/ct-local")
        cooldown = float(os.getenv("CXR_CT_COOLDOWN_H", "6")) * 3600
        stamp = self.data_dir / "last_retraining_trigger.json"
        last = json.loads(stamp.read_text()).get("at", 0) if stamp.exists() else 0
        if not url:
            return {"started": False, "why": "PREFECT_API_URL not set"}
        if time.time() - last < cooldown:
            return {"started": False, "why": "cooldown"}
        try:
            flow, name = dep.split("/", 1)
            d = httpx.get(f"{url}/deployments/name/{flow}/{name}", timeout=10).raise_for_status().json()
            run = httpx.post(f"{url}/deployments/{d['id']}/create_flow_run", timeout=10,
                             json={"parameters": {"trigger": reason}}).raise_for_status().json()
        except Exception as e:
            obs.ERRORS.labels(stage="retraining_trigger").inc()
            return {"started": False, "why": str(e)}
        stamp.write_text(json.dumps({"at": time.time(), "flow_run": run.get("id"), "reason": reason}))
        obs.event(self.log, "retraining triggered", reason=reason, flow_run=run.get("id"))
        return {"started": True, "flow_run": run.get("id")}

    def _generate_report(self, case_id: str) -> None:
        c = self.db.get_case(case_id)
        try:
            r = self.reporter.generate(c["case"])
            payload = {k: v for k, v in r.to_dict().items() if k != "case"}
            self.db.set_report(case_id, "ready", payload, r.markdown)
            obs.REPORTS.labels(source=payload.get("source") or "unknown").inc()
            if payload.get("latency_s") is not None:
                obs.REPORT_LATENCY.observe(payload["latency_s"])
            self.monitor.emit("report", source=payload.get("source"), latency_s=payload.get("latency_s"),
                              violations=len(payload.get("violations_first") or []))
        except Exception as e:
            self.db.set_report(case_id, "failed", {"error": str(e)}, None)
            self.monitor.emit("report", source=None)
            obs.REPORTS.labels(source="failed").inc()
            obs.ERRORS.labels(stage="report").inc()
            obs.event(self.log, "report failed", case_id=case_id, error=str(e))

    def get_case(self, case_id: str) -> dict[str, Any] | None:
        return self.db.get_case(case_id)

    def ask(self, case_id: str | None, question: str) -> dict[str, Any]:
        if self.kb is None:
            raise RuntimeError(self.kb_error or "knowledge base not available")
        if self.llm_error:
            raise RuntimeError(f"LLM not configured: {self.llm_error}")
        case = self.db.get_case(case_id)["case"] if case_id else None
        a = self.kb.ask(question, case).to_dict()
        for s in a["sources"]:
            s.pop("labels", None)
        self.db.add_question(case_id, question, a)
        self.monitor.emit("question", refused=a.get("refused"), latency_s=a.get("latency_s"))
        obs.QUESTIONS.labels(refused=str(bool(a.get("refused"))).lower()).inc()
        return a

    def review(self, case_id: str, decision: str, final_md: str | None, comment: str | None,
               reviewer: str | None) -> dict[str, Any]:
        c = self.db.get_case(case_id)
        ai_md = c.get("report_md")
        final = final_md if decision == "edited" else (ai_md if decision == "approved" else final_md)
        ratio = None
        if ai_md and final:
            ratio = round(1 - SequenceMatcher(None, ai_md, final).ratio(), 4)
        self.db.add_review(case_id, decision, reviewer, comment, ai_md, final, ratio)
        self.monitor.emit("review", decision=decision, edit_ratio=ratio)
        obs.REVIEWS.labels(decision=decision).inc()
        obs.event(self.log, "review", case_id=case_id, decision=decision, edit_ratio=ratio)
        return self.db.get_case(case_id)
