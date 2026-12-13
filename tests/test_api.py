"""Phase 4 tests - FastAPI backend with a tiny untrained model, mock LLM and fixture knowledge base."""
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from cxr.config import load_config  # noqa: E402
from cxr.models.factory import build_model, save_checkpoint  # noqa: E402
from cxr.serving.predictor import ServingPredictor, heatmap_rgba  # noqa: E402

CFG = load_config()
LABELS = CFG["labels"]["nih"] + list(CFG["labels"]["derived"])
FIX = ROOT / "tests" / "fixtures" / "knowledge"


def _mode_dir(root: Path, members: list[str]) -> Path:
    """A serving directory like scripts/fetch_serving_models.py writes, with untrained networks."""
    torch.manual_seed(0)
    per_label = {l: {"platt_a": 1.0, "platt_b": 0.0, "t_low": 0.3, "t_high": 0.6, "threshold": 0.5,
                     "val_prevalence": 0.05, "low_support": l == "Hernia", "n_val_positives": 500}
                 for l in LABELS}
    entries = []
    for name in members:
        arch = name.split("_")[0] if not name.startswith("efficientnet") else "efficientnet_b0"
        cfg = {"model": {"name": arch, "dropout": 0.0},
               "preprocess": {"image_size": 96, "cache_size": 128, "normalization": "imagenet", "in_channels": 3}}
        save_checkpoint(root / name / "best.pt", build_model(arch, len(LABELS), pretrained=False), cfg, LABELS, 1, {})
        (root / name / "calibration.json").write_text(json.dumps({"tta": False, "per_label": per_label}))
        entries.append({"experiment": name, "checkpoint": f"{name}/best.pt", "calibration": f"{name}/calibration.json"})
    (root / "calibration.json").write_text(json.dumps({"per_label": per_label}))
    import pandas as pd
    pd.DataFrame({"n_pos": 50, "auroc": 0.8, "auroc_ci_low": 0.75, "auroc_ci_high": 0.85, "pct_positive": 0.1,
                  "pct_uncertain": 0.2}, index=LABELS).to_csv(root / "metrics_test.csv")
    (root / "manifest.json").write_text(json.dumps({"name": "+".join(members), "members": entries,
                                                    "calibration": "calibration.json", "metrics": "metrics_test.csv",
                                                    "test_mean_auroc": 0.5}))
    return root


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    _mode_dir(tmp / "models" / "ensemble", ["densenet121_t", "resnet50_t"])
    _mode_dir(tmp / "models" / "fast", ["densenet121_t"])
    # fixture knowledge base
    from cxr.rag.index import HybridIndex, chunk_documents
    from cxr.rag.ingest import ingest_all
    kb = tmp / "kb"
    (kb / "raw").mkdir(parents=True)
    for f in FIX.glob("fx-*.html"):
        shutil.copy(f, kb / "raw" / f.name)
    (kb / "sources.yaml").write_text(yaml.safe_dump({"defaults": {"license": "CC BY-NC-ND 4.0"}, "sources": [
        {"doc_id": d, "title": d, "url": f"https://example.org/{d}", "labels": []}
        for d in ["fx-effusion", "fx-pneumothorax"]]}))
    cfg = json.loads(json.dumps(CFG))
    cfg["rag"].update(manifest="sources.yaml", docs_dir="docs", raw_dir="raw", embedder="tfidf")
    ingest_all(cfg, kb)
    HybridIndex.build(chunk_documents(kb / "docs", 180, 40), "tfidf").save(kb / "index")
    # config: mock LLM, test directories
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
    cfg["llm"]["provider"] = "mock"
    cfg["rag"]["index_dir"] = str(kb / "index")
    cfg["serving"].update(models_dir=str(tmp / "models"), data_dir=str(tmp / "serving"))
    (tmp / "config.yaml").write_text(yaml.safe_dump(cfg))
    img = np.full((300, 300), 40, np.uint8)
    cv2.ellipse(img, (100, 150), (50, 100), 0, 0, 360, 170, -1)
    cv2.ellipse(img, (200, 150), (50, 100), 0, 0, 360, 170, -1)
    cv2.imwrite(str(tmp / "cxr.png"), img)

    import os
    os.environ["CXR_CONFIG"] = str(tmp / "config.yaml")
    from fastapi.testclient import TestClient

    from api.main import app
    with TestClient(app) as c:
        c.image = tmp / "cxr.png"
        yield c
    os.environ.pop("CXR_CONFIG", None)


def _upload(client, mode="fast"):
    r = client.post("/api/cases", files={"file": ("cxr.png", client.image.read_bytes(), "image/png")},
                    data={"mode": mode})
    assert r.status_code == 200, r.text
    return r.json()


def _wait_report(client, cid):
    for _ in range(100):
        c = client.get(f"/api/cases/{cid}").json()
        if c["report_status"] != "pending":
            return c
        time.sleep(0.1)
    raise AssertionError("report never finished")


def test_predictor_ensemble_and_heatmap(tmp_path):
    p = ServingPredictor(_mode_dir(tmp_path, ["densenet121_t", "resnet50_t"]), "cpu")
    img = tmp_path / "x.png"
    cv2.imwrite(str(img), np.random.default_rng(0).integers(0, 255, (200, 200), np.uint8))
    r = p.predict(img)
    assert len(r["findings"]) == len(LABELS)
    assert {f["status"] for f in r["findings"]} <= {"positive", "uncertain", "negative"}
    for f in r["findings"]:
        assert 0 <= f["probability"] <= 1
        expected = "positive" if f["probability"] >= 0.6 else "uncertain" if f["probability"] >= 0.3 else "negative"
        assert f["status"] == expected
    flagged = {f["label"] for f in r["findings"] if f["status"] != "negative"}
    assert set(r["heatmaps"]) == flagged
    assert r["image"].shape == (512, 512)
    for cam in r["heatmaps"].values():
        rgba = heatmap_rgba(cam)
        assert rgba.shape == (512, 512, 4) and rgba.dtype == np.uint8


def test_health_and_models(client):
    assert client.get("/health").json()["modes"] == ["ensemble", "fast"]
    info = client.get("/api/models").json()
    assert info["default_mode"] == "ensemble"
    assert info["modes"]["ensemble"]["members"] == ["densenet121_t", "resnet50_t"]
    assert info["knowledge_base"]["available"] and info["llm"]["available"]
    cov = info["knowledge_base"]["covered_labels"]
    assert "Lung_Opacity" in cov and "Infiltration" in cov and "Pleural_Thickening" not in cov
    assert "not a medical device" in info["disclaimer"].lower()


def test_case_lifecycle(client):
    c = _upload(client, "ensemble")
    assert c["mode"] == "ensemble" and len(c["findings"]) == len(LABELS)
    assert client.get(f"/api/cases/{c['id']}/image").headers["content-type"] == "image/png"
    for lab in c["heatmaps"]:
        assert client.get(f"/api/cases/{c['id']}/heatmaps/{lab}").status_code == 200
    assert client.get(f"/api/cases/{c['id']}/heatmaps/NotALabel").status_code == 404
    c = _wait_report(client, c["id"])
    assert c["report_status"] == "ready"
    assert "AI-generated" in c["report_md"] and c["report"]["source"] in {"llm", "llm_after_retry", "template_fallback"}
    assert "raw_responses" in c["report"]


def test_review_edit_ratio_and_stats(client):
    c = _wait_report(client, _upload(client)["id"])
    r = client.post(f"/api/cases/{c['id']}/review", json={"decision": "edited"})
    assert r.status_code == 422                                     # edited without text
    final = c["report_md"] + "\n\nAddendum by the radiologist."
    r = client.post(f"/api/cases/{c['id']}/review", json={"decision": "edited", "final_report": final,
                                                         "reviewer": "dr x", "comment": "added addendum"}).json()
    rv = r["reviews"][-1]
    assert rv["decision"] == "edited" and 0 < rv["edit_ratio"] < 0.2 and rv["final_report_md"] == final
    c2 = _wait_report(client, _upload(client)["id"])
    rv2 = client.post(f"/api/cases/{c2['id']}/review", json={"decision": "approved"}).json()["reviews"][-1]
    assert rv2["edit_ratio"] == 0 and rv2["final_report_md"] == c2["report_md"]
    s = client.get("/api/stats").json()
    assert s["reviewed"] >= 2 and s["decisions"]["edited"] >= 1 and s["decisions"]["approved"] >= 1
    csv = client.get("/api/feedback.csv")
    assert csv.status_code == 200 and "edit_ratio" in csv.text.splitlines()[0]
    rows = client.get("/api/cases").json()
    assert any(x["decision"] == "edited" for x in rows)


def test_ask_cites_and_refuses(client):
    c = _upload(client)
    a = client.post(f"/api/cases/{c['id']}/ask", json={"question": "What is a pleural effusion?"}).json()
    assert not a["refused"] and a["citations"] and a["citations"][0]["license"] == "CC BY-NC-ND 4.0"
    r = client.post("/api/ask", json={"question": "How do I reset a Wi-Fi router?"}).json()
    assert r["refused"] and not r["citations"]
    assert len(client.get(f"/api/cases/{c['id']}").json()["questions"]) == 1


def test_rejects_bad_input(client):
    assert client.post("/api/cases", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 400
    assert client.post("/api/cases", files={"file": ("x.png", b"not an image", "image/png")}).status_code == 400
    bad_mode = client.post("/api/cases", files={"file": ("cxr.png", client.image.read_bytes(), "image/png")},
                           data={"mode": "turbo"})
    assert bad_mode.status_code == 400
    assert client.get("/api/cases/doesnotexist").status_code == 404
    assert client.post("/api/cases/doesnotexist/ask", json={"question": "anything?"}).status_code == 404


# ---------------------------------------------------------------- MLflow: monitoring, registry, run pages
def test_monitoring_endpoint_and_mlflow_run(client):
    _wait_report(client, _upload(client)["id"])
    m = client.get("/api/monitoring").json()
    assert m["cases"] >= 1 and len(m["flag_rates"]) == len(LABELS)
    fr = {f["label"]: f for f in m["flag_rates"]}
    assert fr["Effusion"]["expected_positive"] is not None          # from metrics_test.csv when present
    assert m["mlflow"]["enabled"] and m["mlflow"]["run_id"] and m["mlflow"]["error"] is None
    assert m["latency"]["predict_p50"] is not None and sum(m["reports"]["sources"].values()) >= 1
    info = client.get("/api/models").json()
    assert len(info["modes"]["fast"]["per_label"]) == len(LABELS) and "band" in info


def test_summarize_flags_drift():
    from api.monitoring import summarize
    findings = lambda st: [{"label": "Effusion", "status": st}, {"label": "Mass", "status": "negative"}]  # noqa: E731
    cases = [{"created_at": "2026-12-01T10:00:00+00:00", "mode": "fast", "findings": findings("positive"),
              "timing": {"predict_s": 0.5, "gradcam_s": 0.1}, "report_status": "ready",
              "report": {"source": "llm", "latency_s": 2.0, "violations_first": []}} for _ in range(40)]
    expected = {"fast": {"Effusion": {"positive": 0.1, "uncertain": 0.2, "auroc": 0.9},
                         "Mass": {"positive": 0.05, "uncertain": 0.1, "auroc": 0.8}}}
    s = summarize({"cases": cases, "reviews": [{"created_at": "2026-12-01", "decision": "edited", "edit_ratio": 0.2}],
                   "questions": [{"refused": True, "latency_s": 1.0}]}, expected)
    eff = next(f for f in s["flag_rates"] if f["label"] == "Effusion")
    assert eff["observed_positive"] == 1.0 and eff["ratio_positive"] == 10.0
    assert s["drift"]["labels_over_2x"] == ["Effusion"] and s["drift"]["enough_cases"]
    assert s["reviews"]["edit_ratio_mean"] == 0.2 and s["rag"]["refusal_rate"] == 1.0


def test_registry_roundtrip(tmp_path, monkeypatch):
    import mlflow
    import pandas as pd
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    exp = mlflow.create_experiment("t", artifact_location=(tmp_path / "art").as_uri())
    bundle = _mode_dir(tmp_path / "bundle", ["densenet121_t"])
    from cxr.serving.mlflow_model import CXRServingModel, signature
    with mlflow.start_run(experiment_id=exp):
        mlflow.pyfunc.log_model(name="serving_model", python_model=CXRServingModel(), artifacts={"bundle": str(bundle)},
                                code_paths=[str(ROOT / "src" / "cxr")], signature=signature(LABELS),
                                registered_model_name="cxr-test", pip_requirements=["torch"])
    client_ = mlflow.MlflowClient()
    client_.set_registered_model_alias("cxr-test", "champion", "1")
    sys.path.insert(0, str(ROOT / "scripts"))
    from fetch_serving_models import fetch_registered
    got = fetch_registered("fast", "cxr-test", "champion", tmp_path / "models")
    assert got["registry"] == {"name": "cxr-test", "version": "1", "alias": "champion", "uri": "models:/cxr-test@champion"}
    assert (tmp_path / "models" / "fast" / "densenet121_t" / "best.pt").exists()
    assert fetch_registered("fast", "cxr-test", "challenger", tmp_path / "models2") is None   # no such alias
    img = tmp_path / "x.png"
    cv2.imwrite(str(img), np.random.default_rng(0).integers(0, 255, (200, 200), np.uint8))
    out = mlflow.pyfunc.load_model("models:/cxr-test@champion").predict(pd.DataFrame({"image_path": [str(img)]}))
    assert out.shape == (1, 2 * len(LABELS)) and out.iloc[0]["Effusion__status"] in {"positive", "uncertain", "negative"}


def test_run_enrichment_figures_and_description(tmp_path):
    import pandas as pd

    from cxr.run_report import log_enrichment
    rng = np.random.default_rng(0)
    labels = ["Effusion", "Mass", "Pneumonia"]
    yt = (rng.random((300, 3)) < 0.2).astype(int)
    pt = np.clip(yt * 0.3 + rng.random((300, 3)) * 0.5, 0, 1)
    calib = {"per_label": {l: {"t_low": 0.2, "t_high": 0.5} for l in labels}}
    table = pd.DataFrame({"n_pos": yt.sum(0), "auroc": [0.8, 0.7, 0.75], "auroc_ci_low": [0.7, 0.6, 0.65],
                          "auroc_ci_high": [0.9, 0.8, 0.85], "pct_uncertain": [0.2, 0.3, 0.1]}, index=labels)
    summ = {"test_mean_auroc_14": 0.75, "test_mean_auroc_focus": 0.77, "test_mean_ece_raw": 0.2,
            "test_mean_ece_calibrated": 0.02, "uncertain_per_image_focus": 1.3}
    desc = log_enrichment(tmp_path, labels, yt, pt, calib, table, summ, {"experiment": "x", "model_name": "densenet121",
                          "image_size": 320, "epoch": 4, "tta": True}, ["Effusion", "Pneumonia"], log=False)
    assert "**0.7500**" in desc and "Strongest: Effusion" in desc
    assert {f.name for f in (tmp_path / "figures").iterdir()} == {
        "roc_all.png", "pr_all.png", "calibration_all.png", "confusion_all.png", "score_distributions.png"}


# ---------------------------------------------------------------- reading interface support
def test_attention_peak_and_case_peaks(client):
    from cxr.serving.predictor import attention_peak
    cam = np.zeros((100, 100), np.float32)
    cam[70:80, 20:30] = 1.0
    x, y = attention_peak(cam)
    assert 0.2 <= x <= 0.3 and 0.7 <= y <= 0.8
    c = _upload(client)
    for f in c["findings"]:
        if f["label"] in c["heatmaps"]:
            assert len(f["peak"]) == 2 and all(0 <= v <= 1 for v in f["peak"])
        else:
            assert "peak" not in f
    assert isinstance(c["timing"]["input_check"], list)


def test_input_check_flags_unusual_images():
    from api.service import check_input
    ok = cv2.imencode(".png", np.full((1024, 1024), 90, np.uint8))[1].tobytes()
    assert check_input(ok, ".png", []) == []
    color = np.zeros((300, 600, 3), np.uint8); color[..., 2] = 200
    notes = check_input(cv2.imencode(".jpg", color)[1].tobytes(), ".jpg", [{"status": "positive"}] * 6)
    text = " ".join(notes)
    for word in ("JPG", "low resolution", "proportions", "colour", "6 findings"):
        assert word in text


# ----------------------------------------------------------------------------- MLOps: latency, metrics, alerts
def test_api_latency_budget(client):
    """Integration: upload -> prediction + attention maps stays within the latency budget (CPU, tiny model)."""
    _upload(client, "fast")                                   # warm-up
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        _upload(client, "fast")
        times.append(time.perf_counter() - t0)
    times.sort()
    assert times[len(times) // 2] < 3.0, f"median {times[len(times) // 2]:.2f}s"
    assert max(times) < 6.0
    t0 = time.perf_counter()
    assert client.get("/health").status_code == 200
    assert time.perf_counter() - t0 < 0.5


def test_prometheus_metrics_and_prediction_log(client):
    c = _upload(client, "fast")
    body = client.get("/metrics").text
    for name in ("cxr_predictions_total", "cxr_prediction_latency_seconds_bucket", "cxr_http_requests_total",
                 "cxr_findings_total", "cxr_model_info"):
        assert name in body, name
    assert 'cxr_predictions_total{mode="fast"}' in body
    from api.main import svc
    lines = (svc().data_dir / "logs" / "predictions.jsonl").read_text().splitlines()
    last = json.loads(lines[-1])
    assert last["case_id"] == c["id"] and last["mode"] == "fast" and len(last["probs"]) == len(LABELS)


def test_alert_webhook_triggers_retraining(client, monkeypatch):
    import httpx

    from api.main import svc
    calls = []

    class R:
        def __init__(self, data): self.data = data
        def raise_for_status(self): return self
        def json(self): return self.data

    monkeypatch.setattr(httpx, "get", lambda url, **k: calls.append(("get", url)) or R({"id": "dep-1"}))
    monkeypatch.setattr(httpx, "post", lambda url, **k: calls.append(("post", url, k["json"])) or R({"id": "run-1"}))
    monkeypatch.setenv("PREFECT_API_URL", "http://prefect:4200/api")
    stamp = svc().data_dir / "last_retraining_trigger.json"
    stamp.unlink(missing_ok=True)
    payload = {"status": "firing", "alerts": [
        {"status": "firing", "labels": {"alertname": "CXRPredictionDrift", "severity": "warning", "action": "retrain"},
         "annotations": {"summary": "drift"}},
        {"status": "firing", "labels": {"alertname": "CXRHighLatency"}, "annotations": {}}]}
    r = client.post("/api/alerts", json=payload).json()
    assert r["received"] == 2 and r["retraining"] == {"started": True, "flow_run": "run-1"}
    assert calls[0] == ("get", "http://prefect:4200/api/deployments/name/continuous-training/ct-local")
    assert calls[1][2] == {"parameters": {"trigger": "alert CXRPredictionDrift"}}
    again = client.post("/api/alerts", json=payload).json()               # second alert within the cooldown
    assert again["retraining"] == {"started": False, "why": "cooldown"}
    assert client.get("/api/alerts").json()[0]["alertname"] in {"CXRPredictionDrift", "CXRHighLatency"}
    assert 'cxr_alerts_received_total{alertname="CXRPredictionDrift",status="firing"}' in client.get("/metrics").text
    stamp.unlink(missing_ok=True)
