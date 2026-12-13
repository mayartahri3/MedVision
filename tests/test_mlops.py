"""MLOps tests: data ingestion and validation, continuous-training subset, model registry
(quality gate, promotion, rollback), drift report, structured logging and the pipeline parameters."""
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from cxr.config import load_config, load_params  # noqa: E402

CFG = load_config()
NIH = CFG["labels"]["nih"]


# ----------------------------------------------------------------------------- ingestion
def _batch(root: Path, name: str, rows: list[dict], images: list[str]) -> Path:
    b = root / "inbox" / name
    (b / "images").mkdir(parents=True)
    for n in images:
        img = np.full((64, 64), 120, np.uint8)
        cv2.circle(img, (32, 32), 12, 200, -1)
        cv2.imwrite(str(b / "images" / n), img)
    pd.DataFrame(rows).to_csv(b / "labels.csv", index=False)
    return b


def _row(name, labels="No Finding", pid=900001, view="PA"):
    return {"Image Index": name, "Finding Labels": labels, "Patient ID": pid, "Patient Age": 50,
            "Patient Gender": "F", "View Position": view}


@pytest.fixture()
def ingest_env(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    pd.DataFrame({"Image Index": ["old_1.png", "old_2.png", "old_3.png"], "Patient ID": [1, 2, 3],
                  "split": ["train", "val", "test"]}).to_csv(processed / "splits.csv", index=False)
    cfg = json.loads(json.dumps(CFG))
    cfg["paths"]["processed_dir"] = str(processed)
    incoming = tmp_path / "data" / "incoming"
    incoming.mkdir(parents=True)
    return cfg, incoming


def test_ingest_accepts_valid_rows_and_explains_rejections(ingest_env):
    from cxr.data.ingest import ingest_batch, pending_batches
    cfg, incoming = ingest_env
    rows = [_row("a.png"), _row("b.png", "Effusion|Mass", 900002),
            _row("c.png", "Covid"),                       # unknown label
            _row("d.png", view="LL"),                     # lateral view
            _row("old_1.png"),                            # already in the dataset
            _row("e.png", pid=2),                         # patient of the validation split
            _row("f.png", pid=900003)]                    # image missing from the folder
    _batch(incoming, "batch_1", rows, ["a.png", "b.png", "c.png", "d.png", "old_1.png", "e.png"])
    assert [p.name for p in pending_batches(incoming)] == ["batch_1"]

    rep = ingest_batch(incoming / "inbox" / "batch_1", cfg, incoming)
    assert rep["accepted"] == 2 and rep["rejected"] == 5
    assert rep["reasons"] == {"labels": 1, "view": 1, "duplicate": 1, "leakage": 1, "image": 1}
    assert sorted(p.name for p in (incoming / "images").iterdir()) == ["a.png", "b.png"]
    acc = pd.read_csv(incoming / "accepted.csv")
    assert set(acc["Image Index"]) == {"a.png", "b.png"}
    assert all(p.startswith("data/incoming/images/") for p in acc["path"])          # portable paths
    assert (incoming / "reports" / "batch_1.json").exists()
    assert len(pd.read_csv(incoming / "reports" / "batch_1_rejected.csv")) == 5
    assert not (incoming / "inbox" / "batch_1").exists() and pending_batches(incoming) == []


def test_ingest_rejects_duplicates_across_batches(ingest_env):
    from cxr.data.ingest import ingest_batch
    cfg, incoming = ingest_env
    _batch(incoming, "b1", [_row("x.png")], ["x.png"])
    ingest_batch(incoming / "inbox" / "b1", cfg, incoming)
    _batch(incoming, "b2", [_row("x.png"), _row("y.png", pid=900009)], ["x.png", "y.png"])
    rep = ingest_batch(incoming / "inbox" / "b2", cfg, incoming)
    assert rep["accepted"] == 1 and rep["reasons"] == {"duplicate": 1} and rep["accepted_total"] == 2


def test_ingest_requires_nih_columns(ingest_env):
    from cxr.data.ingest import validate_batch
    cfg, incoming = ingest_env
    b = incoming / "inbox" / "bad"
    b.mkdir(parents=True)
    pd.DataFrame({"Image Index": ["a.png"]}).to_csv(b / "x.csv", index=False)
    with pytest.raises(ValueError, match="missing columns"):
        validate_batch(b, NIH, ["PA", "AP"], None, None)


def test_training_subset_always_keeps_new_images():
    from cxr.data.dataset import subset_keeping_new
    part = pd.DataFrame({"Image Index": [f"i{i}" for i in range(100)],
                         "source": ["incoming" if i % 10 == 0 else "nih" for i in range(100)]})
    sub = subset_keeping_new(part, 30, seed=0)
    assert len(sub) == 30 and (sub["source"] == "incoming").sum() == 10
    assert len(subset_keeping_new(part.drop(columns="source"), 30, seed=0)) == 30


# ----------------------------------------------------------------------------- registry
@pytest.fixture()
def registry(tmp_path, monkeypatch):
    """Three versions of a registered model, each linked to a training run with a validation AUROC."""
    import mlflow
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    exp = mlflow.create_experiment("t", artifact_location=(tmp_path / "art").as_uri())
    c = mlflow.MlflowClient()
    c.create_registered_model("cxr-t")
    for auroc in (0.80, 0.81, 0.79):
        with mlflow.start_run(experiment_id=exp) as train:
            mlflow.log_metric("val_mean_auroc_14_calibrated", auroc)
        with mlflow.start_run(experiment_id=exp) as reg:
            mlflow.log_text("x", "model/x.txt")
        mv = c.create_model_version("cxr-t", f"{reg.info.artifact_uri}/model", run_id=reg.info.run_id)
        c.set_model_version_tag("cxr-t", mv.version, "source_run", train.info.run_id)
    return c


def test_quality_gate_promotion_and_rollback(registry):
    from cxr import registry as R
    first = R.quality_gate("cxr-t", "1", "val_mean_auroc_14_calibrated", 0.002)
    assert first["passed"] and first["reason"] == "no champion yet"
    R.promote("cxr-t", "1")
    assert str(R.version_by_alias("cxr-t", "champion").version) == "1"

    better = R.quality_gate("cxr-t", "2", "val_mean_auroc_14_calibrated", 0.002)     # 0.81 vs 0.80
    assert better["passed"] and better["champion"] == "1"
    worse = R.quality_gate("cxr-t", "3", "val_mean_auroc_14_calibrated", 0.002)      # 0.79 vs 0.80
    assert not worse["passed"] and "needs +0.002" in worse["reason"]
    tiny = R.quality_gate("cxr-t", "2", "val_mean_auroc_14_calibrated", 0.05)        # gain below the margin
    assert not tiny["passed"]

    p = R.promote("cxr-t", "2", note="ct test")
    assert p == {"model": "cxr-t", "alias": "champion", "version": "2", "previous": "1", "changed": True}
    assert R.promote("cxr-t", "2")["changed"] is False
    rb = R.rollback("cxr-t")
    assert rb == {"model": "cxr-t", "alias": "champion", "from": "2", "to": "1"}
    assert str(R.version_by_alias("cxr-t", "champion").version) == "1"
    assert registry.get_model_version("cxr-t", "2").tags["rolled_back"] == "true"
    with pytest.raises(SystemExit):                    # v1 has no previous champion
        R.rollback("cxr-t")


# ----------------------------------------------------------------------------- drift
def _drift_dirs(tmp_path, shift: float, n: int = 300):
    rng = np.random.default_rng(0)
    labels = NIH[:5]
    models, serving = tmp_path / "models", tmp_path / "serving"
    (models / "fast").mkdir(parents=True)
    (serving / "logs").mkdir(parents=True)
    pd.DataFrame({f"p_{l}": rng.beta(2, 8, n) for l in labels}).to_csv(models / "fast" / "reference_predictions.csv", index=False)
    ts = datetime.now(timezone.utc).isoformat()
    with open(serving / "logs" / "predictions.jsonl", "w") as f:
        for _ in range(n):
            f.write(json.dumps({"ts": ts, "mode": "fast",
                                "probs": {l: float(np.clip(rng.beta(2, 8) + shift, 0, 1)) for l in labels}}) + "\n")
    return models, serving


@pytest.mark.parametrize("shift,expect", [(0.0, False), (0.35, True)])
def test_drift_report_detects_shifted_predictions(tmp_path, monkeypatch, shift, expect):
    pytest.importorskip("evidently")
    models, serving = _drift_dirs(tmp_path, shift)
    monkeypatch.setenv("CXR_MODELS_DIR", str(models))
    monkeypatch.setenv("CXR_SERVING_DIR", str(serving))
    sys.path.insert(0, str(ROOT / "scripts"))
    from drift_report import run
    s = run(CFG, "fast", days=7, min_cases=50, threshold=0.5, log_mlflow=False)
    assert s["status"] == "ok" and s["n_current"] == 300
    assert s["drift_detected"] is expect
    assert len(s["per_finding"]) == 5 and (len(s["drifted_findings"]) == 5) is expect
    assert (serving / "drift" / "drift_report.html").exists()


def test_drift_report_waits_for_enough_cases(tmp_path, monkeypatch):
    pytest.importorskip("evidently")
    models, serving = _drift_dirs(tmp_path, 0.0, n=10)
    monkeypatch.setenv("CXR_MODELS_DIR", str(models))
    monkeypatch.setenv("CXR_SERVING_DIR", str(serving))
    sys.path.insert(0, str(ROOT / "scripts"))
    from drift_report import run
    s = run(CFG, "fast", days=7, min_cases=50, threshold=0.5, log_mlflow=False)
    assert s["status"] == "insufficient_data" and s["drift_detected"] is False


# ----------------------------------------------------------------------------- logging, params
def test_structured_logs_are_json(capsys):
    from api.observability import JsonFormatter, event
    log = logging.getLogger("cxr.test")
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(JsonFormatter())
    log.handlers, log.propagate = [h], False
    log.setLevel(logging.INFO)
    event(log, "prediction", case_id="abc", latency_ms=123.4)
    rec = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rec["msg"] == "prediction" and rec["case_id"] == "abc" and rec["latency_ms"] == 123.4
    assert {"ts", "level", "logger"} <= set(rec)


def test_pipeline_params_and_dvc_stages_agree():
    p = load_params()
    assert p["pipeline"]["promote"]["metric"] == "val_mean_auroc_14_calibrated"
    assert p["pipeline"]["register_alias"] == "challenger"
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]
    assert list(stages) == ["prepare", "cache", "train", "evaluate", "register"]
    for name, st in stages.items():
        assert st["cmd"] == f"python scripts/pipeline.py {name}"
        for prm in st.get("params", []):
            key = prm if isinstance(prm, str) else next(iter(prm))
            node = p
            for part in key.split("."):
                assert part in node, f"{name}: {key} not in params.yaml"
                node = node[part]
