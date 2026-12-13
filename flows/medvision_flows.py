"""Prefect orchestration of the MedVision MLOps loop.

Flows (each one is a Prefect deployment, see flows/serve.py):
  ingest-new-data       hourly:  validate new labelled batches in data/incoming/inbox, version them with DVC,
                                 start continuous training when enough new images arrived
  continuous-training   on demand (ingestion, drift alert, drift watch, schedule):
                                 fine-tune -> evaluate -> register as challenger -> quality gate ->
                                 promote to champion -> redeploy staging / production
                                 target "local" (your GPU, `dvc repro` + commit) or "kaggle" (Kaggle GPU)
  drift-watch           daily:   Evidently drift report on production predictions; drift -> retraining
  model-health          every 15 min: production API health and monitoring summary

Run the server (deploy/platform/docker-compose.yml) and `python flows/serve.py`; UI at http://localhost:4200.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact, create_table_artifact

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PY = sys.executable


def _sh(cmd: list[str], env: dict[str, str] | None = None, check: bool = True, timeout: int | None = None) -> subprocess.CompletedProcess:
    log = get_run_logger()
    log.info("$ %s", " ".join(cmd))
    r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1", **(env or {})}, text=True,
                       capture_output=True, timeout=timeout)
    tail = (r.stdout or "")[-4000:]
    if tail:
        log.info(tail)
    if r.returncode and check:
        log.error((r.stderr or "")[-4000:])
        print((r.stderr or "")[-2000:])
        raise RuntimeError(f"{cmd[1] if len(cmd) > 1 else cmd[0]} failed with exit code {r.returncode}")
    return r


# ----------------------------------------------------------------------------- ingestion
@task(retries=1, retry_delay_seconds=30)
def ingest_one(batch: str) -> dict[str, Any]:
    from cxr.config import load_config, load_params
    from cxr.data.ingest import ingest_batch
    cfg, p = load_config(), load_params()
    return ingest_batch(batch, cfg, ROOT / p.get("ingest", {}).get("incoming_dir", "data/incoming"))


@task
def version_with_dvc(incoming: str, summary: str) -> bool:
    """Version the new images with DVC and commit the pointers (images.dvc, accepted.csv, reports) to git,
    so `dvc repro` and every later checkout see exactly this data. Pushes to the DVC remote if set."""
    if not (ROOT / ".dvc").exists():
        get_run_logger().warning("No DVC repository here: skipping data versioning")
        return False
    inc = Path(incoming).relative_to(ROOT).as_posix()
    _sh(["dvc", "add", f"{inc}/images"])
    files = [f for f in (f"{inc}/images.dvc", f"{inc}/.gitignore", f"{inc}/accepted.csv", f"{inc}/reports")
             if (ROOT / f).exists()]
    _sh(["git", "add", *files])
    _sh(["git", "commit", "-m", f"data: ingest {summary}"])
    if _sh(["dvc", "remote", "list"], check=False).stdout.strip():
        _sh(["dvc", "push"], check=False)
    return True


@flow(name="ingest-new-data", log_prints=True)
def ingest_new_data(min_new_images: int = 200, start_training: bool = True, target: str = "local") -> dict[str, Any]:
    """Validate pending batches; when at least `min_new_images` were accepted, start continuous training."""
    from cxr.config import load_params
    from cxr.data.ingest import pending_batches
    incoming = ROOT / load_params().get("ingest", {}).get("incoming_dir", "data/incoming")
    batches = [str(b) for b in pending_batches(incoming)]
    if not batches:
        print("No new batch in", incoming)
        return {"batches": 0, "accepted": 0, "training": None}
    reports = [ingest_one(b) for b in batches]
    accepted = sum(r["accepted"] for r in reports)
    create_table_artifact(key="ingestion-report", table=reports, description="Batches ingested in this run")
    if accepted:
        version_with_dvc(str(incoming), f"{len(batches)} batch(es), {accepted} images")
    training = None
    if start_training and accepted >= min_new_images:
        training = continuous_training(target=target, trigger=f"{accepted} new labelled images")
    elif start_training:
        print(f"{accepted} new images accepted; waiting for {min_new_images} before retraining")
    return {"batches": len(batches), "accepted": accepted, "training": training}


# ----------------------------------------------------------------------------- training
@task(timeout_seconds=6 * 3600)
def train_local(epochs: int, subset: int | None, trigger: str) -> dict[str, Any]:
    """Fine-tune the served fast model through the DVC pipeline: set params.yaml, `dvc repro`, and commit
    params.yaml + dvc.lock so the retrained model is traceable to its exact data and parameters in git."""
    import yaml
    pf = ROOT / "params.yaml"
    params = yaml.safe_load(pf.read_text())
    params["pipeline"].update(init_from="champion", epochs=epochs, subset=subset)
    pf.write_text(yaml.safe_dump(params, sort_keys=False))
    env = {"CXR_TRIGGER": trigger.replace(" ", "_")[:60]}
    if (ROOT / ".dvc").exists():
        _sh(["dvc", "checkout", "--quiet"], check=False)   # make sure every DVC-tracked input is on disk
        _sh(["dvc", "repro"], env=env)
        if (ROOT / ".git").exists():
            _sh(["git", "add", "params.yaml", "dvc.lock"], check=False)
            _sh(["git", "commit", "-m", f"train: continuous training ({trigger})"], check=False)
            if _sh(["dvc", "remote", "list"], check=False).stdout.strip():
                _sh(["dvc", "push"], check=False)
    else:   # no DVC here: run the same stages directly
        for stage in ("prepare", "cache", "train", "evaluate", "register"):
            _sh([PY, "scripts/pipeline.py", stage], env=env)
    return json.loads((ROOT / "artifacts" / "registry.json").read_text())


@task(timeout_seconds=12 * 3600)
def train_kaggle(trigger: str, poll_s: int = 120) -> dict[str, Any]:
    """Push the continuous-training notebook to Kaggle (GPU), wait for it, read the registry result."""
    log = get_run_logger()
    kdir = ROOT / "kaggle" / "ct"
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    _sh(["kaggle", "kernels", "push", "-p", str(kdir)], env={"CXR_TRIGGER": trigger})
    t0 = time.time()
    while True:
        time.sleep(poll_s)
        st = _sh(["kaggle", "kernels", "status", meta["id"]], check=False).stdout.lower()
        log.info("Kaggle status: %s", st.strip())
        if "complete" in st:
            break
        if "error" in st or "cancel" in st:
            raise RuntimeError(f"Kaggle run failed: {st.strip()}")
        if time.time() - t0 > 11 * 3600:
            raise TimeoutError("Kaggle run did not finish in 11 h")
    out = ROOT / "artifacts" / "kaggle_output"
    _sh(["kaggle", "kernels", "output", meta["id"], "-p", str(out)], check=False)
    f = next(out.rglob("registry.json"), None)
    return json.loads(f.read_text()) if f else {"note": "registry.json not found in the Kaggle output; check MLflow"}


@task
def redeploy(env_name: str) -> bool:
    """Restart an environment so it fetches the model now carrying its alias (same image tag)."""
    state = ROOT / "deploy" / "state" / f"{env_name}.json"
    if not state.exists():
        get_run_logger().warning("%s was never deployed with deploy/deploy.*: skipping restart", env_name)
        return False
    tag = json.loads(state.read_text())["current"]
    if platform.system() == "Windows":
        cmd = ["pwsh", "-File", str(ROOT / "deploy" / "deploy.ps1"), "deploy", "-Env", env_name, "-Tag", tag]
    else:
        cmd = ["bash", str(ROOT / "deploy" / "deploy.sh"), "deploy", env_name, tag]
    return _sh(cmd, check=False).returncode == 0


@flow(name="continuous-training", log_prints=True)
def continuous_training(target: str = "local", trigger: str = "manual", epochs: int = 2, subset: int | None = 6000,
                        redeploy_environments: bool = True) -> dict[str, Any]:
    """Retrain the fast model, register it as challenger, promote it only if it beats the champion."""
    print(f"Continuous training on {target}, trigger: {trigger}")
    result = train_kaggle(trigger) if target == "kaggle" else train_local(epochs, subset, trigger)
    gate = result.get("gate", {})
    promoted = bool(result.get("promoted"))
    create_markdown_artifact(key="continuous-training", markdown="\n".join([
        f"## Continuous training ({target})", f"- Trigger: {trigger}",
        f"- Registered: {result.get('registered', {}).get('name')} v{result.get('registered', {}).get('version')} as challenger",
        f"- Quality gate: {'passed' if gate.get('passed') else 'failed'} ({gate.get('reason', 'n/a')})",
        f"- Promoted to champion: {'yes' if promoted else 'no'}"]))
    if redeploy_environments and result.get("registered"):
        redeploy("staging")                 # staging always serves the newest challenger
        if promoted:
            redeploy("prod")                # production follows the champion
    return result


# ----------------------------------------------------------------------------- monitoring
@task
def drift_report(mode: str, days: int, min_cases: int) -> dict[str, Any]:
    r = _sh([PY, "scripts/drift_report.py", "--mode", mode, "--days", str(days), "--min-cases", str(min_cases)], check=False)
    if r.returncode not in (0, 3):
        raise RuntimeError("drift report failed")
    from cxr.config import PROJECT_ROOT, load_config
    cfg = load_config()
    f = Path(os.getenv("CXR_SERVING_DIR", PROJECT_ROOT / cfg["serving"]["data_dir"])) / "drift" / "drift_summary.json"
    return json.loads(f.read_text())


@flow(name="drift-watch", log_prints=True)
def drift_watch(mode: str = "ensemble", days: int = 7, min_cases: int = 30, retrain_on_drift: bool = True,
                target: str = "local") -> dict[str, Any]:
    """Evidently drift report on production predictions; start retraining when drift is detected."""
    s = drift_report(mode, days, min_cases)
    create_markdown_artifact(key="drift-report", markdown=(
        f"## Drift report ({mode}, last {days} days)\n- Predictions: {s.get('n_current')} vs {s.get('n_reference')} test images\n"
        f"- Status: {s.get('status')}\n- Drifted findings: {s.get('drifted_share')}\n"
        f"- Drift detected: **{s.get('drift_detected')}**\n- Findings: {', '.join(s.get('drifted_findings', [])) or 'none'}"))
    if s.get("drift_detected") and retrain_on_drift:
        print("Drift detected: starting continuous training")
        s["training"] = continuous_training(target=target, trigger="drift-watch")
    return s


@flow(name="model-health", log_prints=True)
def model_health(url: str = "http://localhost:8000") -> dict[str, Any]:
    import httpx
    h = httpx.get(f"{url}/health", timeout=10).raise_for_status().json()
    m = httpx.get(f"{url}/api/monitoring", timeout=30).raise_for_status().json()
    out = {"modes": h.get("modes"), "cases": m["cases"], "mean_flag_ratio": m["drift"]["mean_positive_ratio"],
           "approval_rate": m["reviews"]["approval_rate"], "report_p50_s": m["latency"]["report_p50"]}
    print(out)
    return out
