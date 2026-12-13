"""Stage runner for the DVC pipeline (dvc.yaml). One command per stage, all settings from params.yaml.

    python scripts/pipeline.py prepare    # splits.csv + pos_weight.csv (+ ingested batches)
    python scripts/pipeline.py cache      # resized image cache (incremental)
    python scripts/pipeline.py train      # trains params.pipeline.experiment -> artifacts/train/
    python scripts/pipeline.py evaluate   # test evaluation + calibration -> artifacts/eval/
    python scripts/pipeline.py register   # registry: challenger, then champion if it passes the gate

`dvc repro` runs them in order and skips the ones whose inputs did not change.
Quick continuous-training run (fine-tune the served fast model on a subset): set in params.yaml
    pipeline: {init_from: champion, epochs: 2, subset: 4000}
then `dvc repro` (the Prefect flow continuous-training does exactly this and commits dvc.lock).

Outputs live under artifacts/ (git-ignored, DVC-tracked). Scripts write to artifacts/work/ and
the runner copies the stable outputs DVC tracks into artifacts/train, artifacts/eval.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cxr.config import load_config, load_params  # noqa: E402

ART = ROOT / "artifacts"
PY = sys.executable


def _env(suffix: str | None) -> dict[str, str]:
    env = dict(os.environ, CXR_WORK_DIR=str(ART / "work"), PYTHONUTF8="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")   # one maths thread per process (parallel workers)
    if suffix:
        env["CXR_RUN_SUFFIX"] = suffix
    return env


def _run(cmd: list[str], env: dict[str, str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def _suffix(p: dict) -> str | None:
    """Full recipe runs keep the recipe's name; quick or fine-tuning runs get a dated suffix."""
    if os.getenv("CXR_RUN_SUFFIX"):
        return os.environ["CXR_RUN_SUFFIX"]
    if p.get("subset") or p.get("init_from") or p.get("epochs"):
        return "ct-" + datetime.now().strftime("%Y%m%d-%H%M")
    return None


def champion_checkpoint(name: str, alias: str = "champion") -> str:
    """Download the served model's checkpoint (single-network bundle) to fine-tune from."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from fetch_serving_models import fetch_registered
    tmp = Path(tempfile.mkdtemp())
    man = fetch_registered("init", name, alias, tmp)
    if man is None:
        raise SystemExit(f"{name}@{alias} not found in the registry: cannot fine-tune from it")
    return str(tmp / "init" / man["members"][0]["checkpoint"])


def stage_prepare(_: dict) -> None:
    _run([PY, "scripts/prepare_data.py"], _env(None))


def stage_cache(_: dict) -> None:
    workers = min(os.cpu_count() or 4, 4)     # more processes run out of memory on a laptop
    _run([PY, "scripts/resize_cache.py", "--workers", str(workers), "--stamp", str(ART / "cache.json")],
         _env(None))


def stage_train(p: dict) -> None:
    cfg = load_config()
    suffix = _suffix(p)
    exp = p["experiment"]
    cmd = [PY, "scripts/train.py", "--experiment", exp, "--tag", "pipeline=dvc"]
    if p.get("epochs"):
        cmd += ["--epochs", str(p["epochs"])]
    if p.get("subset"):
        cmd += ["--subset", str(p["subset"])]
    if p.get("workers") is not None:
        cmd += ["--workers", str(p["workers"])]
    if p.get("pretrained") is False:
        cmd += ["--no-pretrained"]
    if p.get("init_from") == "champion":
        cmd += ["--init-checkpoint", champion_checkpoint(cfg["serving"]["registry"]["fast"]), "--tag", "trigger=continuous-training",
                "--tag", f"init_model={cfg['serving']['registry']['fast']}@champion"]
    elif p.get("init_from"):
        cmd += ["--init-checkpoint", p["init_from"]]
    if os.getenv("CXR_TRIGGER"):
        cmd += ["--tag", f"trigger={os.environ['CXR_TRIGGER']}"]
    env = _env(suffix)
    _run(cmd, env)
    name = f"{exp}-{suffix}" if suffix else exp
    ckpt_dir = ART / "work" / name / "checkpoints"
    out = ART / "train"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shutil.copy2(ckpt_dir / "best.pt", out / "best.pt")
    run_id = (ckpt_dir / "mlflow_run_id.txt").read_text().strip()
    (out / "run.json").write_text(json.dumps({"experiment": exp, "run_name": name, "suffix": suffix,
                                              "run_id": run_id}, indent=2))


def stage_evaluate(p: dict) -> None:
    info = json.loads((ART / "train" / "run.json").read_text())
    cmd = [PY, "scripts/evaluate.py", "--experiment", info["experiment"], "--checkpoint", str(ART / "train" / "best.pt"),
           "--run-id", info["run_id"], "--n-bootstrap", str(p.get("n_bootstrap") or 200)]
    if p.get("subset"):
        cmd += ["--subset", str(p["subset"])]
    _run(cmd, _env(info["suffix"]))
    src = ART / "work" / info["run_name"] / "eval"
    out = ART / "eval"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for f in ("summary.json", "metrics_test.csv", "calibration.json", "eval_report.md"):
        if (src / f).exists():
            shutil.copy2(src / f, out / f)


def stage_register(p: dict) -> None:
    import mlflow

    from cxr.registry import promote, quality_gate
    from cxr.tracking import setup_mlflow
    sys.path.insert(0, str(ROOT / "scripts"))
    from register_models import register
    cfg = load_config()
    setup_mlflow(cfg)
    info = json.loads((ART / "train" / "run.json").read_text())
    name = cfg["serving"]["registry"]["fast"]
    alias = p.get("register_alias") or "challenger"
    reg = register("fast", info["run_name"], name, alias, cfg["mlflow"]["experiment"])
    gate = quality_gate(name, reg["version"], p["promote"]["metric"], float(p["promote"]["min_gain"]))
    result = {"registered": reg, "gate": gate, "promoted": None}
    if gate["passed"] and p["promote"].get("auto", True):
        result["promoted"] = promote(name, reg["version"], "champion", note=f"auto: {gate['reason']}")
    print(json.dumps(result, indent=2))
    (ART / "registry.json").write_text(json.dumps(result, indent=2))
    mlflow.MlflowClient().set_tag(info["run_id"], "gate_passed", str(gate["passed"]).lower())


STAGES = {"prepare": stage_prepare, "cache": stage_cache, "train": stage_train,
          "evaluate": stage_evaluate, "register": stage_register}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES))
    args = ap.parse_args()
    ART.mkdir(exist_ok=True)
    STAGES[args.stage](load_params().get("pipeline", {}))


if __name__ == "__main__":
    main()
