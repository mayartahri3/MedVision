"""Download the models the app serves, from MLflow (DagsHub), into models/<mode>/.

Default source: the Model Registry, the version carrying the alias (serving.registry, e.g.
cxr-ensemble@champion; see scripts/register_models.py). If the registry has no such model, it falls
back to the evaluated runs:

ensemble: the model selected by scripts/compare_runs.py (latest "model-comparison" run,
          tag selected_experiment). If it is an ensemble, its members' checkpoints and
          calibration files are downloaded together with the ENSEMBLE calibration.
fast:     a single model (serving.fast_experiment, default efficientnet_v2_s_320).

Usage: python scripts/fetch_serving_models.py [--source registry|runs] [--alias champion]
                                             [--ensemble <experiment>] [--fast <experiment>]
Needs MLFLOW_TRACKING_URI / _USERNAME / _PASSWORD in the environment.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
import mlflow  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cxr.config import PROJECT_ROOT, load_config  # noqa: E402
from cxr.tracking import find_evaluated_run, setup_mlflow  # noqa: E402


def download(run_id: str, artifact: str, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    got = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=artifact, dst_path=str(target.parent)))
    if got != target:
        shutil.move(str(got), target)
    return target.name


def selected_experiment(mlflow_experiment: str) -> str:
    runs = mlflow.search_runs(experiment_names=[mlflow_experiment], filter_string="tags.type = 'comparison'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    if runs.empty:
        raise SystemExit("No model-comparison run found: run scripts/compare_runs.py (notebook 04) first, "
                         "or pass --ensemble <experiment>.")
    return str(runs.iloc[0]["tags.selected_experiment"])


def save_reference(run_id: str, out: Path) -> None:
    """Test-set predictions of the served model: the reference distribution for drift reports."""
    import tempfile

    import pandas as pd
    try:
        with tempfile.TemporaryDirectory() as tmp:
            f = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="eval/test_predictions.csv", dst_path=tmp)
            df = pd.read_csv(f)
        keep = [c for c in df.columns if c.startswith("p_")] + [c for c in ("view",) if c in df.columns]
        df[keep].to_csv(out / "reference_predictions.csv", index=False)
    except Exception as e:  # drift reports are optional; serving does not need this file
        print(f"  (no reference predictions for drift reports: {e})")


def fetch_mode(mode: str, experiment: str, out_root: Path, mlflow_experiment: str) -> dict:
    run_id = find_evaluated_run(experiment, mlflow_experiment)
    run = mlflow.get_run(run_id)
    out = out_root / mode
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    member_ids = [r for r in run.data.tags.get("member_run_ids", "").split(",") if r]
    if run.data.tags.get("type") == "ensemble" and member_ids:
        names = run.data.tags.get("members", "").split(",")
    else:
        member_ids, names = [run_id], [experiment]
    members = []
    for name, rid in zip(names, member_ids):
        print(f"  [{mode}] member {name} ({rid[:8]}): checkpoint + calibration")
        members.append({"experiment": name,
                        "checkpoint": f"{name}/" + download(rid, "checkpoint/best.pt", out / name / "best.pt"),
                        "calibration": f"{name}/" + download(rid, "eval/calibration.json", out / name / "calibration.json")})
    manifest = {"mode": mode, "name": experiment, "run_id": run_id, "members": members,
                "calibration": download(run_id, "eval/calibration.json", out / "calibration.json"),
                "metrics": download(run_id, "eval/metrics_test.csv", out / "metrics_test.csv"),
                "test_mean_auroc": run.data.metrics.get("test_mean_auroc_14"),
                "val_mean_auroc": run.data.metrics.get("val_mean_auroc_14_calibrated")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    save_reference(run_id, out)
    print(f"  [{mode}] {experiment}: test AUROC {manifest['test_mean_auroc']} -> {out}")
    return manifest


def fetch_registered(mode: str, name: str, alias: str, out_root: Path) -> dict | None:
    """Copy the bundle of models:/<name>@<alias> into models/<mode>/. None if not registered."""
    client = mlflow.MlflowClient()
    try:
        mv = client.get_model_version_by_alias(name, alias)
    except Exception:
        try:                                  # servers without alias support: register_models tags instead
            vs = [v for v in client.search_model_versions(f"name='{name}'") if v.tags.get("alias") == alias]
        except Exception:
            return None
        if not vs:
            return None
        mv = max(vs, key=lambda v: int(v.version))
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}/{mv.version}", dst_path=tmp))
        bundle = next(local.rglob("manifest.json")).parent
        out = out_root / mode
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(bundle, out)
    man = json.loads((out / "manifest.json").read_text())
    man["registry"] = {"name": name, "version": str(mv.version), "alias": alias,
                       "uri": f"models:/{name}@{alias}"}
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    if not (out / "reference_predictions.csv").exists() and man.get("run_id"):
        save_reference(man["run_id"], out)
    print(f"  [{mode}] {name} v{mv.version} (@{alias}): {man['name']}, test AUROC {man.get('test_mean_auroc')} -> {out}")
    return man


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--ensemble", default=None, help="experiment to serve as 'ensemble' (default: selected model)")
    ap.add_argument("--fast", default=None, help="experiment to serve as 'fast'")
    ap.add_argument("--source", choices=["registry", "runs"], default="registry")
    ap.add_argument("--alias", default=None, help="registry alias (default: serving.registry.alias)")
    ap.add_argument("--fallback-alias", default=None, help="alias to use when --alias has no version (e.g. staging: champion)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup_mlflow(cfg)
    exp = cfg["mlflow"]["experiment"]
    out_root = PROJECT_ROOT / cfg["serving"]["models_dir"]
    reg = cfg["serving"].get("registry", {})
    alias = args.alias or reg.get("alias", "champion")
    for mode, explicit, default in (("ensemble", args.ensemble, None),
                                    ("fast", args.fast, cfg["serving"]["fast_experiment"])):
        if args.source == "registry" and not explicit and reg.get(mode):
            if fetch_registered(mode, reg[mode], alias, out_root):
                continue
            if args.fallback_alias and fetch_registered(mode, reg[mode], args.fallback_alias, out_root):
                print(f"  [{mode}] no @{alias} version: serving @{args.fallback_alias}")
                continue
            print(f"  [{mode}] {reg[mode]}@{alias} not in the registry: using the evaluated runs "
                  "(register with scripts/register_models.py)")
        fetch_mode(mode, explicit or default or selected_experiment(exp), out_root, exp)
    print("Done. Start the API with:  uvicorn api.main:app --port 8000")


if __name__ == "__main__":
    main()
