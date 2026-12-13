"""Register the served models in the MLflow Model Registry (run once per new model choice).

    python scripts/register_models.py                        # selected model -> cxr-ensemble@champion,
                                                             # serving.fast_experiment -> cxr-fast@champion
    python scripts/register_models.py --ensemble ensemble-densenet121_320+efficientnet_v2_s_320 --alias challenger

For each mode it gathers the bundle (members' checkpoints + calibration, ensemble calibration, test
metrics) from the evaluated runs, logs it as a pyfunc model in a small "registry-..." run tagged
with source_run (lineage: registry version -> source run -> training curves and evaluation), registers a new version, sets its description and
tags (test/val AUROC, members) and points the alias at it. The app then serves whatever version
carries the alias: promote a new model by moving the alias, roll back by moving it back.
"""
from __future__ import annotations

import argparse
import inspect
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow import MlflowClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_serving_models import fetch_mode, selected_experiment  # noqa: E402

from cxr.config import load_config  # noqa: E402
from cxr.serving.mlflow_model import CXRServingModel, signature  # noqa: E402
from cxr.tracking import setup_mlflow  # noqa: E402

PIP = ["torch", "torchvision", "monai", "pydicom", "opencv-python-headless", "numpy", "pandas", "scikit-learn",
       "pyyaml"]


def register(mode: str, experiment: str, name: str, alias: str, mlflow_experiment: str) -> dict:
    client = MlflowClient()
    with tempfile.TemporaryDirectory() as tmp:
        man = fetch_mode(mode, experiment, Path(tmp), mlflow_experiment)
        bundle = Path(tmp) / mode
        labels = list(pd.read_csv(bundle / man["metrics"], index_col=0).index)
        run = mlflow.get_run(man["run_id"])
        params = inspect.signature(mlflow.pyfunc.log_model).parameters
        key = "name" if "name" in params else "artifact_path"           # MLflow 3 vs 2
        # A small dedicated run holds the packaged model. Logging into the training run itself makes
        # MLflow 3 copy every training metric onto the model, which DagsHub rejects (BAD_REQUEST).
        with mlflow.start_run(experiment_id=run.info.experiment_id, run_name=f"registry-{name}-{experiment}",
                              tags={"type": "registry", "source_run": man["run_id"], "registered_from": experiment,
                                    "mlflow.note.content": f"Packaged serving model for {name}, built from run "
                                                           f"{man['run_id']} ({experiment})."}):
            mlflow.log_params({"registered_model": name, "source_run": man["run_id"], "members": len(man["members"])})
            info = mlflow.pyfunc.log_model(**{key: "serving_model"}, python_model=CXRServingModel(),
                                           artifacts={"bundle": str(bundle)}, code_paths=[str(ROOT / "src" / "cxr")],
                                           pip_requirements=PIP, signature=signature(labels),
                                           registered_model_name=name)
    version = getattr(info, "registered_model_version", None)
    if version is None:                                                # older clients
        version = max(int(v.version) for v in client.search_model_versions(f"name='{name}'"))
    version = str(version)
    members = [m["experiment"] for m in man["members"]]
    auc, vauc = man.get("test_mean_auroc"), man.get("val_mean_auroc")
    client.update_registered_model(name, description=(
        f"CXR Assistant '{mode}' model: chest X-ray findings (14 NIH labels + lung opacity), calibrated "
        "probabilities with a positive / uncertain / negative decision band. Research prototype, not a "
        "medical device. Input: DataFrame with an image_path column."))
    client.update_model_version(name, version, description=(
        f"{experiment}: {' + '.join(members)}. Test mean AUROC {auc:.4f}, validation {vauc:.4f}. "
        f"Source run {man['run_id']}." if auc is not None and vauc is not None else experiment))
    for k, v in {"experiment": experiment, "members": ",".join(members), "source_run": man["run_id"],
                 "test_mean_auroc": f"{auc:.4f}" if auc is not None else "",
                 "val_mean_auroc": f"{vauc:.4f}" if vauc is not None else "",
                 "dataset": "NIH ChestX-ray14"}.items():
        client.set_model_version_tag(name, version, k, v)
    try:
        client.set_registered_model_alias(name, alias, version)
        where = f"alias @{alias}"
    except Exception as e:                       # server without alias support
        client.set_model_version_tag(name, version, "alias", alias)
        where = f"tag alias={alias} (aliases unsupported here: {e})"
    client.set_tag(run.info.run_id, f"registered.{name}", f"v{version}")
    print(f"  {name} v{version} <- {experiment} ({where})")
    return {"name": name, "version": version, "alias": alias}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--ensemble", default=None, help="experiment for cxr-ensemble (default: selected model)")
    ap.add_argument("--fast", default=None, help="experiment for cxr-fast (default: serving.fast_experiment)")
    ap.add_argument("--alias", default=None, help="alias to set (default: serving.registry.alias)")
    ap.add_argument("--only", choices=["ensemble", "fast"], default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup_mlflow(cfg)
    exp, reg = cfg["mlflow"]["experiment"], cfg["serving"]["registry"]
    alias = args.alias or reg["alias"]
    if args.only in (None, "ensemble"):
        register("ensemble", args.ensemble or selected_experiment(exp), reg["ensemble"], alias, exp)
    if args.only in (None, "fast"):
        register("fast", args.fast or cfg["serving"]["fast_experiment"], reg["fast"], alias, exp)
    print("Done. The app picks these up with:  python scripts/fetch_serving_models.py")


if __name__ == "__main__":
    main()
