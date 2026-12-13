"""Backfill richer pages on runs that are already on the MLflow server (CPU, a few minutes).

For every evaluated run (single models and ensembles) it downloads eval/logits.npz,
eval/calibration.json, eval/metrics_test.csv and eval/summary.json, then adds:
  - the run description (markdown summary at the top of the run page)
  - eval/figures/*: ROC, precision-recall, calibration, confusion, score distributions for EVERY label
  - eval/metrics_table.json (sortable table in the artifact viewer)
  - tags: model_family, role (single / ensemble / selected)
Metrics are NOT changed. Running it twice just overwrites the same artifacts.

    python scripts/enrich_runs.py                 # all evaluated runs
    python scripts/enrich_runs.py --experiment efficientnet_v2_s_320
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import os

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
import mlflow  # noqa: E402
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cxr.config import load_config  # noqa: E402
from cxr.metrics import apply_platt  # noqa: E402
from cxr.run_report import load_json, log_enrichment  # noqa: E402
from cxr.tracking import setup_mlflow  # noqa: E402


def _dl(run_id: str, art: str, dst: Path) -> Path | None:
    try:
        return Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=art, dst_path=str(dst)))
    except Exception:
        return None


def _tag(run: pd.Series, key: str) -> str:
    v = run.get(f"tags.{key}")
    return v if isinstance(v, str) else ""


def selected_experiment(mlflow_experiment: str) -> str | None:
    r = mlflow.search_runs(experiment_names=[mlflow_experiment], filter_string="tags.type = 'comparison'",
                           order_by=["attributes.start_time DESC"], max_results=1)
    return None if r.empty else r.iloc[0].get("tags.selected_experiment")


def enrich(run: pd.Series, cfg: dict, selected: str | None) -> None:
    rid, name = run["run_id"], _tag(run, "experiment") or run["run_id"][:8]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        npz = _dl(rid, "eval/logits.npz", tmp / "a")
        cal_f, met_f = _dl(rid, "eval/calibration.json", tmp / "b"), _dl(rid, "eval/metrics_test.csv", tmp / "c")
        if not (npz and cal_f and met_f):
            print(f"  skip {name}: eval artifacts missing")
            return
        summ = load_json(_dl(rid, "eval/summary.json", tmp / "d") or tmp / "none")
        expl_f = _dl(rid, "explain/pointing_summary.csv", tmp / "e")
        d = dict(np.load(npz, allow_pickle=True))
        calib = load_json(cal_f)
        labels = [str(x) for x in d["labels"]]
        table = pd.read_csv(met_f, index_col=0)
        pt = np.stack([apply_platt(d["test_logits"][:, i], calib["per_label"][l]["platt_a"],
                                   calib["per_label"][l]["platt_b"]) for i, l in enumerate(labels)], axis=1)
        members = calib.get("members") or (_tag(run, "members").split(",") if _tag(run, "members") else None)
        meta = {k: calib.get(k) for k in ("experiment", "model_name", "image_size", "tta", "epoch")}
        meta["experiment"] = meta["experiment"] or name
        if not summ:  # very old runs: take the metrics from the run itself
            summ = {k.replace("metrics.", ""): v for k, v in run.items() if k.startswith("metrics.")}
        focus = [l for l in cfg["labels"]["focus"] if l in labels]
        out = tmp / "out"
        out.mkdir()
        with mlflow.start_run(run_id=rid):
            log_enrichment(out, labels, d["test_targets"], pt, calib, table, summ, meta, focus,
                           explain=pd.read_csv(expl_f) if expl_f else None, members=members)
            role = "selected" if name == selected else ("ensemble" if members else "single")
            mlflow.set_tags({"role": role,
                             "model_family": "ensemble" if members else str(meta.get("model_name", "?")).split("_")[0]})
        print(f"  enriched {name} ({role})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--experiment", default=None, help="only this experiment (tags.experiment)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup_mlflow(cfg)
    exp = cfg["mlflow"]["experiment"]
    flt = "metrics.test_mean_auroc_14 > 0"
    if args.experiment:
        flt += f" and tags.experiment = '{args.experiment}'"
    runs = mlflow.search_runs(experiment_names=[exp], filter_string=flt, order_by=["attributes.start_time DESC"])
    if "tags.smoke_test" in runs:
        runs = runs[runs["tags.smoke_test"].ne("true")]
    runs = runs.drop_duplicates("tags.experiment")            # latest evaluated run per experiment
    sel = selected_experiment(exp)
    print(f"{len(runs)} evaluated runs in '{exp}' (selected model: {sel})")
    for _, r in runs.iterrows():
        try:
            enrich(r, cfg, sel)
        except Exception as e:
            print(f"  failed {r.get('tags.experiment')}: {e}")


if __name__ == "__main__":
    main()
