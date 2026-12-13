"""Data and prediction drift report with EvidentlyAI.

Reference: the served model's predictions on the NIH test set (models/<mode>/reference_predictions.csv,
saved by fetch_serving_models.py). Current: the predictions logged in production
(data/serving/logs/predictions.jsonl, written by the API). Each finding's probability is tested
for a distribution shift; the share of drifted findings decides the verdict.

Writes data/serving/drift/drift_report.html (open it in a browser) and drift_summary.json, and logs
both to MLflow (experiment cxr-serving, run "drift-report-<date>").
Exit code 3 when drift is detected (used by the Prefect flow and CI).

    python scripts/drift_report.py                    # last 7 days, ensemble mode
    python scripts/drift_report.py --mode fast --days 30 --min-cases 50
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cxr.config import PROJECT_ROOT, load_config  # noqa: E402


def load_current(log: Path, mode: str, days: int) -> pd.DataFrame:
    if not log.exists():
        return pd.DataFrame()
    since = datetime.now(timezone.utc) - timedelta(days=days)
    rows = []
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("mode") != mode or datetime.fromisoformat(r["ts"]) < since:
            continue
        rows.append({**{f"p_{k}": v for k, v in r["probs"].items()}})
    return pd.DataFrame(rows)


def run(cfg: dict, mode: str, days: int, min_cases: int, threshold: float, log_mlflow: bool) -> dict:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    s = cfg["serving"]
    models = Path(os.getenv("CXR_MODELS_DIR", PROJECT_ROOT / s["models_dir"]))
    data = Path(os.getenv("CXR_SERVING_DIR", PROJECT_ROOT / s["data_dir"]))
    ref_f = models / mode / "reference_predictions.csv"
    if not ref_f.exists():
        raise SystemExit(f"{ref_f} missing: run scripts/fetch_serving_models.py first")
    ref = pd.read_csv(ref_f)
    cur = load_current(data / "logs" / "predictions.jsonl", mode, days)
    out = data / "drift"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": mode, "days": days,
               "n_reference": len(ref), "n_current": len(cur), "threshold": threshold}
    if len(cur) < min_cases:
        summary.update(status="insufficient_data", drift_detected=False,
                       note=f"{len(cur)} predictions in the window, {min_cases} needed")
        (out / "drift_summary.json").write_text(json.dumps(summary, indent=2))
        return summary

    cols = [c for c in ref.columns if c.startswith("p_") and c in cur.columns]
    defn = DataDefinition(numerical_columns=cols)
    snap = Report([DataDriftPreset(columns=cols)]).run(Dataset.from_pandas(cur[cols], data_definition=defn),
                                                       Dataset.from_pandas(ref[cols], data_definition=defn))
    snap.save_html(str(out / "drift_report.html"))
    per_finding, share = {}, None
    for m in snap.dict().get("metrics", []):
        conf, val = m.get("config", {}), m.get("value")
        kind = str(conf.get("type", ""))
        if kind.endswith("DriftedColumnsCount") and isinstance(val, dict):
            share = val.get("share")
        elif kind.endswith("ValueDrift") and isinstance(val, (int, float)):
            method, thr = str(conf.get("method", "")), float(conf.get("threshold", 0.05))
            drifted = val < thr if "p_value" in method else val >= thr    # p-value tests vs distances
            per_finding[str(conf.get("column", "")).removeprefix("p_")] = {
                "score": round(float(val), 6), "method": method, "threshold": thr, "drifted": bool(drifted)}
    summary.update(status="ok", drifted_share=share, drift_detected=bool(share is not None and share >= threshold),
                   drifted_findings=sorted(k for k, v in per_finding.items() if v["drifted"]), per_finding=per_finding)
    (out / "drift_summary.json").write_text(json.dumps(summary, indent=2))

    if log_mlflow:
        import mlflow

        from cxr.tracking import setup_mlflow
        setup_mlflow(cfg)
        mlflow.set_experiment(s.get("monitoring", {}).get("experiment", "cxr-serving"))
        with mlflow.start_run(run_name=f"drift-report-{mode}-{datetime.now():%Y%m%d-%H%M}",
                              tags={"type": "drift-report", "mode": mode,
                                    "mlflow.note.content": "Evidently drift report: production predictions vs test set."}):
            mlflow.log_params({"mode": mode, "days": days, "threshold": threshold})
            mlflow.log_metrics({"drifted_share": share or 0.0, "n_current": len(cur), "drift_detected": float(summary["drift_detected"])})
            mlflow.log_artifacts(str(out), artifact_path="drift")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--mode", default=None, help="ensemble | fast (default: serving.default_mode)")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--min-cases", type=int, default=30)
    ap.add_argument("--threshold", type=float, default=0.5, help="share of drifted findings that counts as drift")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    s = run(cfg, args.mode or cfg["serving"]["default_mode"], args.days, args.min_cases, args.threshold, not args.no_mlflow)
    print(json.dumps(s, indent=2))
    if s.get("drift_detected"):
        sys.exit(3)


if __name__ == "__main__":
    main()
