"""Monitoring and performance report (Markdown) from what the platform actually recorded.

Sources: the prediction log (data/serving/logs/predictions.jsonl), the served models' manifests and
test metrics, the last Evidently drift summary, Prometheus (if reachable) and the MLflow registry (if reachable).

    python scripts/performance_report.py                                   # -> reports/performance_report.md
    python scripts/performance_report.py --load 50 --image demo/cxr.png    # first send 50 images to the API (load test)
    python scripts/performance_report.py --url http://localhost:8001       # staging
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cxr.config import PROJECT_ROOT, load_config  # noqa: E402


def load_test(url: str, image: Path, n: int, mode: str) -> list[float]:
    import httpx
    times, data = [], image.read_bytes()
    with httpx.Client(timeout=120) as c:
        for _ in range(n):
            t0 = time.perf_counter()
            r = c.post(f"{url}/api/cases", files={"file": (image.name, data, "image/png")}, data={"mode": mode})
            r.raise_for_status()
            times.append(time.perf_counter() - t0)
    return times


def pct(a, q) -> str:
    return f"{np.percentile(a, q):.2f}" if len(a) else "n/a"


def prom(url: str, query: str) -> float | None:
    try:
        import httpx
        r = httpx.get(f"{url}/api/v1/query", params={"query": query}, timeout=5).json()
        res = r["data"]["result"]
        return float(res[0]["value"][1]) if res else None
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--prometheus", default="http://localhost:9090")
    ap.add_argument("--load", type=int, default=0, help="send this many images to the API first")
    ap.add_argument("--image", type=Path, default=None)
    ap.add_argument("--mode", default="fast")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "reports" / "performance_report.md")
    args = ap.parse_args()

    cfg = load_config()
    s = cfg["serving"]
    models = Path(os.getenv("CXR_MODELS_DIR", PROJECT_ROOT / s["models_dir"]))
    data = Path(os.getenv("CXR_SERVING_DIR", PROJECT_ROOT / s["data_dir"]))
    lines = ["# MedVision: monitoring and performance report",
             f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC.", ""]

    # 1. model quality (test set, from the served bundles)
    lines += ["## 1. Model quality (NIH test set, 25 596 images)", "",
              "| Mode | Model | Registry version | Mean AUROC (14 labels) |", "|---|---|---|---|"]
    for mode in ("ensemble", "fast"):
        mf = models / mode / "manifest.json"
        if mf.exists():
            m = json.loads(mf.read_text())
            reg = m.get("registry") or {}
            auc = m.get("test_mean_auroc")
            lines.append(f"| {mode} | {m.get('name')} | {reg.get('name', '-')} v{reg.get('version', '-')} @{reg.get('alias', '-')} | "
                         f"{auc:.4f} |" if isinstance(auc, (int, float)) else f"| {mode} | {m.get('name')} | - | n/a |")
    lines.append("")

    # 2. load test
    if args.load:
        if not args.image:
            raise SystemExit("--load needs --image")
        t = load_test(args.url, args.image, args.load, args.mode)
        lines += [f"## 2. Load test ({args.load} sequential uploads, mode {args.mode}, {args.url})", "",
                  "| Metric | Seconds |", "|---|---|",
                  f"| median (p50) | {pct(t, 50)} |", f"| p95 | {pct(t, 95)} |", f"| max | {max(t):.2f} |",
                  f"| throughput | {len(t) / sum(t):.2f} images/s |", ""]

    # 3. production traffic, from the prediction log
    log = data / "logs" / "predictions.jsonl"
    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()] if log.exists() else []
    lines += ["## 3. Traffic and latency (prediction log)", ""]
    if rows:
        df = pd.DataFrame(rows)
        df["day"] = pd.to_datetime(df["ts"]).dt.date
        lines += [f"{len(df)} predictions from {df['day'].min()} to {df['day'].max()}.", "",
                  "| Mode | Model version | Images | Inference p50 (s) | p95 (s) | Unusual inputs |", "|---|---|---|---|---|---|"]
        for (mode, ver), g in df.groupby(["mode", df["model_version"].fillna("local")]):
            warn = g["input_warnings"].apply(lambda w: bool(w)).mean()
            lines.append(f"| {mode} | {ver} | {len(g)} | {pct(g['predict_s'], 50)} | {pct(g['predict_s'], 95)} | {warn:.0%} |")
        lines += ["", "Images per day:", "", "| Day | Images |", "|---|---|"]
        lines += [f"| {d} | {n} |" for d, n in df.groupby("day").size().tail(14).items()]
    else:
        lines.append("No prediction logged yet.")
    lines.append("")

    # 4. drift
    ds = data / "drift" / "drift_summary.json"
    lines += ["## 4. Data drift (Evidently, predictions vs test set)", ""]
    if ds.exists():
        d = json.loads(ds.read_text())
        lines += [f"- Report: {d.get('at')}, mode {d.get('mode')}, last {d.get('days')} days, {d.get('n_current')} images",
                  f"- Status: {d.get('status')}; share of drifted findings: {d.get('drifted_share')}; "
                  f"drift detected: **{d.get('drift_detected')}**",
                  f"- Drifted findings: {', '.join(d.get('drifted_findings', [])) or 'none'}",
                  "- Full report: `data/serving/drift/drift_report.html` (also logged to MLflow, experiment `cxr-serving`)"]
    else:
        lines.append("No drift report yet (`python scripts/drift_report.py`, or the Prefect flow `drift-watch`).")
    lines.append("")

    # 5. live metrics from Prometheus
    q = {"Requests per second (5 min)": "sum(rate(cxr_http_requests_total[5m]))",
         "Inference p95, seconds (1 h)": "histogram_quantile(0.95, sum by (le) (rate(cxr_prediction_latency_seconds_bucket[1h])))",
         "Errors, last 24 h": "sum(increase(cxr_errors_total[24h]))",
         "Mean flag-rate ratio vs test set (prod)": "max(cxr_drift_mean_flag_ratio)",
         "Draft reports by fallback, 24 h": 'sum(increase(cxr_reports_total{source=~"template_fallback|failed"}[24h]))',
         "Alerts received, 24 h": "sum(increase(cxr_alerts_received_total[24h]))"}
    vals = {k: prom(args.prometheus, v) for k, v in q.items()}
    lines += ["## 5. Live metrics (Prometheus)", ""]
    if any(v is not None for v in vals.values()):
        lines += ["| Metric | Value |", "|---|---|"] + [f"| {k} | {'n/a' if v is None else f'{v:.3g}'} |" for k, v in vals.items()]
    else:
        lines.append(f"Prometheus not reachable at {args.prometheus}.")
    lines.append("")

    # 6. registry history
    lines += ["## 6. Model registry", ""]
    try:
        from cxr.registry import version_by_alias
        from cxr.tracking import setup_mlflow
        setup_mlflow(cfg)
        import mlflow
        c = mlflow.MlflowClient()
        lines += ["| Model | Version | Created | Alias | Note |", "|---|---|---|---|---|"]
        for name in (s["registry"]["ensemble"], s["registry"]["fast"]):
            champ, chall = version_by_alias(name, "champion"), version_by_alias(name, "challenger")
            for v in sorted(c.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version))[-6:]:
                alias = ", ".join(a for a, mv in (("champion", champ), ("challenger", chall)) if mv and str(mv.version) == str(v.version))
                note = "rolled back" if v.tags.get("rolled_back") else v.tags.get("champion_note", "")
                lines.append(f"| {name} | {v.version} | {datetime.fromtimestamp(v.creation_timestamp / 1000):%Y-%m-%d} | {alias} | {note} |")
    except Exception as e:
        lines.append(f"Registry not reachable ({type(e).__name__}).")
    lines.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
