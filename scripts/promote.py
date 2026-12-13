"""Promote, check or roll back served models in the MLflow Model Registry.

    python scripts/promote.py status                       # who is champion / challenger
    python scripts/promote.py gate --model cxr-fast        # would the challenger pass the quality gate?
    python scripts/promote.py promote --model cxr-fast     # challenger -> champion (if it passes the gate)
    python scripts/promote.py promote --model cxr-fast --version 3 --force
    python scripts/promote.py rollback --model cxr-fast    # champion -> the version it replaced

Production picks the new champion up at its next start (deploy/deploy.ps1 or the CD workflow).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cxr.config import load_config, load_params  # noqa: E402
from cxr.registry import promote, quality_gate, rollback, version_by_alias, version_metric  # noqa: E402
from cxr.tracking import setup_mlflow  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["status", "gate", "promote", "rollback"])
    ap.add_argument("--model", default=None, help="registered model (default: both served models)")
    ap.add_argument("--version", default=None, help="version to promote (default: the challenger)")
    ap.add_argument("--force", action="store_true", help="promote even if the quality gate fails")
    args = ap.parse_args()
    cfg = load_config()
    setup_mlflow(cfg)
    reg = cfg["serving"]["registry"]
    pp = load_params().get("pipeline", {}).get("promote", {})
    metric, gain = pp.get("metric", "val_mean_auroc_14_calibrated"), float(pp.get("min_gain", 0.0))
    models = [args.model] if args.model else [reg["ensemble"], reg["fast"]]

    for name in models:
        if args.action == "status":
            for alias in ("champion", "challenger"):
                mv = version_by_alias(name, alias)
                print(f"{name}@{alias}: " + (f"v{mv.version} ({mv.tags.get('experiment') or mv.tags.get('registered_from', '')}, "
                                             f"{metric}={version_metric(mv, metric)})" if mv else "none"))
        elif args.action == "rollback":
            print(json.dumps(rollback(name), indent=2))
        else:
            version = args.version or (lambda mv: mv.version if mv else None)(version_by_alias(name, "challenger"))
            if version is None:
                print(f"{name}: no challenger to evaluate")
                continue
            gate = quality_gate(name, version, metric, gain)
            print(json.dumps(gate, indent=2))
            if args.action == "promote":
                if gate["passed"] or args.force:
                    print(json.dumps(promote(name, version, note="forced" if args.force and not gate["passed"] else gate["reason"]), indent=2))
                else:
                    raise SystemExit(f"{name} v{version} did not pass the quality gate (use --force to override)")


if __name__ == "__main__":
    main()
