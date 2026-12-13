"""Model Registry operations shared by the pipeline, the Prefect flows and the CLI.

Life cycle of a model version:
  register  -> alias `challenger`   (served by the STAGING environment)
  promote   -> alias `champion`     (served by PRODUCTION), only through the quality gate:
               the challenger must beat the champion on VALIDATION AUROC by `min_gain`
  rollback  -> `champion` moves back to the version it replaced (kept in the tag previous_champion)
"""
from __future__ import annotations

from typing import Any

import mlflow
from mlflow import MlflowClient


def _client() -> MlflowClient:
    return MlflowClient()


def version_by_alias(name: str, alias: str):
    """The model version carrying `alias` (or the tag alias=... on servers without aliases), else None."""
    c = _client()
    try:
        return c.get_model_version_by_alias(name, alias)
    except Exception:
        try:
            vs = [v for v in c.search_model_versions(f"name='{name}'") if v.tags.get("alias") == alias]
        except Exception:
            return None
        return max(vs, key=lambda v: int(v.version)) if vs else None


def version_metric(mv, metric: str) -> float | None:
    """Validation metric of a version, read from its source training run."""
    if mv is None:
        return None
    run_id = mv.tags.get("source_run") or mv.run_id
    try:
        m = mlflow.get_run(run_id).data.metrics
    except Exception:
        return None
    v = m.get(metric)
    if v is None and metric.endswith("_calibrated"):
        v = m.get("best_val_mean_auroc")          # older runs: training's best validation AUROC
    return v


def set_alias(name: str, alias: str, version: str) -> None:
    c = _client()
    try:
        c.set_registered_model_alias(name, alias, str(version))
    except Exception:                            # server without alias support: tag instead
        for v in c.search_model_versions(f"name='{name}'"):
            if v.tags.get("alias") == alias:
                c.delete_model_version_tag(name, v.version, "alias")
        c.set_model_version_tag(name, str(version), "alias", alias)


def quality_gate(name: str, candidate_version: str, metric: str, min_gain: float,
                 champion_alias: str = "champion") -> dict[str, Any]:
    """Compare a candidate version with the current champion on a validation metric."""
    c = _client()
    cand = c.get_model_version(name, str(candidate_version))
    champ = version_by_alias(name, champion_alias)
    cv, pv = version_metric(cand, metric), version_metric(champ, metric)
    passed = cv is not None and (pv is None or cv >= pv + min_gain)
    return {"model": name, "candidate": str(candidate_version), "candidate_metric": cv,
            "champion": str(champ.version) if champ else None, "champion_metric": pv, "metric": metric,
            "min_gain": min_gain, "passed": bool(passed),
            "reason": ("no champion yet" if champ is None else
                       f"{metric} {cv:.4f} vs champion {pv:.4f} (needs +{min_gain})" if cv is not None and pv is not None
                       else "metric missing")}


def promote(name: str, version: str, alias: str = "champion", note: str = "") -> dict[str, Any]:
    """Point `alias` at `version`, remembering the version it replaces for rollback."""
    c = _client()
    old = version_by_alias(name, alias)
    if old is not None and str(old.version) == str(version):
        return {"model": name, "alias": alias, "version": str(version), "previous": str(version), "changed": False}
    set_alias(name, alias, version)
    if old is not None:
        c.set_model_version_tag(name, str(version), f"previous_{alias}", str(old.version))
    if note:
        c.set_model_version_tag(name, str(version), f"{alias}_note", note[:250])
    return {"model": name, "alias": alias, "version": str(version),
            "previous": str(old.version) if old else None, "changed": True}


def rollback(name: str, alias: str = "champion") -> dict[str, Any]:
    """Move `alias` back to the version it pointed at before the last promotion."""
    c = _client()
    cur = version_by_alias(name, alias)
    if cur is None:
        raise SystemExit(f"{name}@{alias} does not exist")
    prev = cur.tags.get(f"previous_{alias}")
    if not prev:
        raise SystemExit(f"{name} v{cur.version} has no previous_{alias} tag: nothing to roll back to")
    set_alias(name, alias, prev)
    c.set_model_version_tag(name, str(cur.version), "rolled_back", "true")
    return {"model": name, "alias": alias, "from": str(cur.version), "to": prev}
