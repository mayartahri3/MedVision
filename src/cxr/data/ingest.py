"""Ingestion of new labelled chest X-rays (continuous training input).

Drop a batch as a folder under <incoming_dir>/inbox/ (e.g. data/incoming/inbox/batch_2026_12/): a CSV in the NIH format
(Image Index, Finding Labels, Patient ID, Patient Age, Patient Gender, View Position) and the
image files (any sub-folder). ingest_batch() validates it, moves the accepted images into
<incoming_dir>/images/ (one folder, versioned with DVC), appends their rows to accepted.csv
(merged into the training split by prepare_data), writes reports/<batch>.json and removes the
drop folder. The flow then commits images.dvc, accepted.csv and the report to git.

Checks (each rejected row keeps its reason in the batch report):
  schema         required columns present
  labels         every finding is one of the 14 NIH labels or "No Finding"
  view           frontal only (PA / AP)
  image          file exists and can be read as an X-ray
  duplicate      image name already in the dataset or the accepted pool
  leakage        patient belongs to the validation or test split (would contaminate evaluation)
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED = ["Image Index", "Finding Labels", "Patient ID", "Patient Age", "Patient Gender", "View Position"]


def _index_images(folder: Path) -> dict[str, str]:
    out = {}
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.dcm"):
        for p in folder.rglob(ext):
            out.setdefault(p.name, str(p.resolve()))
    return out


def validate_batch(batch_dir: Path, nih_labels: list[str], views: list[str], splits: pd.DataFrame | None,
                   accepted: pd.DataFrame | None, check_images: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (accepted rows with an absolute `path`, rejected rows with a `reason`)."""
    csvs = sorted(batch_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV in {batch_dir}")
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Batch {batch_dir.name}: missing columns {missing}")

    allowed = set(nih_labels) | {"No Finding"}
    images = _index_images(batch_dir)
    known = set(splits["Image Index"]) if splits is not None else set()
    known |= set(accepted["Image Index"]) if accepted is not None and len(accepted) else set()
    held = splits[splits["split"].isin(["val", "test"])]["Patient ID"] if splits is not None else pd.Series(dtype=int)
    held = set(held.astype(str))

    reasons = []
    for _, r in df.iterrows():
        labels = [x.strip() for x in str(r["Finding Labels"]).split("|")]
        if not all(x in allowed for x in labels):
            reasons.append(f"labels: unknown {[x for x in labels if x not in allowed]}")
        elif r["View Position"] not in views:
            reasons.append(f"view: {r['View Position']} is not frontal")
        elif r["Image Index"] in known:
            reasons.append("duplicate: image already in the dataset")
        elif str(r["Patient ID"]) in held:
            reasons.append("leakage: patient is in the validation or test split")
        elif r["Image Index"] not in images:
            reasons.append("image: file not found in the batch folder")
        elif check_images and not _readable(images[r["Image Index"]]):
            reasons.append("image: unreadable file")
        else:
            reasons.append("")
    df["reason"] = reasons
    df["path"] = df["Image Index"].map(images)
    ok = df[df.reason == ""].drop(columns="reason").drop_duplicates("Image Index")
    return ok, df[df.reason != ""]


def _readable(path: str) -> bool:
    try:
        from cxr.data.io import read_xray
        img = read_xray(path)
        return img is not None and img.size > 0
    except Exception:
        return False


def ingest_batch(batch_dir: str | Path, cfg: dict[str, Any], incoming_dir: str | Path,
                 check_images: bool = True) -> dict[str, Any]:
    batch_dir, incoming_dir = Path(batch_dir), Path(incoming_dir)
    splits_f = Path(cfg["paths"]["processed_dir"]) / "splits.csv"
    splits = pd.read_csv(splits_f, usecols=["Image Index", "Patient ID", "split"]) if splits_f.exists() else None
    acc_f = incoming_dir / "accepted.csv"
    accepted = pd.read_csv(acc_f) if acc_f.exists() else None
    ok, bad = validate_batch(batch_dir, cfg["labels"]["nih"], cfg["split"]["views"], splits, accepted, check_images)
    ok = ok.assign(batch=batch_dir.name, ingested_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    images_dir, reports = incoming_dir / "images", incoming_dir / "reports"
    images_dir.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    root = incoming_dir.resolve().parents[1]                   # repository root (incoming_dir = data/incoming)
    rel = []
    for src in ok["path"]:
        dst = images_dir / Path(src).name
        shutil.move(src, dst)
        rel.append(dst.resolve().relative_to(root).as_posix())   # portable path, resolved by prepare_data
    ok["path"] = rel
    if len(ok):
        merged = pd.concat([accepted, ok], ignore_index=True) if accepted is not None and len(accepted) else ok
        merged.to_csv(acc_f, index=False)
    report = {"batch": batch_dir.name, "rows": int(len(ok) + len(bad)), "accepted": int(len(ok)),
              "rejected": int(len(bad)), "reasons": bad["reason"].str.split(":").str[0].value_counts().to_dict(),
              "accepted_total": int(len(ok) + (len(accepted) if accepted is not None else 0)),
              "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (reports / f"{batch_dir.name}.json").write_text(json.dumps(report, indent=2))
    if len(bad):
        bad.drop(columns=["path"]).to_csv(reports / f"{batch_dir.name}_rejected.csv", index=False)
    shutil.rmtree(batch_dir)
    return report


def pending_batches(incoming_dir: str | Path) -> list[Path]:
    """Drop folders waiting for ingestion: every folder in <incoming_dir>/inbox/."""
    d = Path(incoming_dir) / "inbox"
    return sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith(".")) if d.exists() else []
