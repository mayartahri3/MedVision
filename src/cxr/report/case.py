"""Structured case: the ONLY facts the report generator may use.

Built from the Predictor output (image + Grad-CAM) or from saved calibrated
probabilities (evaluation without images). Everything the LLM writes is checked
against this object by guardrails.py.
"""
from __future__ import annotations

from typing import Any

import numpy as np

# label -> (radiology term, lexicon used by the guardrails to detect mentions)
TERMS: dict[str, tuple[str, list[str]]] = {
    "Atelectasis": ("atelectasis", ["atelectasis", "atelectatic", "volume loss"]),
    "Cardiomegaly": ("cardiomegaly (enlarged cardiac silhouette)",
                     ["cardiomegaly", "cardiac silhouette is enlarged", "enlarged cardiac silhouette",
                      "cardiac enlargement", "enlarged heart", "heart is enlarged"]),
    "Effusion": ("pleural effusion", ["effusion", "pleural fluid"]),
    "Infiltration": ("pulmonary infiltrate", ["infiltrat"]),
    "Mass": ("pulmonary mass", ["mass"]),
    "Nodule": ("pulmonary nodule", ["nodule", "nodular"]),
    "Pneumonia": ("pneumonia", ["pneumonia", "pneumonic"]),
    "Pneumothorax": ("pneumothorax", ["pneumothora"]),
    "Consolidation": ("consolidation", ["consolidat"]),
    "Edema": ("pulmonary edema", ["edema", "oedema"]),
    "Emphysema": ("emphysema", ["emphysema", "hyperinflat", "hyperexpan"]),
    "Fibrosis": ("pulmonary fibrosis", ["fibrosis", "fibrotic"]),
    "Pleural_Thickening": ("pleural thickening", ["pleural thickening", "thickened pleura"]),
    "Hernia": ("hiatal hernia", ["hernia"]),
    "Lung_Opacity": ("lung opacity", ["opacit", "airspace disease"]),
}


def term(label: str) -> str:
    return TERMS.get(label, (label.replace("_", " ").lower(), []))[0]


def attention_region(cam: np.ndarray | None) -> dict[str, str] | None:
    """Coarse location of the hottest Grad-CAM area, in PATIENT orientation.

    Assumes standard radiographic display (patient's right on the viewer's left).
    """
    if cam is None or not np.isfinite(cam).all() or cam.max() <= 0:
        return None
    h, w = cam.shape
    hot = cam >= 0.6 * cam.max()
    ys, xs = np.nonzero(hot)
    weights = cam[hot]
    cx, cy = float(np.average(xs, weights=weights)) / w, float(np.average(ys, weights=weights)) / h
    left_img = float(cam[:, : w // 2][hot[:, : w // 2]].sum())
    right_img = float(cam[:, w // 2:][hot[:, w // 2:]].sum())
    tot = max(left_img + right_img, 1e-8)
    if min(left_img, right_img) / tot > 0.3:
        side = "bilateral"
    elif cx < 0.45:
        side = "right"      # viewer's left = patient's right
    elif cx > 0.55:
        side = "left"
    else:
        side = "central"
    zone = "upper" if cy < 1 / 3 else "middle" if cy < 2 / 3 else "lower"
    text = f"{side} {zone} zone" if side in ("right", "left") else f"{side}, {zone} zone"
    return {"side": side, "zone": zone, "text": text}


def build_case(findings: list[dict[str, Any]], cfg: dict[str, Any],
               heatmaps: dict[str, np.ndarray] | None = None,
               label_auroc: dict[str, float] | None = None,
               study: dict[str, Any] | None = None) -> dict[str, Any]:
    """findings: [{label, probability, status, low_support?}, ...] (Predictor format)."""
    focus = cfg["labels"]["focus"]
    weak = cfg["report"]["weak_label_auroc"]
    heatmaps = heatmaps or {}
    label_auroc = label_auroc or {}

    def item(f):
        lab = f["label"]
        reg = attention_region(heatmaps.get(lab)) if lab in heatmaps else None
        auc = label_auroc.get(lab)
        prev = f.get("prevalence")
        return {"label": lab, "term": term(lab), "probability": round(float(f["probability"]), 2),
                # dataset baseline: a flagged 0.08 for a 2%-prevalence finding is ~4x the usual rate
                "baseline_rate": round(float(prev), 2) if prev else None,
                "times_baseline": round(float(f["probability"]) / prev, 1) if prev else None,
                "status": f["status"], "attention_region": reg["text"] if reg else None,
                "attention_side": reg["side"] if reg else None,
                "low_support": bool(f.get("low_support", False)),
                "reliability": ("limited" if (auc is not None and auc < weak) or f.get("low_support")
                                else "standard")}

    ordered = sorted(findings, key=lambda f: -float(f["probability"]))
    positive = [item(f) for f in ordered if f["status"] == "positive"]
    uncertain = [item(f) for f in ordered if f["status"] == "uncertain"]
    neg_focus = [item(f) for f in ordered if f["status"] == "negative" and f["label"] in focus]
    n_other_neg = sum(1 for f in ordered if f["status"] == "negative" and f["label"] not in focus)

    limitations = ["AI model trained on NIH ChestX-ray14 (labels text-mined from reports); not clinically validated.",
                   "Probabilities are calibrated on a validation set and are estimates, not certainties.",
                   "Attention regions come from Grad-CAM, are approximate and assume standard image orientation."]
    for it in positive + uncertain:
        if it["low_support"]:
            limitations.append(f"{it['term'].capitalize()}: too few validation cases; thresholds are unstable.")
        elif it["reliability"] == "limited":
            limitations.append(f"{it['term'].capitalize()}: the model's discrimination for this finding is "
                               "limited; interpret with caution.")
    if not positive and not uncertain:
        limitations.append("A negative AI result does not exclude disease.")

    return {"study": {"modality": "Chest radiograph, frontal view", **(study or {})},
            "positive": positive, "uncertain": uncertain, "negative_focus": neg_focus,
            "other_negative_count": n_other_neg, "limitations": limitations,
            "allowed_recommendations": cfg["report"]["allowed_recommendations"]}


def findings_from_probabilities(probs: dict[str, float], calibration: dict[str, Any]) -> list[dict[str, Any]]:
    """Statuses from calibrated probabilities + calibration.json (evaluation without images)."""
    out = []
    for lab, p in probs.items():
        c = calibration["per_label"][lab]
        status = "negative" if p < c["t_low"] else "positive" if p >= c["t_high"] else "uncertain"
        out.append({"label": lab, "probability": float(p), "status": status,
                    "low_support": bool(c.get("low_support", False)), "prevalence": c.get("val_prevalence")})
    return out
