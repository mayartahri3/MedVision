"""Serving predictor: one model ("fast") or an ensemble of models ("ensemble").

Reproduces EXACTLY what was evaluated:
- each member: same preprocessing as training (load_like_cache), TTA if its evaluation used TTA
- ensemble: mean of member logits, then the ENSEMBLE's Platt calibration + decision band
- Grad-CAM: per member for the flagged labels, resized to the display image and averaged

Layout of a mode directory (written by scripts/fetch_serving_models.py):
    models/<mode>/manifest.json   {"name", "members": [{"experiment", "checkpoint", "calibration"}],
                                   "calibration", "metrics"}
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from cxr.data.io import load_like_cache
from cxr.data.transforms import build_transforms
from cxr.evaluation import tta_logits
from cxr.explain.gradcam import GradCAM
from cxr.metrics import apply_platt, sigmoid
from cxr.models.factory import load_checkpoint

DISPLAY_SIZE = 512


class _Member:
    def __init__(self, entry: dict[str, Any], root: Path, device: torch.device):
        self.name = entry["experiment"]
        self.model, ckpt = load_checkpoint(root / entry["checkpoint"], device)
        self.model_name = ckpt["model_name"]
        self.labels: list[str] = ckpt["labels"]
        self.pp = ckpt["preprocess"]
        cal = json.loads((root / entry["calibration"]).read_text()) if entry.get("calibration") else {}
        self.tta = bool(cal.get("tta", False))
        self.transform = build_transforms({"preprocess": self.pp, "augment": {}}, train=False)
        self.cam = GradCAM(self.model, self.model_name)
        self.device = device

    def tensor(self, path: str | Path) -> torch.Tensor:
        return self.transform(load_like_cache(path, self.pp["cache_size"])).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def logits(self, x: torch.Tensor) -> np.ndarray:
        out = tta_logits(self.model, x) if self.tta else self.model(x)
        return out[0].float().cpu().numpy()


class ServingPredictor:
    def __init__(self, mode_dir: str | Path, device: str | None = None):
        self.root = Path(mode_dir)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.members = [_Member(m, self.root, self.device) for m in self.manifest["members"]]
        self.labels = self.members[0].labels
        for m in self.members[1:]:
            if m.labels != self.labels:
                raise ValueError(f"{m.name}: label order differs from {self.members[0].name}")
        cal = json.loads((self.root / self.manifest["calibration"]).read_text())
        self.calib = cal["per_label"]
        # older ensemble evaluations lack the validation rate: members share the same validation patients
        for m in self.manifest["members"]:
            mc = json.loads((self.root / m["calibration"]).read_text()).get("per_label", {})
            for lab, c in self.calib.items():
                for k in ("val_prevalence", "low_support", "n_val_positives"):
                    if c.get(k) is None and mc.get(lab, {}).get(k) is not None:
                        c[k] = mc[lab][k]
        self.label_auroc = self._read_auroc()
        self.name = self.manifest["name"]

    def _read_auroc(self) -> dict[str, float]:
        f = self.manifest.get("metrics")
        if not f or not (self.root / f).exists():
            return {}
        import pandas as pd
        return pd.read_csv(self.root / f, index_col=0)["auroc"].to_dict()

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "members": [m.name for m in self.members],
                "architectures": [m.model_name for m in self.members],
                "image_size": self.members[0].pp["image_size"], "tta": [m.tta for m in self.members],
                "test_auroc": self.manifest.get("test_mean_auroc"), "label_auroc": self.label_auroc}

    def predict(self, path: str | Path, explain: str = "flagged") -> dict[str, Any]:
        t0 = time.time()
        xs = [m.tensor(path) for m in self.members]
        logits = np.mean([m.logits(x) for m, x in zip(self.members, xs)], axis=0)
        t_pred = time.time() - t0

        findings = []
        for i, lab in enumerate(self.labels):
            c = self.calib[lab]
            p = float(apply_platt(logits[i], c["platt_a"], c["platt_b"]))
            status = "negative" if p < c["t_low"] else "positive" if p >= c["t_high"] else "uncertain"
            findings.append({"label": lab, "probability": round(p, 4), "raw_probability": round(float(sigmoid(logits[i])), 4),
                             "status": status, "threshold": c["threshold"], "t_low": c["t_low"], "t_high": c["t_high"],
                             "low_support": bool(c.get("low_support", False)), "prevalence": c.get("val_prevalence")})
        findings.sort(key=lambda f: f["probability"], reverse=True)

        targets = [f["label"] for f in findings if f["status"] != "negative"] if explain == "flagged" else \
            (self.labels if explain == "all" else [])
        t1 = time.time()
        heatmaps = self._cams(xs, targets) if targets else {}
        display = (load_like_cache(path, DISPLAY_SIZE) * 255).astype(np.uint8)
        for f in findings:                      # where each map is strongest, to pin labels on the image
            if f["label"] in heatmaps:
                f["peak"] = attention_peak(heatmaps[f["label"]])
        return {"findings": findings, "heatmaps": heatmaps, "image": display, "model": self.name,
                "calibrated": True, "timing": {"predict_s": round(t_pred, 2), "gradcam_s": round(time.time() - t1, 2)}}

    def _cams(self, xs: list[torch.Tensor], targets: list[str]) -> dict[str, np.ndarray]:
        acc = {t: np.zeros((DISPLAY_SIZE, DISPLAY_SIZE), np.float32) for t in targets}
        for m, x in zip(self.members, xs):
            _, cams = m.cam(x, [m.labels.index(t) for t in targets])
            for t, cam in zip(targets, cams):
                acc[t] += cv2.resize(cam.astype(np.float32), (DISPLAY_SIZE, DISPLAY_SIZE))
        out = {}
        for t, cam in acc.items():
            cam -= cam.min()
            out[t] = cam / max(float(cam.max()), 1e-8)
        return out


def attention_peak(cam: np.ndarray) -> list[float]:
    """Centre of the hottest area (>= 85% of the smoothed maximum), as [x, y] fractions of the image."""
    c = cv2.GaussianBlur(cam.astype(np.float32), (0, 0), sigmaX=cam.shape[1] / 40)
    ys, xs = np.nonzero(c >= 0.85 * float(c.max()))
    w = c[ys, xs]
    h, wd = c.shape
    if not len(w) or float(w.sum()) <= 0:                # flat map: no preferred location
        return [0.5, 0.5]
    return [round(float((xs * w).sum() / w.sum()) / wd, 3), round(float((ys * w).sum() / w.sum()) / h, 3)]


def heatmap_rgba(cam: np.ndarray) -> np.ndarray:
    """Transparent overlay: JET colours, alpha grows with attention (cold areas fully transparent)."""
    c = np.clip(cam, 0, 1)
    rgb = cv2.applyColorMap((c * 255).astype(np.uint8), cv2.COLORMAP_JET)          # BGR for cv2.imwrite
    alpha = (np.clip((c - 0.25) / 0.75, 0, 1) * 190).astype(np.uint8)
    return np.dstack([rgb, alpha])
