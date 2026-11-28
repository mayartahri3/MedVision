"""Thorax mask from a pretrained anatomy segmenter, to measure WHERE Grad-CAM looks.

Uses torchxrayvision's PSPNet (14 chest structures). The thorax region =
lungs + heart + mediastinum + hila + aorta + diaphragm, slightly dilated so the
coarse (7x7 / 10x10) Grad-CAM grid is not penalised at the borders.
Shoulders (scapula, clavicle above the lung apex), neck, text markers and
image borders fall OUTSIDE.

Caveat for the report: the segmenter was trained on ChestX-Det, whose images
come from NIH ChestX-ray14. It is only used to draw anatomy masks (never labels),
so it does not affect the classification results.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

THORAX_PARTS = ["Left Lung", "Right Lung", "Heart", "Mediastinum", "Left Hilus Pulmonis",
                "Right Hilus Pulmonis", "Aorta", "Facies Diaphragmatica"]


class ThoraxSegmenter:
    def __init__(self, device: str | torch.device | None = None, margin: float = 0.03):
        import torchxrayvision as xrv  # optional dependency, imported lazily
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = xrv.baseline_models.chestx_det.PSPNet().to(self.device).eval()
        self.idx = [self.model.targets.index(p) for p in THORAX_PARTS]
        self.margin = margin

    @torch.no_grad()
    def mask(self, gray_uint8: np.ndarray, out_size: int) -> np.ndarray:
        """gray_uint8: HxW image (any size) -> boolean thorax mask out_size x out_size."""
        img = cv2.resize(gray_uint8, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
        x = torch.from_numpy(img / 255.0 * 2048.0 - 1024.0)[None, None].to(self.device)
        prob = torch.sigmoid(self.model(x))[0, self.idx].max(0).values.cpu().numpy()
        m = (prob > 0.5).astype(np.uint8)
        k = max(3, int(self.margin * 512) | 1)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        return cv2.resize(m, (out_size, out_size), interpolation=cv2.INTER_NEAREST).astype(bool)


def energy_inside(cam: np.ndarray, mask: np.ndarray) -> float:
    """Share of the Grad-CAM mass that lies inside the mask."""
    return float(cam[mask].sum() / max(cam.sum(), 1e-8))


def peak_inside(cam: np.ndarray, mask: np.ndarray) -> bool:
    py, px = np.unravel_index(np.argmax(cam), cam.shape)
    return bool(mask[py, px])
