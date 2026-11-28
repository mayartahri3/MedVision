"""Step 6 - Grad-CAM: localisation check (pointing game) + overlay gallery.

NIH provides ~1,000 radiologist-drawn boxes (BBox_List_2017.csv) for 8 findings.
The model never saw them in training, so they let us measure whether Grad-CAM
points at the right place:

  hit      = the CAM's hottest pixel falls inside the box (+ tolerance)
  energy   = share of total CAM mass that lies inside the box
  baseline = same metrics for a trivial "always point at the image centre" guess

Part 2 - thorax check: for N test positives per label, the share of Grad-CAM
energy that falls inside the thorax (lungs, heart, mediastinum, diaphragm; from a
pretrained anatomy segmenter). Low values = the model looks at shoulders, neck,
borders or text markers (possible shortcut). The worst cases are saved as a gallery.

Usage: python scripts/gradcam_eval.py --experiment densenet121_320 [--split test|all] [--limit N]
       [--thorax-per-label 50 | --no-thorax]
Results are logged to the experiment's MLflow run (metrics explain_* + artifacts explain/).
Outputs (explain.out_dir): pointing_game.csv, pointing_summary.csv,
                            gradcam_gallery.png, explain_report.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
import mlflow
matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cxr.config import load_config  # noqa: E402
from cxr.explain.gradcam import overlay  # noqa: E402
from cxr.inference import Predictor  # noqa: E402
from cxr.tracking import start_run  # noqa: E402

BBOX_NAME_FIX = {"Infiltrate": "Infiltration"}


def load_boxes(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    df = raw.iloc[:, :6].copy()
    df.columns = ["Image Index", "label", "x", "y", "w", "h"]
    df["label"] = df["label"].replace(BBOX_NAME_FIX)
    return df


def to_model_coords(box, orig_hw, size):
    """Map a box from original-image pixels to model-input pixels (pad-to-square + resize)."""
    h, w = orig_hw
    s = max(h, w); top, left = (s - h) // 2, (s - w) // 2
    k = size / s
    x, y, bw, bh = box
    return (x + left) * k, (y + top) * k, bw * k, bh * k, k


def in_box(px, py, bx, by, bw, bh, tol):
    return (bx - tol <= px <= bx + bw + tol) and (by - tol <= py <= by + bh + tol)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--experiment", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--split", default="test", choices=["test", "all"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--thorax-per-label", type=int, default=50)
    ap.add_argument("--no-thorax", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.experiment)
    xcfg = cfg["explain"]
    out = Path(xcfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)

    ckpt = args.checkpoint or Path(cfg["train"]["checkpoint_dir"]) / "best.pt"
    calib = args.calibration or Path(cfg["eval"]["out_dir"]) / "calibration.json"
    if not Path(ckpt).exists():  # model trained in an earlier session: fetch it from its MLflow run
        from cxr.tracking import find_evaluated_run, run_id_file, setup_mlflow
        setup_mlflow(cfg)
        args.run_id = args.run_id or find_evaluated_run(cfg["experiment"]["name"], cfg["mlflow"]["experiment"])
        print(f"Downloading checkpoint + calibration from MLflow run {args.run_id}")
        ckpt = mlflow.artifacts.download_artifacts(run_id=args.run_id, artifact_path="checkpoint/best.pt",
                                                   dst_path=str(Path(cfg["train"]["checkpoint_dir"]).parent))
        calib = mlflow.artifacts.download_artifacts(run_id=args.run_id, artifact_path="eval/calibration.json",
                                                    dst_path=str(Path(cfg["eval"]["out_dir"]).parent))
        run_id_file(cfg).parent.mkdir(parents=True, exist_ok=True)
        run_id_file(cfg).write_text(args.run_id)
    pred = Predictor(ckpt, calib if Path(calib).exists() else None)
    size = pred.pp["image_size"]

    boxes = load_boxes(Path(cfg["paths"]["raw_root"]) / cfg["data"]["bbox_csv"])
    splits = pd.read_csv(Path(cfg["paths"]["processed_dir"]) / "splits.csv",
                         usecols=["Image Index", "path", "split"])
    boxes = boxes.merge(splits, on="Image Index", how="inner")
    print("Boxes per split:", boxes["split"].value_counts().to_dict())
    if args.split == "test":
        boxes = boxes[boxes["split"] == "test"]
    boxes = boxes[boxes["label"].isin(pred.labels)]
    if args.limit:
        boxes = boxes.head(args.limit)

    rows, gallery = [], {}
    for img_name, grp in boxes.groupby("Image Index"):
        path = grp["path"].iloc[0]
        orig = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if orig is None:
            continue
        disp, x = pred.preprocess(path)
        labs = grp["label"].unique().tolist()
        logits, cams = pred.cam(x, [pred.labels.index(l) for l in labs])
        for _, r in grp.iterrows():
            cam = cams[labs.index(r["label"])]
            bx, by, bw, bh, k = to_model_coords((r.x, r.y, r.w, r.h), orig.shape, size)
            tol = xcfg["pointing_tolerance_px"] * k
            py, px = np.unravel_index(np.argmax(cam), cam.shape)
            c = size / 2
            mask = np.zeros_like(cam, bool)
            mask[int(max(by, 0)):int(min(by + bh, size)) + 1, int(max(bx, 0)):int(min(bx + bw, size)) + 1] = True
            rows.append({"Image Index": img_name, "label": r["label"],
                         "prob": float(1 / (1 + np.exp(-logits[pred.labels.index(r['label'])]))),
                         "hit": in_box(px, py, bx, by, bw, bh, tol),
                         "energy_in_box": float(cam[mask].sum() / max(cam.sum(), 1e-8)),
                         "box_area_frac": float(mask.mean()),
                         "center_hit": in_box(c, c, bx, by, bw, bh, tol)})
            if len(gallery.get(r["label"], [])) < 2:
                gallery.setdefault(r["label"], []).append(
                    (overlay(disp, cam), (bx, by, bw, bh), (px, py), disp.shape[0] / size, rows[-1]["hit"]))

    if not rows:
        sys.exit("No bounding boxes matched the selected split.")
    res = pd.DataFrame(rows)
    res.to_csv(out / "pointing_game.csv", index=False)
    summ = res.groupby("label").agg(n=("hit", "size"), pointing_acc=("hit", "mean"),
                                    centre_baseline=("center_hit", "mean"),
                                    energy_in_box=("energy_in_box", "mean"),
                                    box_area=("box_area_frac", "mean"))
    summ.loc["ALL"] = [len(res), res.hit.mean(), res.center_hit.mean(),
                       res.energy_in_box.mean(), res.box_area_frac.mean()]
    summ = summ.round(3)
    summ.to_csv(out / "pointing_summary.csv")
    print(summ.to_string())

    _gallery(gallery, out / "gradcam_gallery.png")
    thorax_summary, thorax_lines = None, []
    if not args.no_thorax and args.thorax_per_label > 0:
        thorax_summary, thorax_lines = thorax_analysis(pred, cfg, out, args.thorax_per_label, args.split)
    (out / "explain_report.md").write_text("\n".join([
        "# Grad-CAM localisation (NIH bounding boxes)", "",
        f"Split: {args.split}; boxes evaluated: {len(res)}; tolerance: "
        f"{xcfg['pointing_tolerance_px']} px (1024-px space).", "",
        summ.to_markdown(), "",
        "- **pointing_acc**: hottest CAM pixel inside the box.",
        "- **centre_baseline**: same test for a fixed guess at the image centre. "
        "Grad-CAM is only informative where it clearly beats this.",
        "- **energy_in_box vs box_area**: if energy is not well above the box's share of the "
        "image, the heatmap is diffuse rather than localised.",
        *thorax_lines,
        "", "Grad-CAM shows where the model looked, not proof that its reasoning is correct."]),
        encoding="utf-8")
    if not args.no_mlflow:
        start_run(cfg, "explain", run_id=args.run_id)
        try:
            mlflow.log_metrics({"explain_pointing_acc": float(res.hit.mean()),
                                "explain_centre_baseline": float(res.center_hit.mean()),
                                "explain_energy_in_box": float(res.energy_in_box.mean()),
                                "explain_box_area": float(res.box_area_frac.mean()),
                                "explain_n_boxes": float(len(res))})
            mlflow.log_metrics({f"explain_pointing_{l}": float(v) for l, v in summ["pointing_acc"].items()
                                if l != "ALL"})
            if thorax_summary is not None:
                mlflow.log_metrics({"explain_thorax_energy": float(thorax_summary.loc["ALL", "energy_in_thorax"]),
                                    "explain_thorax_peak": float(thorax_summary.loc["ALL", "peak_in_thorax"]),
                                    "explain_thorax_area": float(thorax_summary.loc["ALL", "thorax_area"])})
                mlflow.log_metrics({f"explain_thorax_energy_{l}": float(v)
                                    for l, v in thorax_summary["energy_in_thorax"].items() if l != "ALL"})
            mlflow.log_artifacts(str(out), artifact_path="explain")
        finally:
            mlflow.end_run()
    print(f"Outputs -> {out}")


def thorax_analysis(pred, cfg, out: Path, n_per_label: int, split: str):
    """Share of Grad-CAM energy inside the thorax, for ground-truth positives of every label."""
    from cxr.explain.thorax import ThoraxSegmenter, energy_inside, peak_inside
    try:
        seg = ThoraxSegmenter()
    except Exception as e:  # torchxrayvision missing or weights not downloadable
        print(f"(thorax check skipped: {e})")
        return None, []
    size = pred.pp["image_size"]
    df = pd.read_csv(Path(cfg["paths"]["processed_dir"]) / "splits.csv")
    if split == "test":
        df = df[df["split"] == "test"]
    rng = np.random.default_rng(cfg["project"]["seed"])
    jobs = {}
    for lab in pred.labels:
        pos = df.index[df[lab] == 1].to_numpy()
        for i in rng.choice(pos, size=min(n_per_label, len(pos)), replace=False) if len(pos) else []:
            jobs.setdefault(i, []).append(lab)
    rows, worst = [], []
    for k, (i, labs) in enumerate(jobs.items()):
        disp, x = pred.preprocess(df.at[i, "cache_path"] if Path(str(df.at[i, "cache_path"])).exists()
                                  else df.at[i, "path"])
        mask = seg.mask(disp, size)
        logits, cams = pred.cam(x, [pred.labels.index(l) for l in labs])
        for lab, cam in zip(labs, cams):
            e = energy_inside(cam, mask)
            rows.append({"Image Index": df.at[i, "Image Index"], "label": lab, "energy_in_thorax": e,
                         "peak_in_thorax": peak_inside(cam, mask), "thorax_area": float(mask.mean()),
                         "view": df.at[i, "view"]})
            worst.append((e, lab, overlay(disp, cam), mask, df.at[i, "Image Index"]))
        if k % 200 == 0:
            print(f"  thorax check {k}/{len(jobs)} images", flush=True)
    if not rows:
        return None, []
    res = pd.DataFrame(rows)
    res.to_csv(out / "thorax_check.csv", index=False)
    summ = res.groupby("label").agg(n=("energy_in_thorax", "size"), energy_in_thorax=("energy_in_thorax", "mean"),
                                    peak_in_thorax=("peak_in_thorax", "mean"), thorax_area=("thorax_area", "mean"))
    summ.loc["ALL"] = [len(res), res.energy_in_thorax.mean(), res.peak_in_thorax.mean(), res.thorax_area.mean()]
    summ = summ.sort_values("energy_in_thorax").round(3)
    summ.to_csv(out / "thorax_summary.csv")
    by_view = res.groupby("view")["energy_in_thorax"].mean().round(3).to_dict()
    print(summ.to_string())

    worst.sort(key=lambda t: t[0])
    picks = worst[:8]
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 7.2), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (e, lab, img, mask, name) in zip(axes.ravel(), picks):
        ax.imshow(img)
        ax.contour(cv2.resize(mask.astype(np.uint8), img.shape[:2][::-1], interpolation=cv2.INTER_NEAREST),
                   levels=[0.5], colors="white", linewidths=1)
        ax.set_title(f"{lab}: {e:.0%} inside\n{name}", fontsize=8)
    fig.suptitle("Lowest share of Grad-CAM energy inside the thorax (white contour)")
    fig.tight_layout(); fig.savefig(out / "thorax_outliers.png", dpi=110); plt.close(fig)

    lines = ["", "## Where does the model look? (thorax check)", "",
             f"{len(res)} heatmaps on ground-truth positives ({n_per_label} per label max). "
             "Thorax = lungs, heart, mediastinum, hila, aorta, diaphragm (dilated 3%).", "",
             summ.to_markdown(), "",
             f"- Mean energy inside the thorax: **{summ.loc['ALL', 'energy_in_thorax']:.0%}**, while the "
             f"thorax covers {summ.loc['ALL', 'thorax_area']:.0%} of the image (a uniform heatmap would score that).",
             f"- By view: {by_view}",
             "- `thorax_outliers.png` shows the 8 worst cases (shoulders, neck, borders, markers).",
             "- Masks come from torchxrayvision's PSPNet (trained on ChestX-Det, a subset of NIH images); "
             "it is used for anatomy only, never for labels."]
    return summ, lines


def _gallery(gallery, path):
    items = [(lab, it) for lab, its in sorted(gallery.items()) for it in its]
    if not items:
        return
    cols = 4; rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (lab, (img, (bx, by, bw, bh), (px, py), s, hit)) in zip(axes.ravel(), items):
        ax.imshow(img)
        ax.add_patch(patches.Rectangle((bx * s, by * s), bw * s, bh * s, fill=False, ec="lime", lw=1.5))
        ax.plot(px * s, py * s, "w+", ms=12, mew=2)
        ax.set_title(f"{lab} - {'hit' if hit else 'miss'}", fontsize=9)
    fig.suptitle("Grad-CAM (green = radiologist box, + = hottest point)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
