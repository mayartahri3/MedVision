"""Step 5 - evaluate one experiment and log it to the SAME MLflow run as its training.

- predicts VAL and TEST (with and without test-time augmentation)
- Platt calibration + uncertainty band fitted on VAL (see cxr/evaluation.py)
- full TEST report: AUROC with patient-bootstrap CIs, decision metrics, status
  distribution, per-image uncertainty, calibration, PA vs AP, band-width sweep
- logits saved (eval/logits.npz) so ensembles can be built later without a GPU

Usage: python scripts/evaluate.py --experiment densenet121_320
       python scripts/evaluate.py --checkpoint path/best.pt --run-id <id>   # attach to any run
       python scripts/evaluate.py --experiment X --from-logits   # CPU only: re-apply calibration /
           decision bands to the saved logits (from MLflow or the local eval folder), same run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlflow
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cxr.config import load_config  # noqa: E402
from cxr.evaluation import evaluate_logits  # noqa: E402
from cxr.tracking import start_run  # noqa: E402

# image / model modules (MONAI, torchvision) are imported inside main(): the CPU
# re-evaluation from saved logits (--from-logits) must not need them.


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--experiment", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--run-id", default=None, help="MLflow run to log into (default: the experiment's run)")
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--n-bootstrap", type=int, default=None)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--from-logits", action="store_true",
                    help="no GPU: reuse eval/logits.npz (local or MLflow) with the current eval config")
    args = ap.parse_args()

    cfg = load_config(args.config, args.experiment)
    if args.batch_size:
        cfg["loader"]["batch_size"] = args.batch_size
    if args.workers is not None:
        cfg["loader"]["num_workers"] = args.workers
    if args.n_bootstrap is not None:
        cfg["eval"]["n_bootstrap"] = args.n_bootstrap
    use_tta = cfg["eval"]["tta"] and not args.no_tta
    out = Path(cfg["eval"]["out_dir"])
    if args.from_logits:
        return reevaluate(cfg, args, out)

    from train import predict

    from cxr.data.dataset import make_loaders
    from cxr.evaluation import tta_logits
    from cxr.metrics import mean_auroc, sigmoid
    from cxr.models.factory import load_checkpoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = args.checkpoint or Path(cfg["train"]["checkpoint_dir"]) / "best.pt"
    model, ckpt = load_checkpoint(ckpt_path, device)
    labels = ckpt["labels"]
    nih = [l for l in cfg["labels"]["nih"] if l in labels]
    # evaluate with the preprocessing the model was trained with
    cfg["preprocess"].update(ckpt["preprocess"])
    print(f"{ckpt.get('experiment', '?')}: {ckpt['model_name']} @ {cfg['preprocess']['image_size']} px, "
          f"epoch {ckpt['epoch']}, val mean AUROC {ckpt['metrics']['val_mean_auroc']:.4f}")

    loaders = make_loaders(cfg, subset=args.subset)
    amp = device.type == "cuda"
    lv, yv = predict(model, loaders["val"], device, amp)
    lt, yt = predict(model, loaders["test"], device, amp)
    extra = {"test_mean_auroc_14_no_tta": mean_auroc(yt, sigmoid(lt), labels, nih)}
    if use_tta:
        lv, _ = predict(model, loaders["val"], device, amp, tta_fn=tta_logits)
        lt, _ = predict(model, loaders["test"], device, amp, tta_fn=tta_logits)
        extra["test_mean_auroc_14_tta"] = mean_auroc(yt, sigmoid(lt), labels, nih)
        print(f"TTA: {extra['test_mean_auroc_14_no_tta']:.4f} -> {extra['test_mean_auroc_14_tta']:.4f}")

    meta = {"experiment": ckpt.get("experiment", cfg["experiment"]["name"]), "model_name": ckpt["model_name"],
            "image_size": cfg["preprocess"]["image_size"], "cache_size": cfg["preprocess"]["cache_size"],
            "normalization": cfg["preprocess"]["normalization"], "tta": use_tta, "epoch": ckpt["epoch"],
            "checkpoint": str(ckpt_path)}

    run = None if args.no_mlflow else start_run(cfg, "evaluate", run_id=args.run_id)
    try:
        summary = evaluate_logits(lv, yv, lt, yt, loaders["test"].dataset.df, labels, cfg, out, meta,
                                  val_ids=loaders["val"].dataset.df["Image Index"].values,
                                  extra_metrics=extra, log_to_mlflow=run is not None)
    finally:
        if run is not None:
            mlflow.end_run()
    for k in ("test_mean_auroc_14", "test_mean_auroc_focus", "test_mean_ece_calibrated",
              "uncertain_per_image_focus", "pct_images_any_uncertain_focus"):
        print(f"{k:34s} {summary[k]:.4f}")
    print(f"Outputs -> {out}")


def reevaluate(cfg, args, out: Path) -> None:
    """Re-run calibration + decision policy + test report on saved logits (CPU, minutes)."""
    import pandas as pd

    from cxr.tracking import find_evaluated_run, load_eval_logits, setup_mlflow
    local = out if (out / "logits.npz").exists() else None
    run_id = args.run_id
    if local is None:
        setup_mlflow(cfg)
        run_id = run_id or find_evaluated_run(cfg["experiment"]["name"], cfg["mlflow"]["experiment"])
        print(f"Using logits of MLflow run {run_id}")
    d, old = load_eval_logits(run_id, local)
    labels = [str(x) for x in d["labels"]]
    if "test_patients" in d:
        test_df = pd.DataFrame({"Image Index": d["test_ids"], "Patient ID": d["test_patients"],
                                "view": d["test_views"]})
    else:  # older logits files: recover patient / view from splits.csv
        sp = pd.read_csv(Path(cfg["paths"]["processed_dir"]) / "splits.csv")
        test_df = pd.DataFrame({"Image Index": d["test_ids"]}).merge(
            sp[["Image Index", "Patient ID", "view"]], on="Image Index", how="left")
    for i, lab in enumerate(labels):
        test_df[lab] = d["test_targets"][:, i]
    meta = {k: old.get(k) for k in ("experiment", "model_name", "image_size", "cache_size", "normalization",
                                    "tta", "epoch", "checkpoint")}
    meta["experiment"] = meta["experiment"] or cfg["experiment"]["name"]
    run = None if args.no_mlflow else start_run(cfg, "re-evaluate", run_id=run_id)
    try:
        s = evaluate_logits(d["val_logits"], d["val_targets"], d["test_logits"], d["test_targets"], test_df,
                            labels, cfg, out, meta, val_ids=d.get("val_ids"), log_to_mlflow=run is not None)
    finally:
        if run is not None:
            mlflow.end_run()
    print(f"Re-evaluated {meta['experiment']}: test AUROC {s['test_mean_auroc_14']:.4f}, "
          f"uncertain focus labels/image {s['uncertain_per_image_focus']:.2f}, "
          f"images with >=1 uncertain {s['pct_images_any_uncertain_focus']:.0%} -> {out}")


if __name__ == "__main__":
    main()
