"""Richer MLflow run pages: written summary, per-label figures and a metrics table.

Used by evaluate_logits() for new evaluations and by scripts/enrich_runs.py to backfill runs
that are already on the tracking server (from their logged eval/ artifacts, no GPU needed).

Adds to a run:
  description (mlflow.note.content)  markdown summary shown at the top of the run page
  eval/figures/roc_all.png           ROC curve of every label, operating points marked
  eval/figures/pr_all.png            precision-recall of every label with its prevalence
  eval/figures/calibration_all.png   reliability diagram of every label (calibrated)
  eval/figures/confusion_all.png     2x2 table of the "positive" call (p >= t_high) per label
  eval/figures/score_distributions.png  calibrated scores of positives vs negatives + the band
  eval/metrics_table.json            sortable per-label table (MLflow artifact table viewer)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

INK, FLAG, UNSURE, CLEAR, MUTED = "#1c2733", "#b3261e", "#a86b12", "#4c7a6e", "#8a96a3"


def _grid(n: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.9 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.axis("off")
    return plt, fig, axes


def _style(ax, title: str):
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    ax.tick_params(labelsize=7, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9d1d9")


def per_label_figures(out: Path, labels: list[str], yt: np.ndarray, pt: np.ndarray,
                      calib: dict[str, Any], table: pd.DataFrame) -> list[Path]:
    """Five figures covering every label. yt: test targets, pt: calibrated test probabilities."""
    from sklearn.metrics import precision_recall_curve, roc_curve
    figdir = Path(out) / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    pl = calib.get("per_label", {})
    usable = [i for i, _ in enumerate(labels) if 0 < yt[:, i].sum() < len(yt)]
    files = []

    def save(fig, plt, name):
        fig.tight_layout()
        fig.savefig(figdir / name, dpi=120)
        plt.close(fig)
        files.append(figdir / name)

    # ROC with the band's two operating points
    plt, fig, axes = _grid(len(usable))
    for ax, i in zip(axes, usable):
        lab, y, p = labels[i], yt[:, i], pt[:, i]
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=INK, lw=1.4)
        ax.plot([0, 1], [0, 1], color="#d9dfe5", lw=0.8, ls="--")
        for key, col in (("t_low", UNSURE), ("t_high", FLAG)):
            if lab in pl:
                t = pl[lab][key]
                ax.plot(((p >= t) & (y == 0)).sum() / max((y == 0).sum(), 1),
                        ((p >= t) & (y == 1)).sum() / max(y.sum(), 1), "o", color=col, ms=4)
        auc = table.loc[lab, "auroc"] if lab in table.index else float("nan")
        _style(ax, f"{lab.replace('_', ' ')}  AUROC {auc:.3f}")
    fig.suptitle("ROC on the test set (ochre = t_low, red = t_high operating point)", fontsize=11, color=INK)
    save(fig, plt, "roc_all.png")

    # precision-recall
    plt, fig, axes = _grid(len(usable))
    for ax, i in zip(axes, usable):
        y, p = yt[:, i], pt[:, i]
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=INK, lw=1.4)
        ax.axhline(y.mean(), color=MUTED, lw=0.8, ls="--")
        ax.set_ylim(0, 1)
        _style(ax, f"{labels[i].replace('_', ' ')}  prev {y.mean():.1%}")
    fig.suptitle("Precision-recall on the test set (dashed = prevalence)", fontsize=11, color=INK)
    save(fig, plt, "pr_all.png")

    # reliability (calibrated), quantile bins because most scores are small
    plt, fig, axes = _grid(len(usable))
    for ax, i in zip(axes, usable):
        y, p = yt[:, i], pt[:, i]
        edges = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
        mp = [p[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()]
        my = [y[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()]
        hi = max(max(mp + my), 0.05) * 1.1
        ax.plot([0, hi], [0, hi], color="#d9dfe5", lw=0.8, ls="--")
        ax.plot(mp, my, "o-", color=INK, ms=3, lw=1.2)
        ax.set_xlim(0, hi); ax.set_ylim(0, hi)
        _style(ax, labels[i].replace("_", " "))
    fig.suptitle("Calibration on the test set (predicted vs observed rate, deciles)", fontsize=11, color=INK)
    save(fig, plt, "calibration_all.png")

    # confusion of the positive call
    plt, fig, axes = _grid(len(usable))
    for ax, i in zip(axes, usable):
        lab, y, p = labels[i], yt[:, i], pt[:, i]
        t = pl.get(lab, {}).get("t_high", 0.5)
        call = p >= t
        m = np.array([[((~call) & (y == 0)).sum(), (call & (y == 0)).sum()],
                      [((~call) & (y == 1)).sum(), (call & (y == 1)).sum()]])
        ax.imshow(m / m.sum(axis=1, keepdims=True).clip(1), cmap="Blues", vmin=0, vmax=1)
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{m[r, c]:,}", ha="center", va="center", fontsize=8,
                        color="white" if m[r, c] / max(m[r].sum(), 1) > 0.6 else INK)
        ax.set_xticks([0, 1], ["not flagged", "flagged"]); ax.set_yticks([0, 1], ["absent", "present"])
        _style(ax, lab.replace("_", " "))
    fig.suptitle("Positive call (p >= t_high) vs ground truth, test set (colour = row share)",
                 fontsize=11, color=INK)
    save(fig, plt, "confusion_all.png")

    # score distributions and the band
    plt, fig, axes = _grid(len(usable))
    for ax, i in zip(axes, usable):
        lab, y, p = labels[i], yt[:, i], pt[:, i]
        bins = np.linspace(0, max(np.quantile(p, 0.995), 0.05), 40)
        ax.hist(p[y == 0], bins=bins, color=MUTED, alpha=0.6, density=True, label="absent")
        ax.hist(p[y == 1], bins=bins, color=FLAG, alpha=0.6, density=True, label="present")
        if lab in pl:
            ax.axvspan(pl[lab]["t_low"], pl[lab]["t_high"], color=UNSURE, alpha=0.15, lw=0)
        _style(ax, lab.replace("_", " "))
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Calibrated scores by ground truth (shaded = uncertain band)", fontsize=11, color=INK)
    save(fig, plt, "score_distributions.png")
    return files


def run_description(meta: dict[str, Any], summary: dict[str, Any], table: pd.DataFrame,
                    focus: list[str], explain: pd.DataFrame | None = None,
                    members: list[str] | None = None) -> str:
    """Markdown summary for the top of the MLflow run page."""
    f = lambda k, d=4: (f"{summary[k]:.{d}f}" if isinstance(summary.get(k), (int, float))  # noqa: E731
                        and summary[k] == summary[k] else "n/a")
    name = meta.get("experiment") or meta.get("model_name", "model")
    what = (f"Ensemble (mean of logits) of {', '.join(members)}." if members else
            f"{meta.get('model_name')} at {meta.get('image_size')} px, best epoch {meta.get('epoch', '?')}, "
            f"TTA {'on' if meta.get('tta') else 'off'}.")
    lines = [f"## {name}", "", what,
             "Data: NIH ChestX-ray14, official test list; validation = 10% of training patients "
             "(patient-level, no leakage). Calibration and thresholds are fitted on validation only.", "",
             "| Metric | Test |", "|---|---|",
             f"| Mean AUROC, 14 labels | **{f('test_mean_auroc_14')}** |",
             f"| Mean AUROC, focus labels | {f('test_mean_auroc_focus')} |",
             f"| AUROC on PA / AP views | {f('test_mean_auroc_14_PA')} / {f('test_mean_auroc_14_AP')} |",
             f"| Calibration error (ECE) raw -> calibrated | {f('test_mean_ece_raw', 3)} -> "
             f"{f('test_mean_ece_calibrated', 3)} |",
             f"| Uncertain focus findings per image | {f('uncertain_per_image_focus', 2)} |", ""]
    cols = [c for c in ("n_pos", "auroc", "auroc_ci_low", "auroc_ci_high", "sens_positive", "spec_positive",
                        "ppv_positive", "pct_uncertain") if c in table]
    show = table.loc[[l for l in focus if l in table.index], cols].copy()
    lines += ["### Focus findings", "", show.round(3).to_markdown(), ""]
    best = table["auroc"].dropna().sort_values()
    if len(best):
        lines += [f"Strongest: {best.index[-1].replace('_', ' ')} ({best.iloc[-1]:.3f}). "
                  f"Weakest: {best.index[0].replace('_', ' ')} ({best.iloc[0]:.3f}).", ""]
    if explain is not None and len(explain):
        acc = explain["pointing_acc"].mean() if "pointing_acc" in explain else float("nan")
        lines += [f"Grad-CAM pointing game on NIH boxes: mean accuracy {acc:.2f} "
                  "(see explain/explain_report.md).", ""]
    lines += ["Artifacts: `eval/eval_report.md` (full report), `eval/figures/` (every label), "
              "`eval/metrics_table.json`, `checkpoint/best.pt`."]
    return "\n".join(lines)


def log_enrichment(out: Path, labels: list[str], yt: np.ndarray, pt: np.ndarray, calib: dict[str, Any],
                   table: pd.DataFrame, summary: dict[str, Any], meta: dict[str, Any], focus: list[str],
                   explain: pd.DataFrame | None = None, members: list[str] | None = None,
                   log: bool = True, log_files: bool = True) -> str:
    """Make figures + description; log them into the ACTIVE MLflow run when log=True
    (log_files=False when the caller uploads the whole eval folder itself)."""
    files = per_label_figures(out, labels, yt, pt, calib, table)
    desc = run_description(meta, summary, table, focus, explain, members)
    (Path(out) / "run_description.md").write_text(desc, encoding="utf-8")
    if log:
        import mlflow
        mlflow.set_tag("mlflow.note.content", desc)
        for fp in files if log_files else []:
            mlflow.log_artifact(str(fp), artifact_path="eval/figures")
        t = table.reset_index().rename(columns={"index": "label"})
        t = t.replace({np.nan: None})
        try:
            mlflow.log_table(t, artifact_file="eval/metrics_table.json")
        except Exception:  # older clients
            mlflow.log_text(t.to_json(orient="records"), "eval/metrics_table.json")
    return desc


def load_json(p: Path) -> dict[str, Any]:
    return json.loads(Path(p).read_text()) if Path(p).exists() else {}
