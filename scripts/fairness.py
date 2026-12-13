"""Subgroup analysis of the selected model on the NIH test set: sex, age band and X-ray view.

For every subgroup and finding: AUROC with a patient-level bootstrap 95% CI, sensitivity and
specificity of the "flagged" call (p >= t_high), sensitivity of "not dismissed" (p >= t_low), and
calibration-in-the-large (mean predicted probability vs observed rate). Uses the calibrated test
predictions the evaluation already saved (eval/test_predictions.csv) and the patient metadata in
splits.csv, so nothing is re-run on the GPU.

Writes fairness/ (CSV tables, report, figure) locally and logs them into the model's MLflow run,
with metrics fairness_auroc_<group>_<value> and fairness_max_gap_<group>.

    python scripts/fairness.py                         # the selected model
    python scripts/fairness.py --experiment efficientnet_v2_s_320
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cxr.config import load_config  # noqa: E402
from cxr.metrics import bootstrap_auroc_ci, safe_auc  # noqa: E402
from cxr.tracking import setup_mlflow  # noqa: E402

AGE_BANDS = [(0, 18, "under 18"), (18, 40, "18-39"), (40, 60, "40-59"), (60, 80, "60-79"), (80, 200, "80+")]
MIN_POS = 20          # fewer positives than this in a subgroup: AUROC not reported (too unstable)


def age_band(a: float) -> str | None:
    if a != a:
        return None
    return next((name for lo, hi, name in AGE_BANDS if lo <= a < hi), None)


def find_run(exp: str, experiment: str | None) -> pd.Series:
    if experiment is None:
        comp = mlflow.search_runs(experiment_names=[exp], filter_string="tags.type = 'comparison'",
                                  order_by=["attributes.start_time DESC"], max_results=1)
        if comp.empty:
            raise SystemExit("No comparison run found: pass --experiment")
        experiment = comp.iloc[0]["tags.selected_experiment"]
    runs = mlflow.search_runs(experiment_names=[exp], order_by=["attributes.start_time DESC"],
                              filter_string=f"tags.experiment = '{experiment}' and metrics.test_mean_auroc_14 > 0")
    if runs.empty:
        raise SystemExit(f"No evaluated run for {experiment}")
    return runs.iloc[0]


def subgroup_table(df: pd.DataFrame, labels: list[str], calib: dict, col: str, n_boot: int) -> pd.DataFrame:
    rows = []
    for value, g in df.groupby(col):
        for lab in labels:
            y, p = g[lab].values.astype(int), g[f"p_{lab}"].values
            c = calib[lab]
            npos = int(y.sum())
            row = {"group": col, "value": value, "label": lab, "n_images": len(g),
                   "n_patients": g["Patient ID"].nunique(), "n_pos": npos,
                   "prevalence": round(float(y.mean()), 4), "mean_predicted": round(float(p.mean()), 4)}
            if npos >= MIN_POS and npos < len(y):
                lo, hi = bootstrap_auroc_ci(y, p, g["Patient ID"].values, n_boot)
                row.update(auroc=round(safe_auc(y, p), 4), auroc_ci_low=round(lo, 4), auroc_ci_high=round(hi, 4))
            flag, keep = p >= c["t_high"], p >= c["t_low"]
            if npos:
                row["sens_flagged"] = round(float(flag[y == 1].mean()), 4)
                row["sens_not_dismissed"] = round(float(keep[y == 1].mean()), 4)
            if (y == 0).any():
                row["spec_flagged"] = round(float((~flag[y == 0]).mean()), 4)
            rows.append(row)
    return pd.DataFrame(rows)


def figure(t: pd.DataFrame, labels: list[str], out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = ["sex", "age_band", "view"]
    titles = {"sex": "Sex", "age_band": "Age", "view": "View"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 0.42 * len(labels) + 1.6), sharey=True)
    marks = ["o", "s", "^", "D", "v"]
    colors = ["#0f5c6e", "#c98a0e", "#7b5ea7", "#3f7d6b", "#b3261e"]
    for ax, gname in zip(axes, groups):
        sub = t[t.group == gname]
        values = [v for v in sub.value.unique()]
        for k, v in enumerate(values):
            s = sub[sub.value == v].set_index("label").reindex(labels)
            yy = np.arange(len(labels)) + (k - (len(values) - 1) / 2) * 0.16
            ok = s["auroc"].notna().values
            ax.errorbar(s["auroc"].values[ok], yy[ok],
                        xerr=[(s["auroc"] - s["auroc_ci_low"]).values[ok], (s["auroc_ci_high"] - s["auroc"]).values[ok]],
                        fmt=marks[k % 5], color=colors[k % 5], ms=4, lw=1, capsize=0, label=str(v))
        ax.set_title(titles[gname], loc="left", fontsize=11)
        ax.set_xlim(0.5, 1.0)
        ax.grid(axis="x", color="#e3e7ea")
        ax.legend(fontsize=8, frameon=False, loc="lower left")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0].set_yticks(range(len(labels)), [l.replace("_", " ") for l in labels], fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("Test AUROC by subgroup (95% patient-bootstrap CI; missing = fewer than "
                 f"{MIN_POS} positives)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    f = out / "fairness_auroc_by_subgroup.png"
    fig.savefig(f, dpi=120)
    plt.close(fig)
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--experiment", default=None, help="model to analyse (default: the selected model)")
    ap.add_argument("--splits", default=None, help="splits.csv (default: paths.processed_dir/splits.csv)")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--min-pos", type=int, default=20, help="positives needed to report a subgroup AUROC")
    ap.add_argument("--out", default="fairness")
    ap.add_argument("--no-mlflow-log", action="store_true")
    args = ap.parse_args()
    global MIN_POS
    MIN_POS = args.min_pos
    cfg = load_config(args.config)
    setup_mlflow(cfg)
    exp = cfg["mlflow"]["experiment"]
    run = find_run(exp, args.experiment)
    name = run["tags.experiment"]
    print(f"Fairness analysis of {name} (run {run.run_id})")

    with tempfile.TemporaryDirectory() as tmp:
        preds = pd.read_csv(mlflow.artifacts.download_artifacts(run_id=run.run_id, artifact_path="eval/test_predictions.csv",
                                                                dst_path=str(Path(tmp) / "a")))
        calib = json.loads(Path(mlflow.artifacts.download_artifacts(
            run_id=run.run_id, artifact_path="eval/calibration.json", dst_path=str(Path(tmp) / "b"))).read_text())["per_label"]
    splits = pd.read_csv(args.splits or Path(cfg["paths"]["processed_dir"]) / "splits.csv",
                         usecols=lambda c: c in ("Image Index", "age", "sex", "view"))
    df = preds.merge(splits.drop(columns=[c for c in ("view",) if c in preds.columns]), on="Image Index", how="left")
    missing = df["sex"].isna().mean()
    if missing > 0.01:
        print(f"WARNING: {missing:.1%} of test images have no metadata in splits.csv")
    df["age_band"] = df["age"].map(age_band)
    labels = [l for l in cfg["labels"]["nih"] if f"p_{l}" in df.columns]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = pd.concat([subgroup_table(df.dropna(subset=[g]), labels, calib, g, args.n_boot)
                   for g in ("sex", "age_band", "view")], ignore_index=True)
    t.to_csv(out / "fairness_by_subgroup.csv", index=False)

    # one line per subgroup: mean AUROC over the labels it can be measured on, sensitivities, size
    summ = (t.groupby(["group", "value"])
            .agg(n_images=("n_images", "first"), n_patients=("n_patients", "first"), labels_measured=("auroc", "count"),
                 mean_auroc=("auroc", "mean"), mean_sens_flagged=("sens_flagged", "mean"),
                 mean_spec_flagged=("spec_flagged", "mean"), mean_sens_not_dismissed=("sens_not_dismissed", "mean"))
            .round(4).reset_index())
    # gaps on the labels measurable in every subgroup of that variable, so the comparison is like for like
    gaps = {}
    for g, s in t.groupby("group"):
        common = s.groupby("label")["auroc"].apply(lambda x: x.notna().all())
        common = common[common].index
        m = s[s.label.isin(common)].groupby("value")["auroc"].mean()
        if len(m) > 1:
            gaps[g] = {"max_gap": round(float(m.max() - m.min()), 4), "best": str(m.idxmax()), "worst": str(m.idxmin()),
                       "labels_compared": len(common), "per_value": m.round(4).to_dict()}
    order = {name: i for i, (_, _, name) in enumerate(AGE_BANDS)}
    summ = summ.sort_values(["group", "value"], key=lambda c: c.map(lambda v: order.get(v, v) if c.name == "value" else v)
                            if c.name == "value" else c).reset_index(drop=True)
    summ.to_csv(out / "fairness_summary.csv", index=False)
    (out / "fairness_gaps.json").write_text(json.dumps(gaps, indent=2))

    # largest per-label gaps where the confidence intervals do not overlap (the ones worth discussing)
    flags = []
    for (g, lab), s in t.dropna(subset=["auroc"]).groupby(["group", "label"]):
        if len(s) < 2:
            continue
        hi, lo = s.loc[s.auroc.idxmax()], s.loc[s.auroc.idxmin()]
        if lo.auroc_ci_high < hi.auroc_ci_low:
            flags.append({"group": g, "label": lab, "better": hi.value, "better_auroc": hi.auroc,
                          "worse": lo.value, "worse_auroc": lo.auroc, "gap": round(hi.auroc - lo.auroc, 4)})
    flags = pd.DataFrame(flags).sort_values("gap", ascending=False) if flags else pd.DataFrame()
    flags.to_csv(out / "fairness_significant_gaps.csv", index=False)
    fig = figure(t, labels, out)

    lines = [f"# Subgroup analysis: {name}", "",
             f"NIH ChestX-ray14 official test set, {len(df):,} images, {df['Patient ID'].nunique():,} patients. "
             f"AUROC needs at least {MIN_POS} positives in a subgroup. CIs: {args.n_boot} patient-level bootstrap samples.", "",
             "## Mean AUROC by subgroup", "", summ.to_markdown(index=False), "",
             "## Largest gaps (mean AUROC over findings measurable in every subgroup)", ""]
    for g, v in gaps.items():
        lines.append(f"- **{g}**: {v['max_gap']:.3f} between {v['best']} and {v['worst']} "
                     f"({v['labels_compared']} findings compared)")
    lines += ["", "## Findings where the CIs do not overlap", "",
              flags.to_markdown(index=False) if len(flags) else "None: every per-finding difference is within its confidence interval.",
              "", "Full table: `fairness_by_subgroup.csv`. Figure: `fairness_auroc_by_subgroup.png`."]
    (out / "fairness_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12 + len(summ)]))

    if not args.no_mlflow_log:
        with mlflow.start_run(run_id=run.run_id):
            mlflow.log_artifacts(str(out), artifact_path="fairness")
            ms = {f"fairness_max_gap_{g}": v["max_gap"] for g, v in gaps.items()}
            for _, r in summ.iterrows():
                if r["mean_auroc"] == r["mean_auroc"]:
                    key = f"fairness_auroc_{r['group']}_{str(r['value']).replace(' ', '').replace('+', 'plus').replace('-', 'to')}"
                    ms[key] = float(r["mean_auroc"])
            mlflow.log_metrics(ms)
            mlflow.set_tag("fairness_analysis", "done")
        print(f"Logged to MLflow run {run.run_id} under fairness/")
    print(f"Wrote {out}/ ({fig.name}, fairness_report.md, CSV tables)")


if __name__ == "__main__":
    main()
