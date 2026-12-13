"""Write the model card (docs/MODEL_CARD.md) from what is tracked in MLflow, so every number in it
can be traced to a run.

Sources: the selected model's run (summary, per-finding metrics, calibration band, fairness/),
all evaluated runs (leaderboard), Grad-CAM runs (explain_* metrics), the report and RAG
evaluation runs, the registry (version + alias) and splits.csv (dataset description).
Run scripts/fairness.py first to include the subgroup analysis.

    python scripts/model_card.py                     # -> docs/MODEL_CARD.md, also logged to MLflow
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cxr.config import load_config  # noqa: E402
from cxr.tracking import setup_mlflow  # noqa: E402


def _dl(run_id: str, art: str, tmp: Path):
    try:
        return Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=art, dst_path=str(tmp / art.replace("/", "_"))))
    except Exception:
        return None


def _f(v, d=3, pct=False):
    if v is None or v != v:
        return "n/a"
    return f"{v * 100:.{max(d - 2, 0)}f}%" if pct else f"{v:.{d}f}"


def _tag(row, key: str) -> str:
    v = row.get(f"tags.{key}") if row is not None else None
    return v if isinstance(v, str) else ""


def _latest(exp: str, flt: str) -> pd.Series | None:
    r = mlflow.search_runs(experiment_names=[exp], filter_string=flt, order_by=["attributes.start_time DESC"], max_results=1)
    return None if r.empty else r.iloc[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--out", default=str(ROOT / "docs" / "MODEL_CARD.md"))
    ap.add_argument("--no-mlflow-log", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup_mlflow(cfg)
    exp = cfg["mlflow"]["experiment"]
    tmp = Path(tempfile.mkdtemp())

    comp = _latest(exp, "tags.type = 'comparison'")
    selected = _tag(comp, "selected_experiment") or None
    runs = mlflow.search_runs(experiment_names=[exp], filter_string="metrics.test_mean_auroc_14 > 0",
                              order_by=["attributes.start_time DESC"])
    if "tags.smoke_test" in runs:
        runs = runs[runs["tags.smoke_test"].ne("true")]
    runs = runs.drop_duplicates("tags.experiment")
    sel = runs[runs["tags.experiment"] == selected].iloc[0] if selected in set(runs["tags.experiment"]) else runs.iloc[0]
    selected = sel["tags.experiment"]
    summ = json.loads(p.read_text()) if (p := _dl(sel.run_id, "eval/summary.json", tmp)) else {}
    table = pd.read_csv(_dl(sel.run_id, "eval/metrics_test.csv", tmp), index_col=0)
    calib = json.loads(_dl(sel.run_id, "eval/calibration.json", tmp).read_text())
    members = calib.get("members") or _tag(sel, "members").split(",")
    members = [m for m in members if m]
    band = cfg["eval"]["band"]

    reg = None
    try:
        name = cfg["serving"]["registry"]["ensemble"]
        mv = mlflow.MlflowClient().get_model_version_by_alias(name, cfg["serving"]["registry"]["alias"])
        reg = f"`{name}` version {mv.version} (alias `@{cfg['serving']['registry']['alias']}`)"
    except Exception:
        pass

    splits_path = Path(args.splits) if args.splits else Path(cfg["paths"]["processed_dir"]) / "splits.csv"
    sp = pd.read_csv(splits_path) if splits_path.exists() else None

    L = []
    w = L.append
    w("# Model card: MedVision chest X-ray assistant")
    w("")
    w(f"Generated {date.today().isoformat()} from MLflow (experiment `{exp}`). Research prototype, not a medical device.")
    w("")
    w("## Model details")
    w("")
    w(f"- **Model**: `{selected}`" + (f", registered as {reg}" if reg else "") + f", MLflow run `{sel.run_id}`.")
    if members:
        w(f"- **Architecture**: ensemble (mean of logits) of {', '.join(f'`{m}`' for m in members)}, "
          "each an ImageNet-pretrained CNN fine-tuned on 320 px frontal chest radiographs.")
    else:
        w(f"- **Architecture**: `{calib.get('model_name')}`, ImageNet-pretrained, fine-tuned at {calib.get('image_size')} px.")
    w("- **Input**: one frontal chest radiograph (PA or AP), DICOM, PNG or JPG.")
    w("- **Output**: for 14 NIH findings plus a derived *lung opacity*: a calibrated probability (Platt scaling fitted on "
      "validation) and a status from a per-finding decision band: *not suggested* below t_low "
      f"({band['sensitivity']:.0%} sensitivity on validation), *likely* above t_high ({band['specificity']:.0%} specificity), "
      "*possible* in between. Grad-CAM maps show where the network looked for each flagged finding.")
    w("- **Around the model**: an LLM writes a preliminary report from the structured output (checked by rule-based "
      "guardrails, template fallback), and a retrieval assistant answers questions from cited references "
      "(StatPearls, IDKD). A radiologist approves, edits or rejects every draft.")
    w("- **Developed by**: Rayen, TEK-UP (student project). Code tracked in git, experiments in MLflow on DagsHub.")
    w("")
    w("## Intended use")
    w("")
    w("- **Intended**: research and teaching on AI-assisted chest X-ray reading; a second reader that suggests findings, "
      "shows where it looked and drafts a report for a radiologist to verify.")
    w("- **Users**: radiologists and radiology trainees, in a supervised research setting.")
    w("- **Out of scope**: any clinical decision without a radiologist; screening or triage in production; lateral views, "
      "CT, paediatric-specific reading; images from phones, screenshots or textbooks (the app warns on such inputs); "
      "diagnosis of a disease (the model detects radiographic signs, not causes).")
    w("")
    w("## Training and evaluation data")
    w("")
    if sp is not None:
        g = sp.groupby("split")
        rows = []
        for s_ in ("train", "val", "test"):
            if s_ in g.groups:
                d = g.get_group(s_)
                rows.append({"split": s_, "images": len(d), "patients": d["Patient ID"].nunique(),
                             "female": f"{(d['sex'] == 'F').mean():.0%}", "median age": f"{d['age'].median():.0f}",
                             "PA view": f"{(d['view'] == 'PA').mean():.0%}",
                             "no finding": f"{d['No_Finding'].mean():.0%}" if "No_Finding" in d else "n/a"})
        w("NIH ChestX-ray14 (Wang et al., 2017; public, CC0). Official test list; validation = 10% of training patients. "
          "Splits are by patient, checked for leakage.")
        w("")
        w(pd.DataFrame(rows).to_markdown(index=False))
    else:
        w("NIH ChestX-ray14 (Wang et al., 2017), official test list, 10% of training patients for validation, patient-level split.")
    w("")
    w("Labels were text-mined from radiology reports by NLP, so they are noisy (the dataset authors estimate the "
      "text-mining accuracy at over 90%); this limits measured performance, especially for infiltration and pneumonia.")
    w("")
    w("## Model selection")
    w("")
    w("Every candidate was trained and evaluated with the same pipeline and logged to MLflow. The model was chosen on "
      "**validation** AUROC, so the test set was used only to report results.")
    w("")
    # same selection rule as compare_runs.py: calibrated validation AUROC, else the training's best
    val = runs.get("metrics.val_mean_auroc_14_calibrated", pd.Series(index=runs.index, dtype=float))
    val = val.fillna(runs.get("metrics.best_val_mean_auroc", pd.Series(index=runs.index, dtype=float)))
    lb = pd.DataFrame({"experiment": runs["tags.experiment"], "validation AUROC": val,
                       "test AUROC": runs["metrics.test_mean_auroc_14"]})
    lb = lb.sort_values("validation AUROC", ascending=False).round(4)
    lb["selected"] = lb["experiment"].eq(selected).map({True: "yes", False: ""})
    w(lb.to_markdown(index=False))
    w("")
    w("## Performance (NIH test set)")
    w("")
    w(f"- **Mean AUROC, 14 findings**: {_f(summ.get('test_mean_auroc_14'), 4)}; focus findings "
      f"{_f(summ.get('test_mean_auroc_focus'), 4)}.")
    w(f"- **By view**: PA {_f(summ.get('test_mean_auroc_14_PA'), 4)}, AP {_f(summ.get('test_mean_auroc_14_AP'), 4)}.")
    w(f"- **Calibration error (ECE)**: {_f(summ.get('test_mean_ece_raw'))} before, {_f(summ.get('test_mean_ece_calibrated'))} after calibration.")
    w(f"- **Uncertain focus findings per image**: {_f(summ.get('uncertain_per_image_focus'), 2)}.")
    w("")
    cols = {"n_pos": "positives", "auroc": "AUROC", "auroc_ci_low": "CI low", "auroc_ci_high": "CI high",
            "sens_positive": "sens. (likely)", "spec_positive": "spec. (likely)", "ppv_positive": "PPV (likely)",
            "sens_not_negative": "sens. (not dismissed)", "pct_uncertain": "% possible"}
    t = table[[c for c in cols if c in table]].rename(columns=cols).round(3)
    w(t.to_markdown())
    w("")
    w("*Likely* = probability above t_high; *not dismissed* = above t_low (likely or possible). PPV depends on prevalence "
      "and is low for rare findings even with a good AUROC.")
    w("")

    # explainability: from the selected run or its members
    ex = None
    for e in [selected] + members:
        r = runs[runs["tags.experiment"] == e]
        if len(r) and "metrics.explain_pointing_acc" in r and r.iloc[0]["metrics.explain_pointing_acc"] == r.iloc[0]["metrics.explain_pointing_acc"]:
            ex = (e, r.iloc[0])
            break
    w("## Explainability")
    w("")
    if ex:
        e, r = ex
        w(f"Grad-CAM evaluated on the NIH bounding boxes (`{e}`): the hottest point falls inside the radiologist's box in "
          f"{_f(r['metrics.explain_pointing_acc'], pct=True)} of cases, against {_f(r.get('metrics.explain_centre_baseline'), pct=True)} "
          f"for always pointing at the image centre"
          + (f"; {_f(r.get('metrics.explain_thorax_energy'), pct=True)} of the attention lies inside the thorax." if r.get("metrics.explain_thorax_energy") == r.get("metrics.explain_thorax_energy") else "."))
    else:
        w("Grad-CAM maps are produced for every flagged finding. Run `scripts/gradcam_eval.py` to add the pointing-game results here.")
    w("Maps show where the network looked, not the extent of disease; they are an aid to checking, not a segmentation.")
    w("")

    w("## Subgroup analysis")
    w("")
    fs, fg = _dl(sel.run_id, "fairness/fairness_summary.csv", tmp), _dl(sel.run_id, "fairness/fairness_gaps.json", tmp)
    if fs is not None:
        s = pd.read_csv(fs)
        w("Mean test AUROC by sex, age band and view (findings with at least 20 positives in the subgroup; "
          "patient-bootstrap CIs in `fairness/fairness_by_subgroup.csv`).")
        w("")
        w(s[["group", "value", "n_images", "labels_measured", "mean_auroc", "mean_sens_not_dismissed"]]
          .rename(columns={"mean_sens_not_dismissed": "mean sens. (not dismissed)"}).to_markdown(index=False))
        if fg is not None:
            gaps = json.loads(fg.read_text())
            w("")
            for g_, v in gaps.items():
                w(f"- **{g_}**: largest gap {v['max_gap']:.3f} AUROC ({v['best']} vs {v['worst']}, {v['labels_compared']} findings compared).")
        sig = _dl(sel.run_id, "fairness/fairness_significant_gaps.csv", tmp)
        if sig is not None and sig.stat().st_size > 5:
            sg = pd.read_csv(sig)
            if len(sg):
                w("")
                w("Per-finding gaps whose confidence intervals do not overlap:")
                w("")
                w(sg.head(10).to_markdown(index=False))
    else:
        w("Not computed yet: run `scripts/fairness.py`.")
    w("")

    w("## Report generator and reference assistant")
    w("")
    rep = _latest(exp, "tags.type = 'report-eval'")
    if rep is not None:
        m = lambda k: rep.get(f"metrics.{k}")  # noqa: E731
        w(f"- **Draft reports** ({_tag(rep, 'model')}, {int(m('n_reports') or 0)} test cases): "
          f"{_f(m('first_draft_clean_rate'), pct=True)} of first drafts pass every guardrail, "
          f"{_f(m('source_llm_after_retry'), pct=True)} are fixed by one retry, {_f(m('source_template_fallback'), pct=True)} fall back "
          f"to the template; {_f(m('final_violation_rate'), pct=True)} of shown reports violate a rule. "
          f"Median latency {_f(m('latency_p50_s'), 1)} s.")
    rag = _latest(exp, "tags.type = 'rag-eval'")
    if rag is not None:
        m = lambda k: rag.get(f"metrics.{k}")  # noqa: E731
        w(f"- **Reference assistant**: hybrid retrieval hit@1 {_f(m('retrieval_hybrid_hit_at_1'), 2)}; "
          f"answers {_f(m('answer_rate_in_scope'), pct=True)} of in-scope questions with valid citations "
          f"({_f(m('citation_valid_rate'), pct=True)} citation validity) and declines {_f(m('refusal_rate_out_of_scope'), pct=True)} "
          "of out-of-scope questions.")
    if rep is None and rag is None:
        w("Evaluation runs not found in this experiment.")
    w("")

    w("## Limitations and risks")
    w("")
    for line in [
        "Trained and tested on one public dataset from one hospital system (NIH Clinical Center); no external validation. "
        "Performance on other hospitals, scanners and populations is unknown.",
        "Noisy NLP labels cap the measured AUROC and blur findings that overlap radiologically "
        "(lung opacity, infiltration, consolidation, pneumonia). The interface groups these as one airspace finding.",
        "Probabilities are calibrated to NIH prevalences: a rare finding can be flagged at a low probability. "
        "The interface shows each probability next to how unusual it is.",
        "Findings with fewer than 100 validation positives (hernia) have less stable thresholds and are marked as such.",
        "Images unlike the training data (JPG screenshots, colour figures, cropped or low-resolution images) degrade results; "
        "the app detects common cases and warns.",
        "The LLM can produce fluent but wrong text. Guardrails check findings, hedging, numbers and locations against the "
        "model output, but every report must be read and signed by a radiologist.",
        "Automation bias: users may over-trust suggestions. Likelihood words, uncertainty bands and a mandatory review step mitigate it.",
    ]:
        w(f"- {line}")
    w("")
    w("## Monitoring and human oversight")
    w("")
    w("Every server session is an MLflow run (`cxr-serving`): latency, findings per image, flag rate per finding against "
      "the test set (drift), report fallbacks, guardrail findings, radiologist decisions and edit ratio. "
      "Reviews are exported with the AI draft and the final text for audit.")
    w("")
    w("## Reproducibility")
    w("")
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "n/a"
    w(f"- Code commit: `{commit}`. Selected run: `{sel.run_id}`. Comparison run: `{comp.run_id if comp is not None else 'n/a'}`.")
    w(f"- Serving: {reg or 'models from the evaluated runs'}, fetched by `scripts/fetch_serving_models.py`.")
    w("- Data: NIH ChestX-ray14 on Kaggle (`nih-chest-xrays/data`); splits reproducible from `scripts/prepare_data.py`.")
    w("")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {out}")
    if not args.no_mlflow_log:
        with mlflow.start_run(run_id=sel.run_id):
            mlflow.log_artifact(str(out), artifact_path="model_card")
        print(f"Logged to MLflow run {sel.run_id} under model_card/")


if __name__ == "__main__":
    main()
