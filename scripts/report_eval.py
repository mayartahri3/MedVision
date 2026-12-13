"""Step 7b - evaluate the report generator on test images and log it to MLflow ("report-eval").

Cases come from a trained model's calibrated TEST predictions (eval/test_predictions.csv +
calibration.json + per-label AUROC), so no GPU or images are needed.

Measured:
- guardrail violations on the FIRST LLM draft, per type (hallucination, omission, hedging,
  numbers, laterality, forbidden content, recommendations, schema)
- final outcome: LLM / LLM after retry / template fallback, final violations (must be 0)
- latency and tokens
- report vs ground truth (focus labels): share of real findings that the report flags
  (positive or uncertain), and share of 'positive' statements that are real
Every case, prompt version, raw LLM draft, violations and final report is saved to reports.jsonl
(the full trace of each generation); 5 sample reports as markdown.

Usage: python scripts/report_eval.py --experiment efficientnet_v2_s_320 [--n 60] [--no-mlflow]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cxr.config import load_config  # noqa: E402
from cxr.llm import make_llm  # noqa: E402
from cxr.report.case import build_case, findings_from_probabilities  # noqa: E402
from cxr.report.generator import ReportGenerator  # noqa: E402
from cxr.report.prompt import prompt_hash  # noqa: E402

VIOLATION_TYPES = ["unsupported_finding", "omitted_finding", "downgraded_finding", "missing_hedge", "wrong_probability",
                   "unsupported_location", "forbidden_content", "bad_recommendation", "schema"]


def load_eval_outputs(cfg, run_id=None):
    d = Path(cfg["eval"]["out_dir"])
    if not (d / "test_predictions.csv").exists():
        import mlflow

        from cxr.tracking import find_evaluated_run, setup_mlflow
        setup_mlflow(cfg)
        run_id = run_id or find_evaluated_run(cfg["experiment"]["name"], cfg["mlflow"]["experiment"])
        print(f"Downloading evaluation outputs from MLflow run {run_id}")
        d.mkdir(parents=True, exist_ok=True)
        for f in ("test_predictions.csv", "calibration.json", "metrics_test.csv"):
            # MLflow drops the "eval/" prefix for single files: download straight into d, use the returned path
            got = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=f"eval/{f}", dst_path=str(d)))
            if got != d / f:
                got.replace(d / f)
    preds = pd.read_csv(d / "test_predictions.csv")
    calib = json.loads((d / "calibration.json").read_text())
    auroc = pd.read_csv(d / "metrics_test.csv", index_col=0)["auroc"].to_dict() \
        if (d / "metrics_test.csv").exists() else {}
    return preds, calib, auroc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--experiment", required=True, help="model whose test predictions feed the reports")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.experiment)
    preds, calib, auroc = load_eval_outputs(cfg, args.run_id)
    labels = calib["labels"]
    focus = [l for l in cfg["labels"]["focus"] if l in labels]

    rng = np.random.default_rng(cfg["project"]["seed"])          # half with a real focus finding
    has_focus = preds[focus].sum(axis=1) > 0
    n_pos = min(args.n // 2, int(has_focus.sum()))
    idx = np.r_[rng.choice(np.where(has_focus)[0], n_pos, replace=False),
                rng.choice(np.where(~has_focus)[0], min(args.n - n_pos, int((~has_focus).sum())), replace=False)]
    sample = preds.iloc[idx].reset_index(drop=True)

    gen = ReportGenerator(make_llm(cfg, "report"), cfg)
    out = Path(cfg["eval"]["out_dir"]).parent / "report_eval"; (out / "samples").mkdir(parents=True, exist_ok=True)
    records, first_types, gt_rows = [], Counter(), []
    for i, row in sample.iterrows():
        findings = findings_from_probabilities({l: row[f"p_{l}"] for l in labels}, calib)
        case = build_case(findings, cfg, label_auroc=auroc,
                          study={"model": args.experiment, "image": row["Image Index"]})
        res = gen.generate(case)
        first_types.update(v["type"] for v in res.violations_first)
        records.append({"image": row["Image Index"], **res.to_dict(),
                        "ground_truth": [l for l in labels if row[l] == 1]})
        if i < 5:
            (out / "samples" / f"{row['Image Index']}.md").write_text(res.markdown, encoding="utf-8")
        flagged = {f["label"]: f["status"] for f in case["positive"] + case["uncertain"]}
        for lab in focus:
            gt_rows.append({"label": lab, "real": int(row[lab]), "flagged": lab in flagged,
                            "positive": flagged.get(lab) == "positive"})
        print(f"[{i + 1}/{len(sample)}] {row['Image Index']}: {res.source}, "
              f"first-draft violations {len(res.violations_first)}, final {len(res.violations_final)}")

    with open(out / "reports.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    df = pd.DataFrame(records)
    g = pd.DataFrame(gt_rows)
    per_label = g.groupby("label").apply(lambda d: pd.Series({
        "report_sensitivity": d.loc[d["real"] == 1, "flagged"].mean() if (d["real"] == 1).any() else np.nan,
        "positive_precision": d.loc[d["positive"], "real"].mean() if d["positive"].any() else np.nan,
        "n_real": int(d["real"].sum())}), include_groups=False).round(3)
    per_label.to_csv(out / "report_vs_ground_truth.csv")

    n = len(df)
    metrics = {"n_reports": n,
               "first_draft_clean_rate": float((df.violations_first.str.len() == 0).mean()),
               "final_violation_rate": float((df.violations_final.str.len() > 0).mean()),
               "source_llm": float((df.source == "llm").mean()),
               "source_llm_after_retry": float((df.source == "llm_after_retry").mean()),
               "source_template_fallback": float((df.source == "template_fallback").mean()),
               "llm_error_rate": float(df.error.notna().mean()),
               "mean_attempts": float(df.attempts.mean()),
               "latency_p50_s": float(df.latency_s.median()), "latency_p95_s": float(df.latency_s.quantile(0.95)),
               "mean_prompt_tokens": float(df.prompt_tokens.mean()),
               "mean_completion_tokens": float(df.completion_tokens.mean()),
               "report_sensitivity_focus": float(g.loc[g["real"] == 1, "flagged"].mean()) if (g["real"] == 1).any() else 0.0}
    metrics.update({f"first_draft_rate_{t}": first_types.get(t, 0) / n for t in VIOLATION_TYPES})
    (out / "report_metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(VIOLATION_TYPES, [first_types.get(t, 0) / n * 100 for t in VIOLATION_TYPES], color="#c0504d")
    ax.set_xlabel("% of first drafts with this violation"); ax.set_title("Guardrail findings on first LLM drafts")
    fig.tight_layout(); fig.savefig(out / "violation_types.png", dpi=120); plt.close(fig)
    print(json.dumps({k: round(v, 3) for k, v in metrics.items()}, indent=1))
    print(per_label.to_string())

    if not args.no_mlflow:
        import mlflow

        from cxr.tracking import base_tags, setup_mlflow
        setup_mlflow(cfg)
        with mlflow.start_run(run_name=f"report-eval-{args.experiment}"):
            tags = base_tags(cfg)
            tags.update({"type": "report-eval", "experiment": f"report-eval-{args.experiment}",
                         "model": cfg["llm"]["model"], "classifier": args.experiment,
                         "mlflow.note.content": "LLM report generator: guardrail violations, fallbacks, agreement"})
            mlflow.set_tags(tags)
            mlflow.log_params({"llm_provider": cfg["llm"]["provider"], "llm_model": cfg["llm"]["model"],
                               "temperature": cfg["llm"]["temperature"], "prompt_version": cfg["report"]["prompt_version"],
                               "prompt_hash": prompt_hash(cfg["report"]["prompt_version"]),
                               "max_retries": cfg["report"]["max_retries"], "n_reports": n})
            mlflow.log_metrics(metrics)
            mlflow.log_artifacts(str(out), "report_eval")
    print(f"Outputs -> {out}")


if __name__ == "__main__":
    main()
