"""End-to-end demo on ONE chest X-ray: prediction -> Grad-CAM -> report -> (optional) cited Q&A.

Usage:
  python scripts/demo_report.py --image path/to/xray.png --experiment efficientnet_v2_s_320
  python scripts/demo_report.py --image x.dcm --experiment densenet121_320 --ask "What does this finding mean?"
The model is downloaded from its MLflow run when it is not available locally.
Outputs (demo/<image name>/): report.md, case.json, heatmap_<finding>.png, answer.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cxr.config import PROJECT_ROOT, load_config  # noqa: E402
from cxr.inference import Predictor  # noqa: E402
from cxr.llm import make_llm  # noqa: E402
from cxr.report.case import build_case  # noqa: E402
from cxr.report.generator import ReportGenerator  # noqa: E402
from cxr.tracking import fetch_model_artifacts  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--image", required=True)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--ask", default=None, help="question for the knowledge assistant")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.experiment)

    art = fetch_model_artifacts(cfg)
    pred = Predictor(art["checkpoint"], art["calibration"])
    result = pred.predict(args.image, explain="flagged")
    auroc = pd.read_csv(art["metrics"], index_col=0)["auroc"].to_dict() if art.get("metrics") else {}
    case = build_case(result["findings"], cfg, heatmaps=result["heatmaps"], label_auroc=auroc,
                      study={"model": args.experiment, "image": Path(args.image).name})
    report = ReportGenerator(make_llm(cfg, "report"), cfg).generate(case)

    out = Path(args.out or PROJECT_ROOT / "demo" / Path(args.image).stem); out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report.markdown, encoding="utf-8")
    (out / "case.json").write_text(json.dumps(case, indent=2))
    for lab in result["heatmaps"]:
        cv2.imwrite(str(out / f"heatmap_{lab}.png"), cv2.cvtColor(pred.overlay(result, lab), cv2.COLOR_RGB2BGR))
    print(report.markdown)
    print(f"\n[source: {report.source}, attempts: {report.attempts}, "
          f"first-draft violations: {[v['type'] for v in report.violations_first]}]")

    if args.ask:
        from cxr.rag.assistant import KnowledgeAssistant
        from cxr.rag.index import HybridIndex
        kb = KnowledgeAssistant(HybridIndex.load(PROJECT_ROOT / cfg["rag"]["index_dir"]), make_llm(cfg, "rag"), cfg)
        a = kb.ask(args.ask, case)
        lines = [f"**Q:** {args.ask}", "", a.answer, ""]
        lines += [f"[{c['n']}] {c['title']} - {c['section']}. {c['publisher']}. {c['url']} ({c['license']})"
                  for c in a.citations]
        (out / "answer.md").write_text("\n".join(lines), encoding="utf-8")
        print("\n" + "\n".join(lines))
    print(f"\nOutputs -> {out}")


if __name__ == "__main__":
    main()
