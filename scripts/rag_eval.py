"""Step 8b - evaluate the knowledge assistant and log it to MLflow ("rag-eval" run).

1. Retrieval ablation (no LLM): hit@1/3/5 and MRR for dense, sparse and hybrid.
2. Relevance gate: best scores of in-scope vs out-of-scope questions -> suggested threshold.
3. Answers (LLM): refusal correctness, citation validity, cites-the-expected-source rate,
   latency and tokens. Every Q/A is saved to rag_answers.jsonl.

Usage: python scripts/rag_eval.py [--no-llm] [--no-mlflow]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cxr.config import PROJECT_ROOT, load_config  # noqa: E402
from cxr.rag.index import HybridIndex  # noqa: E402


def retrieval_metrics(index, qa, k_max=5):
    rows = []
    for mode in ("dense", "sparse", "hybrid"):
        hits = {1: 0, 3: 0, 5: 0}; rr = 0.0
        for item in qa:
            docs = [h["doc_id"] for h in index.search(item["q"], k_max, mode)]
            rank = next((i + 1 for i, d in enumerate(docs) if d in item["docs"]), None)
            for k in hits:
                hits[k] += int(rank is not None and rank <= k)
            rr += 1 / rank if rank else 0
        n = len(qa)
        rows.append({"mode": mode, "hit@1": hits[1] / n, "hit@3": hits[3] / n, "hit@5": hits[5] / n, "mrr": rr / n})
    return pd.DataFrame(rows).set_index("mode").round(3)


def gate_analysis(index, qa_in, qa_out, use_sparse: bool, out: Path):
    pick = 1 if use_sparse else 0
    s_in = np.array([index.best_relevance(x["q"])[pick] for x in qa_in])
    s_out = np.array([index.best_relevance(x["q"])[pick] for x in qa_out])
    cands = np.unique(np.r_[s_in, s_out])
    acc = [((s_in >= t).mean() + (s_out < t).mean()) / 2 for t in cands]
    best_t = float(cands[int(np.argmax(acc))]) if len(cands) else float("nan")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(s_in, bins=15, alpha=0.7, label="in-scope"); ax.hist(s_out, bins=15, alpha=0.7, label="out-of-scope")
    ax.axvline(best_t, color="k", ls="--", label=f"suggested {best_t:.2f}")
    ax.set_xlabel(("sparse" if use_sparse else "dense") + " best similarity"); ax.legend(); ax.set_title("Relevance gate")
    fig.tight_layout(); fig.savefig(out / "relevance_gate.png", dpi=120); plt.close(fig)
    return {"gate_in_min": float(s_in.min()), "gate_out_max": float(s_out.max()), "gate_suggested": best_t,
            "gate_balanced_acc": float(max(acc)) if acc else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-llm", action="store_true", help="retrieval + gate only")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rcfg = cfg["rag"]
    index = HybridIndex.load(PROJECT_ROOT / rcfg["index_dir"])
    qa = yaml.safe_load((PROJECT_ROOT / rcfg["qa_eval"]).read_text())
    present = {c["doc_id"] for c in index.chunks}
    qa_in = [x for x in qa["in_scope"] if any(d in present for d in x["docs"])]
    qa_out = qa["out_of_scope"]
    out = Path(args.out or Path(cfg["eval"]["out_dir"]).parent / "rag_eval"); out.mkdir(parents=True, exist_ok=True)
    print(f"{len(qa_in)} in-scope / {len(qa_out)} out-of-scope questions; index: {index.meta}")

    ret = retrieval_metrics(index, qa_in)
    ret.to_csv(out / "retrieval_ablation.csv")
    print("\nRetrieval (hit@k, MRR):\n", ret.to_string())
    gate = gate_analysis(index, qa_in, qa_out, index.meta["embedder"] == "tfidf", out)
    print("Relevance gate:", gate)

    metrics = {f"retrieval_{m}_{k.replace('@', '_at_')}": float(v) for m, row in ret.iterrows() for k, v in row.items()}
    metrics.update(gate)
    llm_name = "none"
    if not args.no_llm:
        from cxr.llm import make_llm
        from cxr.rag.assistant import KnowledgeAssistant
        llm = make_llm(cfg, "rag"); llm_name = getattr(llm, "model", "?")
        kb = KnowledgeAssistant(index, llm, cfg)
        records = []
        for item, scope in [(x, "in") for x in qa_in] + [(x, "out") for x in qa_out]:
            t0 = time.time()
            a = kb.ask(item["q"])
            records.append({"scope": scope, "expected": item.get("docs", []), **a.to_dict(),
                            "cites_expected": any(c["doc_id"] in item.get("docs", []) for c in a.citations),
                            "wall_s": time.time() - t0})
        df = pd.DataFrame(records)
        with open(out / "rag_answers.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        ins, outs = df[df.scope == "in"], df[df.scope == "out"]
        answered = ins[~ins.refused]
        metrics.update({
            "answer_rate_in_scope": float((~ins.refused).mean()),
            "refusal_rate_out_of_scope": float(outs.refused.mean()),
            "citation_valid_rate": float((answered.violations.str.len() == 0).mean()) if len(answered) else 0.0,
            "cites_expected_source_rate": float(answered.cites_expected.mean()) if len(answered) else 0.0,
            "latency_p50_s": float(df.latency_s.median()), "latency_p95_s": float(df.latency_s.quantile(0.95)),
            "mean_prompt_tokens": float(df.prompt_tokens.mean()), "mean_completion_tokens": float(df.completion_tokens.mean())})
        print(df.groupby("scope")[["refused", "cites_expected"]].mean())

    (out / "rag_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: round(v, 3) for k, v in metrics.items()}, indent=1))
    if not args.no_mlflow:
        import mlflow

        from cxr.tracking import base_tags, setup_mlflow
        setup_mlflow(cfg)
        with mlflow.start_run(run_name="rag-eval"):
            tags = base_tags(cfg)
            tags.update({"type": "rag-eval", "experiment": "rag-eval", "model": llm_name,
                         "mlflow.note.content": "Knowledge assistant: retrieval ablation, relevance gate, cited answers"})
            mlflow.set_tags(tags)
            mlflow.log_params({"embedder": index.meta["embedder"], "retrieval": rcfg["retrieval"], "top_k": rcfg["top_k"],
                               "min_relevance": rcfg["min_relevance"], "llm_provider": cfg["llm"]["provider"],
                               "llm_model": llm_name, "n_in_scope": len(qa_in), "n_out_of_scope": len(qa_out),
                               "kb_content_hash": index.meta["content_hash"]})
            mlflow.log_metrics({k: v for k, v in metrics.items() if v == v})
            mlflow.log_artifacts(str(out), "rag_eval")
    print(f"Outputs -> {out}")


if __name__ == "__main__":
    main()
