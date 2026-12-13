"""Step 8a - build the RAG knowledge base and log it to MLflow.

1. ingest every source of data/knowledge/sources.yaml (NCBI fetch, or your local
   files in data/knowledge/raw/) -> data/knowledge/docs/*.md (with license metadata)
2. section-aware chunking -> hybrid index (dense + TF-IDF) in data/knowledge/index/
3. MLflow run "knowledge-base": sources, ingestion status, chunk statistics, label coverage

Usage: python scripts/build_knowledge_base.py [--refresh] [--embedder tfidf] [--no-mlflow]
If NCBI blocks the download: save each article page as HTML into data/knowledge/raw/<doc_id>.html
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cxr.config import PROJECT_ROOT, all_labels, load_config  # noqa: E402
from cxr.rag.index import HybridIndex, chunk_documents  # noqa: E402
from cxr.rag.ingest import ingest_all  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--refresh", action="store_true", help="re-download sources already ingested")
    ap.add_argument("--embedder", default=None, help="override rag.embedder (e.g. tfidf)")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rcfg = cfg["rag"]
    if args.embedder:
        rcfg["embedder"] = args.embedder

    status = pd.DataFrame(ingest_all(cfg, PROJECT_ROOT, refresh=args.refresh))
    print(status.to_string(index=False))
    ok = status["status"].isin(["ok", "cached"])
    if not ok.any():
        sys.exit("No source could be ingested.")

    chunks = chunk_documents(PROJECT_ROOT / rcfg["docs_dir"], rcfg["chunk_words"], rcfg["overlap_words"])
    index = HybridIndex.build(chunks, rcfg["embedder"])
    out = PROJECT_ROOT / rcfg["index_dir"]
    index.save(out)

    manifest = yaml.safe_load((PROJECT_ROOT / rcfg["manifest"]).read_text())
    covered = {lab for c in chunks for lab in c["labels"]}
    coverage = pd.DataFrame([{"label": lab, "covered": lab in covered,
                              "chunks": sum(lab in c["labels"] for c in chunks)} for lab in all_labels(cfg)])
    per_doc = pd.DataFrame(chunks).groupby("doc_id").size().rename("chunks")
    status.to_csv(out / "ingest_status.csv", index=False)
    coverage.to_csv(out / "label_coverage.csv", index=False)
    print(f"\n{index.meta['n_docs']} documents, {index.meta['n_chunks']} chunks, embedder {rcfg['embedder']}")
    print(per_doc.to_string())
    print("Labels without a source:", ", ".join(coverage.loc[~coverage.covered, "label"]) or "none")

    if not args.no_mlflow:
        import mlflow

        from cxr.tracking import base_tags, setup_mlflow
        setup_mlflow(cfg)
        with mlflow.start_run(run_name="knowledge-base"):
            tags = base_tags(cfg)
            tags.update({"type": "knowledge-base", "experiment": "knowledge-base", "model": rcfg["embedder"],
                         "mlflow.note.content": "RAG knowledge base: sources, ingestion and index statistics"})
            mlflow.set_tags(tags)
            mlflow.log_params({"embedder": rcfg["embedder"], "chunk_words": rcfg["chunk_words"],
                               "overlap_words": rcfg["overlap_words"], "n_sources": len(manifest["sources"]),
                               "content_hash": index.meta["content_hash"]})
            mlflow.log_metrics({"n_docs": index.meta["n_docs"], "n_chunks": index.meta["n_chunks"],
                                "n_failed_sources": int((~ok).sum()),
                                "label_coverage": float(coverage.covered.mean())})
            mlflow.log_artifact(str(PROJECT_ROOT / rcfg["manifest"]), "knowledge_base")
            for f in ("ingest_status.csv", "label_coverage.csv", "meta.json"):
                mlflow.log_artifact(str(out / f), "knowledge_base")
    print(f"Index -> {out}")


if __name__ == "__main__":
    main()
