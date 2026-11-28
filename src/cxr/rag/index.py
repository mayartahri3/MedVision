"""Chunking + hybrid retrieval index (dense embeddings + TF-IDF, reciprocal rank fusion).

- Chunks follow document sections; each chunk is embedded with a short
  "Title - Section" header (contextual chunking), but the stored text is verbatim.
- Dense: sentence-transformers (default BAAI/bge-small-en-v1.5) or TF-IDF offline.
  FAISS (IndexFlatIP) is used when installed, else exact NumPy search.
- Sparse: TF-IDF (1-2 grams). Hybrid = reciprocal rank fusion of both rankings.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np

from cxr.rag.ingest import load_markdown


# ----------------------------------------------------------------------------- chunking
def chunk_documents(docs_dir: Path, chunk_words: int, overlap_words: int) -> list[dict[str, Any]]:
    chunks = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        meta, sections = load_markdown(path)
        for s_i, sec in enumerate(sections):
            words = " ".join(sec["paragraphs"]).split()
            step = max(chunk_words - overlap_words, 1)
            for start in range(0, max(len(words), 1), step):
                piece = words[start:start + chunk_words]
                if len(piece) < 25 and start > 0:
                    break
                text = " ".join(piece)
                chunks.append({
                    "chunk_id": f"{meta.get('doc_id', path.stem)}#{s_i}.{start // step}",
                    "doc_id": meta.get("doc_id", path.stem), "title": meta.get("title", path.stem),
                    "section": sec["heading"], "url": meta.get("url"), "license": meta.get("license"),
                    "publisher": meta.get("publisher"), "note": meta.get("note"),
                    "labels": meta.get("labels") or [], "text": text,
                    "embed_text": f"{meta.get('title', '')} - {sec['heading']}: {text}"})
                if start + chunk_words >= len(words):
                    break
    return chunks


# ----------------------------------------------------------------------------- embedders
class TfidfEmbedder:
    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=1)

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        self.vec.fit(texts)
        return self

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        from sklearn.preprocessing import normalize
        return normalize(self.vec.transform(texts)).astype(np.float32).toarray()


class SentenceEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.name = model_name
        self.model = SentenceTransformer(model_name)
        # BGE models expect an instruction prefix on queries (not on passages)
        self.query_prefix = "Represent this sentence for searching relevant passages: " if "bge" in model_name else ""

    def fit(self, texts):
        return self

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        if query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=32,
                                            show_progress_bar=False), dtype=np.float32)


def make_embedder(spec: str):
    if spec == "tfidf":
        return TfidfEmbedder()
    if spec.startswith("sentence-transformers:"):
        return SentenceEmbedder(spec.split(":", 1)[1])
    raise ValueError(f"Unknown embedder: {spec}")


# ----------------------------------------------------------------------------- index
class HybridIndex:
    def __init__(self, chunks, dense: np.ndarray, embedder, sparse: TfidfEmbedder, sparse_mat: np.ndarray,
                 meta: dict[str, Any]):
        self.chunks, self.dense, self.embedder = chunks, dense, embedder
        self.sparse, self.sparse_mat, self.meta = sparse, sparse_mat, meta
        self._faiss = None
        try:
            import faiss
            self._faiss = faiss.IndexFlatIP(dense.shape[1]); self._faiss.add(dense)
        except Exception:
            pass

    # -- build / persist
    @classmethod
    def build(cls, chunks: list[dict[str, Any]], embedder_spec: str) -> "HybridIndex":
        texts = [c["embed_text"] for c in chunks]
        t0 = time.time()
        emb = make_embedder(embedder_spec).fit(texts)
        dense = emb.encode(texts)
        sparse = TfidfEmbedder().fit(texts)
        sparse_mat = sparse.encode(texts)
        meta = {"embedder": embedder_spec, "n_chunks": len(chunks),
                "n_docs": len({c["doc_id"] for c in chunks}), "dim": int(dense.shape[1]),
                "build_seconds": round(time.time() - t0, 1),
                "content_hash": hashlib.sha1("".join(texts).encode()).hexdigest()[:12]}
        return cls(chunks, dense, emb, sparse, sparse_mat, meta)

    def save(self, out: Path) -> None:
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        np.save(out / "dense.npy", self.dense)
        with open(out / "sparse.pkl", "wb") as f:
            pickle.dump(self.sparse, f)
        if isinstance(self.embedder, TfidfEmbedder):
            with open(out / "dense_tfidf.pkl", "wb") as f:
                pickle.dump(self.embedder, f)
        (out / "meta.json").write_text(json.dumps(self.meta, indent=2))

    @classmethod
    def load(cls, path: Path) -> "HybridIndex":
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        chunks = [json.loads(line) for line in open(path / "chunks.jsonl", encoding="utf-8")]
        with open(path / "sparse.pkl", "rb") as f:
            sparse = pickle.load(f)
        if meta["embedder"] == "tfidf":
            with open(path / "dense_tfidf.pkl", "rb") as f:
                emb = pickle.load(f)
        else:
            emb = make_embedder(meta["embedder"])
        return cls(chunks, np.load(path / "dense.npy"), emb, sparse, sparse.encode([c["embed_text"] for c in chunks]),
                   meta)

    # -- search
    def search(self, query: str, k: int = 5, mode: str = "hybrid", pool: int = 50) -> list[dict[str, Any]]:
        q_dense = self.embedder.encode([query], query=True)[0]
        q_sparse = self.sparse.encode([query])[0]
        d_scores = self.dense @ q_dense
        s_scores = self.sparse_mat @ q_sparse
        d_rank = np.argsort(-d_scores)[:pool]
        s_rank = np.argsort(-s_scores)[:pool]
        if mode == "dense":
            order = list(d_rank)
        elif mode == "sparse":
            order = list(s_rank)
        else:                                           # reciprocal rank fusion (k=60)
            rrf: dict[int, float] = {}
            for ranking in (d_rank, s_rank):
                for r, i in enumerate(ranking):
                    rrf[int(i)] = rrf.get(int(i), 0.0) + 1.0 / (60 + r + 1)
            order = sorted(rrf, key=lambda i: -rrf[i])
        out = []
        for i in order[:k]:
            c = dict(self.chunks[int(i)])
            c.pop("embed_text", None)
            c.update({"dense_score": float(d_scores[i]), "sparse_score": float(s_scores[i])})
            out.append(c)
        return out

    def best_relevance(self, query: str) -> tuple[float, float]:
        q_dense = self.embedder.encode([query], query=True)[0]
        q_sparse = self.sparse.encode([query])[0]
        return float((self.dense @ q_dense).max()), float((self.sparse_mat @ q_sparse).max())
