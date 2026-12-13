"""Step 8 - medical knowledge assistant (RAG) with mandatory citations.

ask(question, case=None):
  1. relevance gate: if no chunk is relevant enough -> refuse WITHOUT calling the LLM
  2. retrieve top-k chunks (hybrid); the case's flagged findings enrich vague questions
     ("what does this finding mean?")
  3. LLM answers ONLY from the numbered sources, citing [n] after each claim
  4. citation check: every [n] must exist; an uncited answer gets one corrective
     retry, then the assistant returns the sources without a generated answer
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from cxr.report.case import TERMS

REFUSAL = ("The knowledge base does not contain enough information to answer this question. "
           "Please consult a radiologist or an appropriate clinical reference.")

SYSTEM = """You are a medical knowledge assistant for radiologists reviewing AI-flagged chest X-ray findings.
Answer ONLY with information found in the numbered SOURCES.
- Cite the supporting source after every sentence using square brackets exactly like [1] or [2][3].
  Use only numbers that exist. Do not use any other citation style.
- If the sources do not answer the question, reply exactly: "INSUFFICIENT_EVIDENCE".
- Do not give patient-specific diagnoses, treatment decisions or medication doses.
- If CASE findings are given, they are preliminary AI outputs, not confirmed diagnoses.
- Be concise (at most 6 sentences)."""


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    refused: bool
    reason: str | None = None
    attempts: int = 0
    violations: list[str] = field(default_factory=list)
    best_dense: float = 0.0
    best_sparse: float = 0.0
    retrieval_query: str = ""
    raw_responses: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _case_terms(case: dict[str, Any] | None) -> list[str]:
    if not case:
        return []
    return [f["term"] for f in case.get("positive", []) + case.get("uncertain", [])]


# Umbrella terms that no source uses as its topic: search with the terms the sources actually use.
# Only the retrieval query changes; the question given to the LLM stays the user's own.
RETRIEVAL_EXPANSION: dict[str, str] = {
    "Lung_Opacity": "airspace opacity consolidation infiltrate pneumonia",
    "Infiltration": "infiltrate airspace opacity consolidation pneumonia",
}


def _expand(query: str) -> str:
    ql = query.lower()
    extra = [exp for lab, exp in RETRIEVAL_EXPANSION.items() if any(w in ql for w in TERMS[lab][1])]
    return f"{query} ({'; '.join(extra)})" if extra else query


def _mentions_any_label(q: str) -> bool:
    ql = q.lower()
    return any(w in ql for _, (_, lex) in TERMS.items() for w in lex)


class KnowledgeAssistant:
    def __init__(self, index, llm, cfg: dict[str, Any]):
        self.index, self.llm, self.cfg = index, llm, cfg["rag"]

    def _gate(self, dense: float, sparse: float) -> bool:
        if self.index.meta["embedder"] == "tfidf":
            return sparse >= self.cfg["min_relevance_sparse"]
        return dense >= self.cfg["min_relevance"]

    def retrieve(self, question: str, case: dict[str, Any] | None = None, k: int | None = None):
        query = question
        terms = _case_terms(case)
        if terms and not _mentions_any_label(question):     # "what does this finding mean?"
            query = f"{question} ({', '.join(terms)})"
        query = _expand(query)
        dense, sparse = self.index.best_relevance(query)
        hits = self.index.search(query, k or self.cfg["top_k"], self.cfg["retrieval"])
        return query, hits, dense, sparse

    def ask(self, question: str, case: dict[str, Any] | None = None) -> Answer:
        t0 = time.time()
        query, hits, dense, sparse = self.retrieve(question, case)
        base = dict(question=question, sources=hits, best_dense=dense, best_sparse=sparse, retrieval_query=query)
        if not self._gate(dense, sparse):
            return Answer(answer=REFUSAL, citations=[], refused=True, reason="low_relevance",
                          latency_s=time.time() - t0, **base)

        src = "\n\n".join(f"[{i}] {h['title']} - {h['section']}\n{h['text']}" for i, h in enumerate(hits, 1))
        case_txt = ""
        if case:
            items = [f"{f['term']} ({f['status']}, p={f['probability']:.2f})"
                     for f in case.get("positive", []) + case.get("uncertain", [])]
            case_txt = "CASE (preliminary AI findings): " + ("; ".join(items) or "no flagged findings") + "\n\n"
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"{case_txt}SOURCES:\n{src}\n\nQUESTION: {question}"}]

        attempts, violations, text, tok, raws = 0, [], "", [0, 0], []
        base["raw_responses"] = raws
        for _attempt in range(2):
            attempts += 1
            resp = self.llm.chat(messages)
            tok[0] += resp.prompt_tokens; tok[1] += resp.completion_tokens
            raws.append(resp.text)
            text = normalize_citations(resp.text.strip())
            if "INSUFFICIENT_EVIDENCE" in text:
                return Answer(answer=REFUSAL, citations=[], refused=True, reason="llm_insufficient_evidence",
                              attempts=attempts, latency_s=time.time() - t0, prompt_tokens=tok[0],
                              completion_tokens=tok[1], **base)
            violations = check_citations(text, len(hits))
            if not violations:
                break
            messages = messages + [{"role": "assistant", "content": text},
                                   {"role": "user", "content": "Problems: " + "; ".join(violations) +
                                    ". Rewrite citing only existing source numbers after every sentence."}]
        if violations:
            return Answer(answer="A verifiable answer could not be generated. The most relevant sources are "
                                 "listed below.", citations=[], refused=True, reason="citation_check_failed",
                          attempts=attempts, violations=violations, latency_s=time.time() - t0,
                          prompt_tokens=tok[0], completion_tokens=tok[1], **base)
        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
        citations = [{"n": n, **{k: hits[n - 1].get(k) for k in ("doc_id", "title", "section", "url", "license",
                                                                  "publisher", "note")}} for n in used]
        return Answer(answer=text, citations=citations, refused=False, attempts=attempts,
                      latency_s=time.time() - t0, prompt_tokens=tok[0], completion_tokens=tok[1], **base)


def normalize_citations(text: str) -> str:
    """Canonical [n] citations from the formats LLMs actually produce.

    【1】, 【1†source】, [1†L3-L5], [1, 2], [1-3], [Source 1], [S1], (Source 2) -> [1][2]...
    """
    def expand(body: str) -> str:
        nums: list[int] = []
        for part in re.split(r"\s*[,;]\s*|\s+and\s+", body):
            part = re.sub(r"^(?:source|src|s|ref)\s*", "", part.strip(), flags=re.I)
            m = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", part)
            if m and int(m.group(2)) - int(m.group(1)) < 10:
                nums += list(range(int(m.group(1)), int(m.group(2)) + 1))
            elif re.fullmatch(r"\d+", part):
                nums.append(int(part))
            else:
                return ""
        return "".join(f"[{n}]" for n in nums)

    text = re.sub(r"【\s*([^】]*?)\s*】", lambda m: expand(m.group(1).split("†")[0]) or m.group(0), text)
    text = re.sub(r"\[\s*([^\]]*?\d[^\]]*?)\s*\]", lambda m: expand(m.group(1).split("†")[0]) or m.group(0), text)
    text = re.sub(r"\((?:source|sources|ref)\s*([\d,\s\-–and]+)\)", lambda m: expand(m.group(1)) or m.group(0),
                  text, flags=re.I)
    return text


def check_citations(text: str, n_sources: int) -> list[str]:
    nums = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
    problems = []
    if not nums:
        problems.append("no citations")
    bad = sorted({n for n in nums if n < 1 or n > n_sources})
    if bad:
        problems.append(f"non-existent sources cited: {bad}")
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) > 3]
    uncited = [s for s in sentences if not re.search(r"\[\d+\]", s)]
    if sentences and len(uncited) / len(sentences) > 0.34:
        problems.append(f"{len(uncited)} of {len(sentences)} sentences have no citation")
    return problems


def mock_rag_responder(messages: list[dict[str, str]]) -> str:
    """Offline LLM: extractive answer = first sentence of the first two sources, cited."""
    user = messages[1]["content"]
    blocks = re.findall(r"\[(\d+)\][^\n]*\n([^\n]+)", user.split("SOURCES:", 1)[1].split("QUESTION:")[0])
    out = []
    for n, txt in blocks[:2]:
        first = re.split(r"(?<=[.!?])\s+", txt.strip())[0]
        out.append(f"{first.rstrip('.')} [{n}].")
    return " ".join(out) or "INSUFFICIENT_EVIDENCE"
