"""Phase 3 tests - fully offline (mock LLM, TF-IDF embedder, fixture HTML pages)."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cxr.config import load_config  # noqa: E402
from cxr.llm import ChatLLM, LLMError, MockLLM, parse_json  # noqa: E402
from cxr.rag.assistant import (KnowledgeAssistant, check_citations, mock_rag_responder,  # noqa: E402
                               normalize_citations)
from cxr.rag.index import HybridIndex, chunk_documents  # noqa: E402
from cxr.rag.ingest import ingest_all, parse_ncbi_html  # noqa: E402
from cxr.report.case import attention_region, build_case, findings_from_probabilities  # noqa: E402
from cxr.report.generator import ReportGenerator  # noqa: E402
from cxr.report.guardrails import validate  # noqa: E402
from cxr.report.template import mock_report_responder, template_report  # noqa: E402

CFG = load_config()
FIX = ROOT / "tests" / "fixtures" / "knowledge"


def _case(**kw):
    cam = np.zeros((10, 10)); cam[7, 1:3] = 1.0                    # image-left lower = patient RIGHT lower
    findings = kw.get("findings") or [
        {"label": "Effusion", "probability": 0.71, "status": "positive"},
        {"label": "Pneumonia", "probability": 0.18, "status": "uncertain"},
        {"label": "Cardiomegaly", "probability": 0.03, "status": "negative"}]
    return build_case(findings, CFG, heatmaps={"Effusion": cam}, label_auroc={"Pneumonia": 0.74})


# ------------------------------------------------------------------ case / attention
def test_attention_region_uses_patient_orientation():
    cam = np.zeros((10, 10)); cam[1, 8] = 1.0                        # image right, top
    assert attention_region(cam)["text"] == "left upper zone"
    cam = np.zeros((10, 10)); cam[5, 1] = 1.0; cam[5, 8] = 1.0
    assert attention_region(cam)["side"] == "bilateral"


def test_case_groups_and_limitations():
    c = _case()
    assert [f["label"] for f in c["positive"]] == ["Effusion"]
    assert c["positive"][0]["attention_region"] == "right lower zone"
    assert any("Pneumonia" in x for x in c["limitations"])          # weak-AUROC caveat


def test_findings_from_probabilities():
    cal = {"per_label": {"A": {"t_low": 0.1, "t_high": 0.5}, "B": {"t_low": 0.1, "t_high": 0.5, "low_support": True}}}
    st = {f["label"]: (f["status"], f["low_support"]) for f in findings_from_probabilities({"A": 0.3, "B": 0.6}, cal)}
    assert st == {"A": ("uncertain", False), "B": ("positive", True)}


# ------------------------------------------------------------------ guardrails
@pytest.mark.parametrize("text,vtype", [
    ("Findings suggestive of pleural effusion, 0.71. Possible pneumonia, 0.18. Pneumothorax is present.",
     "unsupported_finding"),
    ("Findings suggestive of pleural effusion, 0.71.", "omitted_finding"),
    ("Pleural effusion, 0.71. Pneumonia is seen, 0.18.", "missing_hedge"),
    ("Pleural effusion, 0.93. Possible pneumonia, 0.18.", "wrong_probability"),
    ("Left pleural effusion, 0.71. Possible pneumonia, 0.18.", "unsupported_location"),
    ("Pleural effusion, 0.71. Possible pneumonia, 0.18. Start antibiotics.", "forbidden_content"),
    ("Limited evidence of pleural effusion, 0.71. Possible pneumonia, 0.18.", "downgraded_finding"),
])
def test_guardrails_detect(text, vtype):
    v = validate({"findings": text, "impression": [], "recommendations": []}, _case())
    assert vtype in {x["type"] for x in v}, v


def test_guardrails_accept_good_report_and_negations():
    good = {"findings": "Findings suggestive of pleural effusion (model attention over the right lower zone), "
                        "probability 0.71. Possible pneumonia cannot be excluded (0.18). No pneumothorax or "
                        "cardiomegaly suggested.",
            "impression": ["AI-suggested pleural effusion."],
            "recommendations": ["Correlate with clinical findings."]}
    assert validate(good, _case()) == []
    assert validate({"findings": 1}, _case())[0]["type"] == "schema"
    bad_rec = dict(good, recommendations=["Perform CT tomorrow."])
    assert {x["type"] for x in validate(bad_rec, _case())} == {"bad_recommendation"}


def test_template_always_passes_guardrails():
    rng = np.random.default_rng(0)
    labels = list(CFG["labels"]["nih"]) + ["Lung_Opacity"]
    for _ in range(40):
        f = [{"label": l, "probability": float(rng.random()), "status": rng.choice(["positive", "uncertain", "negative"],
              p=[.1, .15, .75])} for l in labels]
        c = build_case(f, CFG)
        assert validate(template_report(c), c) == []


# ------------------------------------------------------------------ generator
def test_generator_retry_then_success():
    good = mock_report_responder
    answers = iter(['{"findings": "Pneumothorax.", "impression": [], "recommendations": []}'])
    llm = MockLLM(lambda m: next(answers, None) or good(m))
    r = ReportGenerator(llm, CFG).generate(_case())
    assert r.source == "llm_after_retry" and r.attempts == 2 and r.violations_final == []
    assert "Your report broke these rules" in llm.calls[1][-1]["content"]


def test_generator_fallback_on_llm_error_and_garbage():
    class Down:
        model = "down"
        def chat(self, *a, **k):
            raise LLMError("503")
    r = ReportGenerator(Down(), CFG).generate(_case())
    assert r.source == "template_fallback" and r.error and r.violations_final == []
    r = ReportGenerator(MockLLM(lambda m: "not json at all"), CFG).generate(_case())
    assert r.source == "template_fallback" and r.violations_first[0]["type"] == "schema"
    assert "Uncertain findings" in r.markdown and "not a medical device" in r.markdown


def test_parse_json_and_missing_key(monkeypatch):
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Here you go: {"a": 2} thanks') == {"a": 2}
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMError):
        ChatLLM(CFG["llm"])


# ------------------------------------------------------------------ RAG
def test_parse_ncbi_html_cleans_and_drops_references():
    r = parse_ncbi_html((FIX / "fx-effusion.html").read_text())
    text = " ".join(p for s in r["sections"] for p in s["paragraphs"])
    assert "[1]" not in text and "reference that must be dropped" not in text
    assert "CC BY-NC-ND 4.0" in r["license_text"] and r["last_update"] == "August 12, 2024"


def test_parse_real_ncbi_layout_figures_and_header():
    """Mirrors a real NCBI Bookshelf page: header, figure blocks with <h4>, promo links, disclosures."""
    r = parse_ncbi_html((FIX / "ncbi_layout.html").read_text())
    heads = [s["heading"] for s in r["sections"]]
    assert heads == ["Introduction", "Evaluation"]                    # no header / Figure / References sections
    intro = r["sections"][0]["paragraphs"]
    assert any(p.startswith("Figure: Chest film caption") and "(more...)" not in p for p in intro)
    assert intro[-1].startswith("Paragraph two after the figure")       # text after a figure stays in its section
    text = " ".join(p for s in r["sections"] for p in s["paragraphs"])
    for junk in ("NCBI Bookshelf", "Author One", "multiple choice", "Disclosure", "Reference text", "[1]"):
        assert junk not in text
    assert "CC BY-NC-ND 4.0" in r["license_text"]


@pytest.fixture()
def kb(tmp_path):
    (tmp_path / "raw").mkdir()
    for f in FIX.glob("fx-*.html"):
        shutil.copy(f, tmp_path / "raw" / f.name)
    docs = ["fx-effusion", "fx-pneumothorax"]
    (tmp_path / "sources.yaml").write_text(yaml.safe_dump({"defaults": {"license": "CC BY-NC-ND 4.0"}, "sources": [
        {"doc_id": d, "title": d, "url": f"https://example.org/{d}", "labels": []} for d in docs]}))
    cfg = json.loads(json.dumps(CFG))
    cfg["rag"].update(manifest="sources.yaml", docs_dir="docs", raw_dir="raw", embedder="tfidf")
    status = ingest_all(cfg, tmp_path)
    assert all(s["status"] == "ok" for s in status)
    idx = HybridIndex.build(chunk_documents(tmp_path / "docs", 180, 40), "tfidf")
    idx.save(tmp_path / "index")
    return cfg, HybridIndex.load(tmp_path / "index")


def test_index_retrieves_and_roundtrips(kb):
    cfg, idx = kb
    for mode in ("dense", "sparse", "hybrid"):
        assert idx.search("tension pneumothorax mediastinum", 1, mode)[0]["doc_id"] == "fx-pneumothorax"
    assert idx.meta["n_docs"] == 2


def test_assistant_refuses_without_calling_llm(kb):
    cfg, idx = kb
    llm = MockLLM(mock_rag_responder)
    a = KnowledgeAssistant(idx, llm, cfg).ask("How do I reset a Wi-Fi router?")
    assert a.refused and a.reason == "low_relevance" and llm.calls == []


def test_assistant_cites_and_validates(kb):
    cfg, idx = kb
    a = KnowledgeAssistant(idx, MockLLM(mock_rag_responder), cfg).ask("What is a pleural effusion?")
    assert not a.refused and a.citations and a.citations[0]["doc_id"] == "fx-effusion"
    bad = KnowledgeAssistant(idx, MockLLM(lambda m: "Effusion is fluid [9]. More text here without cite."), cfg)
    r = bad.ask("What is a pleural effusion?")
    assert r.refused and r.reason == "citation_check_failed" and r.attempts == 2
    ins = KnowledgeAssistant(idx, MockLLM(lambda m: "INSUFFICIENT_EVIDENCE"), cfg).ask("What is a pleural effusion?")
    assert ins.refused and ins.reason == "llm_insufficient_evidence"


def test_case_aware_query(kb):
    cfg, idx = kb
    case = {"positive": [{"term": "pleural effusion", "status": "positive", "probability": 0.7}], "uncertain": []}
    a = KnowledgeAssistant(idx, MockLLM(mock_rag_responder), cfg).ask("What does this finding mean?", case)
    assert "pleural effusion" in a.retrieval_query and a.citations[0]["doc_id"] == "fx-effusion"


def test_check_citations():
    assert check_citations("Fluid in the pleural space [1]. It blunts angles [2].", 2) == []
    assert "no citations" in check_citations("No cites at all in this sentence.", 2)
    assert any("non-existent" in p for p in check_citations("Claim one here [3].", 2))


def test_normalize_citations_from_real_llm_styles():
    for raw in ["Fluid in the pleural space 【1】. It blunts angles 【2†L10-L15】.",
                "Fluid in the pleural space [1, 2]. It blunts angles [2-3].",
                "Fluid in the pleural space [Source 1]. It blunts angles (Source 2).",
                "Fluid in the pleural space [1†L5]. It blunts angles [S2]."]:
        assert check_citations(normalize_citations(raw), 3) == [], raw


def test_assistant_accepts_gpt_oss_citations_and_keeps_raw(kb):
    cfg, idx = kb
    llm = MockLLM(lambda m: "A pleural effusion is fluid in the pleural space 【1】. Light criteria classify it 【2】.")
    a = KnowledgeAssistant(idx, llm, cfg).ask("What is a pleural effusion?")
    assert not a.refused and a.attempts == 1 and "【1】" in a.raw_responses[0]


def test_baseline_rate_in_case_and_allowed_numbers():
    f = [{"label": "Edema", "probability": 0.08, "status": "positive", "prevalence": 0.02}]
    c = build_case(f, CFG)
    assert c["positive"][0]["baseline_rate"] == 0.02 and c["positive"][0]["times_baseline"] == 4.0
    ok = {"findings": "The model flags pulmonary edema for review (probability 0.08, about 4 times the dataset "
                      "baseline of 0.02).", "impression": ["Flagged by the AI model: pulmonary edema."],
          "recommendations": []}
    assert validate(ok, c) == []


def test_limited_uncertain_findings_grouped_and_safe():
    f = [{"label": l, "probability": p, "status": "uncertain"} for l, p in
         [("Lung_Opacity", 0.35), ("Infiltration", 0.22), ("Pneumonia", 0.03)]]
    c = build_case(f, CFG, label_auroc={"Lung_Opacity": 0.73, "Infiltration": 0.71, "Pneumonia": 0.74})
    r = template_report(c)
    assert r["findings"].count("Nonspecific findings cannot be excluded") == 1
    assert validate(r, c) == []


def test_umbrella_terms_expand_retrieval_only(kb):
    from cxr.rag.assistant import _expand
    assert "consolidation" in _expand("What are the radiographic signs of lung opacity?")
    assert "consolidation" in _expand("What does a pulmonary infiltrate look like?")
    assert _expand("What is a pneumothorax?") == "What is a pneumothorax?"
    cfg, idx = kb
    a = KnowledgeAssistant(idx, MockLLM(mock_rag_responder), cfg).ask("What are the signs of lung opacity?")
    assert a.question == "What are the signs of lung opacity?" and "consolidation" in a.retrieval_query
