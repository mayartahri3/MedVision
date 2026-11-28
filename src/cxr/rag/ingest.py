"""Ingestion: NCBI Bookshelf pages or local files -> clean markdown with metadata.

Output format (one file per source in rag.docs_dir):
    ---
    doc_id / title / url / publisher / license / last_update / retrieved
    ---
    ## Section
    paragraph ...
"""
from __future__ import annotations

import datetime as dt
import re
import time
from pathlib import Path
from typing import Any

import yaml

SKIP_SECTIONS = {"references", "review questions", "disclosure", "author information and affiliations",
                 "comment on this article", "copyright", "authors", "affiliations"}
PROMO = ("Last Update", "This book is", "Access free multiple choice", "- Access free multiple choice",
         "Click here for a simplified", "- Click here for a simplified", "Comment on this article",
         "- Comment on this article", "Disclosure:", "NCBI Bookshelf. A service")
CITATION = re.compile(r"\s?\[(?:\d+(?:\s?[,\-–]\s?\d+)*)\]")
SEE_IMAGE = re.compile(r"\s?\((?:see )?Images?\.[^)]*\)", re.I)
USER_AGENT = "cxr-assistant/1.0 (academic research prototype; NCBI Bookshelf polite fetcher)"


def clean_text(s: str) -> str:
    s = CITATION.sub("", s)
    s = SEE_IMAGE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_ncbi_html(html: str) -> dict[str, Any]:
    """Sections of an NCBI Bookshelf article (also works for most article-like HTML)."""
    parsed = _parse_html(html, use_main=True)
    if sum(len(x["paragraphs"]) for x in parsed["sections"]) < 3:
        parsed = _parse_html(html, use_main=False)       # unknown layout: scan the whole page
    return parsed


def _parse_html(html: str, use_main: bool) -> dict[str, Any]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "form"]):
        tag.decompose()
    full_text = soup.get_text(" ")
    lic = re.search(r"(This (?:book|chapter|work) is (?:distributed|licensed) under.{0,300}?"
                    r"(?:\((?:CC|Creative)[^)]*\)|licen[cs]e\b))", re.sub(r"\s+", " ", full_text))
    upd = re.search(r"Last Update:\s*([A-Z][a-z]+ \d{1,2}, \d{4})", full_text)
    # NCBI Bookshelf: the article body is div.body-content (header, authors and sidebar excluded)
    root = (soup.select_one("div.body-content") or soup.find(id="maincontent") or soup.find("article")
            or soup.find("div", class_="document") if use_main else None) or soup.body or soup
    title_tag = root.find("h1") or soup.find("title")
    title = clean_text(title_tag.get_text(" ")) if title_tag else ""

    sections: list[dict[str, Any]] = []
    current = {"heading": "Overview", "paragraphs": []}
    skipping = False
    for el in root.find_all(["h2", "h3", "h4", "p", "li", "table"]):
        in_figure = el.find_parent(class_=re.compile(r"\b(fig|iconblock)\b")) is not None
        if in_figure:                        # figure: keep the caption as text of the current section
            if el.name == "p" and "float-caption" in (el.get("class") or []) and not skipping:
                cap = clean_text(el.get_text(" ")).replace("(more...)", "").strip()
                if len(cap) > 25:
                    current["paragraphs"].append(f"Figure: {cap}")
            continue
        if el.name in ("h2", "h3", "h4"):
            head = clean_text(el.get_text(" "))
            if el.name == "h2":
                skipping = head.lower().rstrip(":") in SKIP_SECTIONS
            if skipping:
                continue
            if current["paragraphs"]:
                sections.append(current)
            current = {"heading": head, "paragraphs": []}
            continue
        if skipping:
            continue
        if el.name == "li" and el.find(["p", "li"]):
            continue                         # nested <p>/<li> children are collected on their own
        if el.name == "table":
            rows = [" | ".join(clean_text(c.get_text(" ")) for c in tr.find_all(["th", "td"]))
                    for tr in el.find_all("tr")]
            txt = "\n".join(r for r in rows if r.strip(" |"))
        else:
            txt = clean_text(el.get_text(" "))
            if el.name == "li":
                txt = "- " + txt
        if len(txt) > 25 and "Copyright" not in txt[:40] and not txt.startswith(PROMO):
            current["paragraphs"].append(txt)
    if current["paragraphs"]:
        sections.append(current)
    return {"title": title, "sections": sections, "license_text": lic.group(1) if lic else None,
            "last_update": upd.group(1) if upd else None}


def read_local(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix in (".html", ".htm"):
        return parse_ncbi_html(path.read_text(encoding="utf-8", errors="ignore"))
    if suffix == ".pdf":
        from pypdf import PdfReader
        pages = [clean_text(p.extract_text() or "") for p in PdfReader(str(path)).pages]
        return {"title": path.stem, "license_text": None, "last_update": None,
                "sections": [{"heading": f"Page {i + 1}", "paragraphs": [t]} for i, t in enumerate(pages) if t]}
    text = path.read_text(encoding="utf-8", errors="ignore")
    sections, cur = [], {"heading": "Overview", "paragraphs": []}
    for block in re.split(r"\n\s*\n", text):
        b = block.strip()
        if not b:
            continue
        if b.startswith("#"):
            if cur["paragraphs"]:
                sections.append(cur)
            cur = {"heading": b.lstrip("# ").strip(), "paragraphs": []}
        else:
            cur["paragraphs"].append(clean_text(b))
    if cur["paragraphs"]:
        sections.append(cur)
    return {"title": path.stem, "sections": sections, "license_text": None, "last_update": None}


def fetch_url(url: str, timeout: int = 30) -> tuple[str, int]:
    import requests
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    return r.text, r.status_code


def page_diagnostic(html: str) -> str:
    """What the server actually returned, for the error message."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html[:200000], "html.parser")
    title = (soup.title.get_text(" ").strip() if soup.title else "")[:80]
    text = re.sub(r"\s+", " ", soup.get_text(" "))[:140]
    return f"{len(html)} chars, title='{title}', text='{text}'"


MANUAL_HINT = ("open the URL in your browser and save the page (Ctrl+S, 'Webpage, HTML only') or the "
               "article PDF as data/knowledge/raw/<doc_id>.html / .pdf, then rerun")


def to_markdown(meta: dict[str, Any], parsed: dict[str, Any]) -> str:
    front = {k: meta.get(k) for k in ("doc_id", "title", "url", "publisher", "license", "labels", "note")}
    front["license_statement"] = parsed.get("license_text")
    front["last_update"] = parsed.get("last_update")
    front["retrieved"] = dt.date.today().isoformat()
    body = []
    for s in parsed["sections"]:
        body += [f"## {s['heading']}", ""] + [p + "\n" for p in s["paragraphs"]]
    return "---\n" + yaml.safe_dump(front, sort_keys=False, allow_unicode=True) + "---\n\n" + "\n".join(body)


def load_markdown(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    text = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    if text.startswith("---"):
        _, fm, text = text.split("---", 2)
        meta = yaml.safe_load(fm) or {}
    return meta, read_local_text(text)


def read_local_text(text: str) -> list[dict[str, Any]]:
    sections, cur = [], {"heading": "Overview", "paragraphs": []}
    for block in re.split(r"\n\s*\n", text):
        b = block.strip()
        if not b:
            continue
        if b.startswith("## "):
            if cur["paragraphs"]:
                sections.append(cur)
            cur = {"heading": b[3:].strip(), "paragraphs": []}
        else:
            cur["paragraphs"].append(b)
    if cur["paragraphs"]:
        sections.append(cur)
    return sections


def ingest_all(cfg: dict[str, Any], root: Path, refresh: bool = False, delay_s: float = 1.0) -> list[dict[str, Any]]:
    """Fetch / read every manifest source into docs_dir. Returns a status row per source."""
    manifest = yaml.safe_load((root / cfg["rag"]["manifest"]).read_text())
    defaults = manifest.get("defaults", {})
    docs_dir = root / cfg["rag"]["docs_dir"]; docs_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = root / cfg["rag"]["raw_dir"]
    status = []
    for src in manifest["sources"]:
        meta = {**defaults, **src}
        out = docs_dir / f"{meta['doc_id']}.md"
        if out.exists() and not refresh:
            status.append({"doc_id": meta["doc_id"], "status": "cached"}); continue
        try:
            local = next((raw_dir / f"{meta['doc_id']}{e}" for e in (".html", ".htm", ".pdf", ".md", ".txt")
                          if (raw_dir / f"{meta['doc_id']}{e}").exists()), None)
            if meta.get("file"):
                parsed = read_local(raw_dir / meta["file"])
            elif local is not None:                                 # saved manually from a browser
                parsed = read_local(local)
            else:
                html, code = fetch_url(meta["url"])
                time.sleep(delay_s)                                 # be polite to NCBI
                if code != 200:
                    raise RuntimeError(f"HTTP {code} ({page_diagnostic(html)}) -> {MANUAL_HINT}")
                parsed = parse_ncbi_html(html)
                if sum(len(x["paragraphs"]) for x in parsed["sections"]) < 3:
                    raise RuntimeError(f"not the article page ({page_diagnostic(html)}) -> {MANUAL_HINT}")
            n_par = sum(len(s["paragraphs"]) for s in parsed["sections"])
            if n_par < 3:
                raise ValueError(f"only {n_par} paragraphs extracted -> {MANUAL_HINT}")
            out.write_text(to_markdown(meta, parsed), encoding="utf-8")
            status.append({"doc_id": meta["doc_id"], "status": "ok", "sections": len(parsed["sections"]),
                           "paragraphs": n_par})
        except Exception as e:
            status.append({"doc_id": meta["doc_id"], "status": f"FAILED: {e}"})
    return status
