"""Step 7 - preliminary report generation with guardrails.

Pipeline: case -> LLM (JSON) -> guardrails -> 1 corrective retry -> template fallback.
The LLM only writes the narrative (findings + impression). Safety-critical parts
are always deterministic: uncertainty warnings, limitations and the disclaimer.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from cxr.inference import DISCLAIMER
from cxr.llm import LLMError, parse_json
from cxr.report.guardrails import validate
from cxr.report.prompt import build_messages, correction_message, prompt_hash
from cxr.report.template import template_report


@dataclass
class ReportResult:
    case: dict[str, Any]
    report: dict[str, Any]
    markdown: str
    source: str                                # "llm" | "llm_after_retry" | "template_fallback"
    attempts: int
    violations_first: list[dict[str, str]] = field(default_factory=list)
    violations_final: list[dict[str, str]] = field(default_factory=list)
    llm_model: str = ""
    prompt_version: str = "v1"
    prompt_hash: str = ""
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_responses: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ReportGenerator:
    def __init__(self, llm, cfg: dict[str, Any]):
        self.llm = llm
        self.cfg = cfg
        self.version = cfg["report"]["prompt_version"]
        self.max_retries = cfg["report"]["max_retries"]

    def generate(self, case: dict[str, Any]) -> ReportResult:
        messages = build_messages(case, self.version)
        t0, raws, first, tokens = time.time(), [], None, [0, 0]
        report, violations, source, error = None, [], "template_fallback", None
        attempts = 0
        try:
            for attempt in range(self.max_retries + 1):
                attempts += 1
                resp = self.llm.chat(messages, json_mode=True)
                raws.append(resp.text)
                tokens[0] += resp.prompt_tokens; tokens[1] += resp.completion_tokens
                try:
                    candidate = parse_json(resp.text)
                    violations = validate(candidate, case)
                except Exception as e:  # unparseable output counts as a schema violation
                    candidate, violations = None, [{"type": "schema", "detail": f"unparseable JSON: {e}"}]
                if first is None:
                    first = violations
                if not violations:
                    report, source = candidate, "llm" if attempt == 0 else "llm_after_retry"
                    break
                messages = messages + [{"role": "assistant", "content": resp.text}, correction_message(violations)]
        except LLMError as e:
            error = str(e)
        if report is None:                                   # deterministic, guardrail-safe
            report = template_report(case)
            violations = validate(report, case)
        md = render_markdown(case, report, source)
        return ReportResult(case=case, report=report, markdown=md, source=source, attempts=attempts,
                            violations_first=first or [], violations_final=violations,
                            llm_model=getattr(self.llm, "model", ""), prompt_version=self.version,
                            prompt_hash=prompt_hash(self.version), latency_s=time.time() - t0,
                            prompt_tokens=tokens[0], completion_tokens=tokens[1], raw_responses=raws, error=error)


def render_markdown(case: dict[str, Any], report: dict[str, Any], source: str) -> str:
    s = case["study"]
    lines = ["# Preliminary chest radiograph report (AI-generated draft)", "",
             f"**Examination:** {s.get('modality', 'Chest radiograph')}  ",
             f"**AI model:** {s.get('model', '-')}  ",
             f"**Draft source:** {'language model, validated by guardrails' if source.startswith('llm') else 'deterministic template'}",
             "", "## Findings", "", report["findings"], "", "## Impression", ""]
    lines += [f"{i}. {x}" for i, x in enumerate(report["impression"], 1)] or ["-"]
    if case["uncertain"]:                                    # always present, never LLM-written
        limited = [f for f in case["uncertain"] if f.get("reliability") == "limited"]
        specific = [f for f in case["uncertain"] if f not in limited]
        lines += ["", "## ⚠️ Uncertain findings (require radiologist attention)", ""]
        lines += [f"- **{f['term']}**: probability {f['probability']:.2f}"
                  + (f" (dataset baseline {f['baseline_rate']:.2f})" if f.get("baseline_rate") else "")
                  + ", inside the model's uncertainty band"
                  + (f"; attention over the {f['attention_region']}" if f.get("attention_region") else "")
                  for f in specific]
        if limited:
            lines.append("- **Low-specificity signals** (model reliability limited, cannot be excluded): "
                         + ", ".join(f"{f['term']} {f['probability']:.2f}" for f in limited))
    if report.get("recommendations"):
        lines += ["", "## Recommendations", ""] + [f"- {r}" for r in report["recommendations"]]
    lines += ["", "## Model limitations", ""] + [f"- {x}" for x in case["limitations"]]
    lines += ["", "---", f"*{DISCLAIMER}*", "", "**Radiologist validation:** ☐ Approved  ☐ Edited  ☐ Rejected"]
    return "\n".join(lines)
