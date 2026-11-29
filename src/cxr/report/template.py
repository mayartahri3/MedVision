"""Deterministic report writer: guardrail-safe fallback, and the offline 'mock' LLM."""
from __future__ import annotations

import json
from typing import Any


def _loc(f: dict[str, Any]) -> str:
    return f" (model attention over the {f['attention_region']})" if f.get("attention_region") else ""


def _base(f: dict[str, Any]) -> str:
    return f", dataset baseline {f['baseline_rate']:.2f}" if f.get("baseline_rate") else ""


def template_report(case: dict[str, Any]) -> dict[str, Any]:
    sentences, impression = [], []
    for f in case["positive"]:
        sentences.append(f"The model flags {f['term']} for review{_loc(f)} "
                         f"(probability {f['probability']:.2f}{_base(f)}).")
        impression.append(f"Flagged by the AI model: {f['term']}.")
    limited = [f for f in case["uncertain"] if f.get("reliability") == "limited" and not f.get("attention_region")]
    for f in case["uncertain"]:
        if f in limited and len(limited) > 1:
            continue
        sentences.append(f"Possible {f['term']}{_loc(f)}; this cannot be excluded "
                         f"(model probability {f['probability']:.2f}, indeterminate).")
        impression.append(f"Possible {f['term']}, indeterminate.")
    if len(limited) > 1:
        names = ", ".join(f"possible {f['term']} ({f['probability']:.2f})" for f in limited)
        sentences.append(f"Nonspecific findings cannot be excluded: {names}; the model's reliability for these "
                         "findings is limited.")
        impression.append("Possible nonspecific findings of limited reliability: "
                          + ", ".join(f["term"] for f in limited) + ".")
    if case["negative_focus"]:
        names = ", ".join(f["term"] for f in case["negative_focus"])
        sentences.append(f"No {names} suggested by the model.")
    if not case["positive"] and not case["uncertain"]:
        impression.append("No abnormality flagged by the AI model.")
    recs = [case["allowed_recommendations"][0]]
    if case["uncertain"]:
        recs.append(case["allowed_recommendations"][1])
    return {"findings": " ".join(sentences) or "No findings flagged by the AI model.",
            "impression": impression, "recommendations": recs}


def mock_report_responder(messages: list[dict[str, str]]) -> str:
    """Offline LLM: reads CASE_JSON from the prompt and answers with the template report."""
    user = next(m["content"] for m in messages if m["role"] == "user" and "CASE_JSON" in m["content"])
    case = json.loads(user.split("CASE_JSON:", 1)[1])
    case.setdefault("allowed_recommendations", ["Radiologist review of the flagged findings is required.",
                                                "Correlate with clinical findings."])
    return json.dumps(template_report(case))
