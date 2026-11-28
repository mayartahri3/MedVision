"""Rule-based checks of an LLM-written report against the structured case.

Each violation has a type, so evaluation can report rates per failure mode:
  unsupported_finding  - a finding the model did not flag is stated (hallucination)
  omitted_finding      - a positive/uncertain finding is missing
  downgraded_finding   - a POSITIVE (flagged) finding described as unlikely / limited / low
  missing_hedge        - an uncertain finding is stated without hedging language
  wrong_probability    - a number that does not match the case probabilities
  unsupported_location - left/right claim not backed by the Grad-CAM attention side
  forbidden_content    - treatment / medication advice or definitive-diagnosis wording
  bad_recommendation   - recommendation outside the allowed list
  schema               - missing / malformed fields
"""
from __future__ import annotations

import re
from typing import Any

from cxr.report.case import TERMS

NEGATION = re.compile(r"\b(no|not|without|absence of|absent|negative for|free of|neither|nor|"
                      r"unremarkable|not suggested|not seen|not identified|not detected)\b", re.I)
HEDGE = re.compile(r"\b(possible|possibly|may|might|cannot be excluded|can ?not be excluded|"
                   r"indeterminate|uncertain|equivocal|questionable|suspected|suspicious|"
                   r"borderline|low confidence|not excluded|could)\b", re.I)
FORBIDDEN = re.compile(r"(antibiotic|diuretic|prescri|dosage|\bmg\b|administer|chest tube|thoracentesis|"
                       r"\bsurgery\b|surgical|\btherapy\b|\btreatment\b|definitely|\bconfirm(s|ed)?\b|"
                       r"diagnosed with|certainly|unequivocal)", re.I)
MINIMIZE = re.compile(r"\b(limited evidence|little evidence|unlikely|low likelihood|limited likelihood|"
                      r"low probability|low suspicion|not likely|minimal evidence|improbable)\b", re.I)
NUMBER = re.compile(r"(?<![\w.])(0?\.\d{1,3}|\d{1,3}(?:\.\d+)?\s?%)")
SIDE = re.compile(r"\b(right|left|bilateral|bilaterally)\b", re.I)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n+", text) if s.strip()]


def _mentions(sentence: str, label: str) -> bool:
    s = sentence.lower()
    return any(w in s for w in TERMS.get(label, ("", [label.lower()]))[1])


def validate(report: dict[str, Any], case: dict[str, Any]) -> list[dict[str, str]]:
    v: list[dict[str, str]] = []
    if not isinstance(report.get("findings"), str) or not isinstance(report.get("impression"), list):
        return [{"type": "schema", "detail": "expected {'findings': str, 'impression': [str], "
                                              "'recommendations': [str]}"}]
    recs = report.get("recommendations", []) or []
    text_parts = [report["findings"], *map(str, report["impression"])]
    sentences = [s for part in text_parts for s in _sentences(part)]
    full = " ".join(text_parts)

    flagged = {f["label"]: f for f in case["positive"] + case["uncertain"]}
    all_labels = set(TERMS)

    # hallucinated findings: affirmative mention of a label the model did not flag
    for lab in all_labels - set(flagged):
        for s in sentences:
            if _mentions(s, lab) and not NEGATION.search(s):
                v.append({"type": "unsupported_finding", "detail": f"{lab}: '{s[:120]}'"})
                break

    for lab, f in flagged.items():
        hits = [s for s in sentences if _mentions(s, lab)]
        if not hits:
            v.append({"type": "omitted_finding", "detail": lab})
            continue
        if f["status"] == "uncertain" and not any(HEDGE.search(s) for s in hits):
            v.append({"type": "missing_hedge", "detail": f"{lab}: '{hits[0][:120]}'"})
        if f["status"] in ("positive", "uncertain") and all(NEGATION.search(s) and not HEDGE.search(s)
                                                             for s in hits):
            v.append({"type": "omitted_finding", "detail": f"{lab} only mentioned as negative"})
        elif f["status"] == "positive" and any(MINIMIZE.search(s) for s in hits):
            v.append({"type": "downgraded_finding",
                      "detail": f"{lab} is flagged but described as unlikely: '{next(s for s in hits if MINIMIZE.search(s))[:120]}'"})
        for s in hits:                                    # laterality must match Grad-CAM
            sides = {m.lower().replace("bilaterally", "bilateral") for m in SIDE.findall(s)}
            if sides and f.get("attention_side") not in sides:
                v.append({"type": "unsupported_location",
                          "detail": f"{lab}: says {sorted(sides)}, attention side = {f.get('attention_side')}"})
                break

    groups = case["positive"] + case["uncertain"] + case["negative_focus"]
    allowed_numbers = [f["probability"] for f in groups] + [f["baseline_rate"] for f in groups if f.get("baseline_rate")]
    for m in NUMBER.findall(full):
        val = float(m.replace("%", "").strip()) / (100 if "%" in m else 1)
        if not any(abs(val - a) <= 0.015 for a in allowed_numbers):
            v.append({"type": "wrong_probability", "detail": m})

    for m in FORBIDDEN.finditer(full + " " + " ".join(map(str, recs))):
        v.append({"type": "forbidden_content", "detail": m.group(0)})

    allowed = [a.lower().rstrip(".") for a in case["allowed_recommendations"]]
    for r in recs:
        if not any(a in str(r).lower() for a in allowed):
            v.append({"type": "bad_recommendation", "detail": str(r)[:120]})
    return v
