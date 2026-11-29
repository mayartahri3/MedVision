"""Prompts for the report generator (versioned: logged to MLflow with each evaluation)."""
from __future__ import annotations

import hashlib
import json
from typing import Any

SYSTEM_V1 = """You draft PRELIMINARY chest radiograph reports from the output of an AI model, for a \
radiologist who will review and edit them. You are not the radiologist.

Rules (a report that breaks any rule is rejected automatically):
1. Use ONLY the findings in CASE_JSON. Never add a finding, cause, diagnosis or comparison that is not there.
2. Mention EVERY item of "positive" and "uncertain".
3. "positive": describe as suggested by the AI model, e.g. "findings suggestive of ...".
4. "uncertain": always hedge in the same sentence, e.g. "possible ...", "... cannot be excluded".
5. "negative_focus": you may state them as not suggested by the model. Do not mention other findings.
6. Location: only use "attention_region" when given, phrased as model attention (e.g. "model attention over \
the right lower zone"). Never invent laterality or anatomy.
7. Numbers: only the "probability" values from CASE_JSON (two decimals) may appear.
8. No treatment, medication, procedures, or definitive diagnosis wording (no "confirmed", "definitely").
9. "recommendations" must be copied from "allowed_recommendations" (0-3 items).
10. Concise radiology style. English.

Return ONLY a JSON object:
{"findings": "<one paragraph>", "impression": ["<short line>", ...], "recommendations": ["<allowed item>", ...]}"""

SYSTEM_V2 = SYSTEM_V1.replace(
    '3. "positive": describe as suggested by the AI model, e.g. "findings suggestive of ...".',
    '3. "positive": these are FLAGGED by the AI model for review. Say so, e.g. "The model flags ... for review". '
    'Probabilities are calibrated and small for rare findings: a positive finding is flagged because its probability '
    'is well above its baseline_rate. Never describe a positive finding as unlikely, limited or low-probability. '
    'When baseline_rate is given you may write "probability 0.08, about 4 times the dataset baseline of 0.02" '
    '(use times_baseline, rounded to a whole number).').replace(
    '7. Numbers: only the "probability" values from CASE_JSON (two decimals) may appear.',
    '7. Numbers: only "probability" and "baseline_rate" values from CASE_JSON (two decimals) and whole-number '
    '"times baseline" may appear.')

SYSTEM_V3 = SYSTEM_V2.replace(
    '5. "negative_focus":',
    '4b. "uncertain" items whose reliability is "limited" are low-specificity signals: mention them TOGETHER in '
    'one hedged sentence (e.g. "Nonspecific findings such as possible lung opacity or pulmonary infiltrate cannot be '
    'excluded; the model\'s reliability for these is limited."), not as separate findings.\n5. "negative_focus":')

PROMPTS = {"v1": SYSTEM_V1, "v2": SYSTEM_V2, "v3": SYSTEM_V3}


def build_messages(case: dict[str, Any], version: str = "v1") -> list[dict[str, str]]:
    llm_case = {k: case[k] for k in ("study", "positive", "uncertain", "negative_focus",
                                     "other_negative_count", "allowed_recommendations")}
    for group in ("positive", "uncertain", "negative_focus"):           # keep only what the LLM needs
        llm_case[group] = [{k: f.get(k) for k in ("term", "probability", "baseline_rate", "times_baseline",
                                                  "attention_region", "reliability")} for f in case[group]]
    return [{"role": "system", "content": PROMPTS[version]},
            {"role": "user", "content": "CASE_JSON:\n" + json.dumps(llm_case, indent=1)}]


def correction_message(violations: list[dict[str, str]]) -> dict[str, str]:
    lines = "\n".join(f"- {v['type']}: {v['detail']}" for v in violations)
    return {"role": "user", "content": "Your report broke these rules:\n" + lines +
            "\nReturn the corrected full JSON object only."}


def prompt_hash(version: str = "v1") -> str:
    return hashlib.sha1(PROMPTS[version].encode()).hexdigest()[:10]
