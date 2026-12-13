"""Minimal OpenAI-compatible chat client (Groq, OpenAI, Ollama) + an offline mock.

Plain `requests` keeps the dependency surface small and every call inspectable:
each response carries latency and token usage for MLflow.
"""
from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import requests


@dataclass
class LLMResponse:
    text: str
    model: str
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


class LLMError(RuntimeError):
    pass


class ChatLLM:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.provider = cfg["provider"]
        self.model = cfg["model"]
        p = cfg["providers"][self.provider]
        self.base_url = p["base_url"].rstrip("/")
        key_env = p.get("api_key_env")
        self.api_key = os.getenv(key_env) if key_env else None
        if key_env and not self.api_key:
            raise LLMError(f"Environment variable {key_env} is not set (API key for {self.provider}).")

    def chat(self, messages: list[dict[str, str]], json_mode: bool = False,
             temperature: float | None = None) -> LLMResponse:
        body: dict[str, Any] = {"model": self.model, "messages": messages,
                                "temperature": self.cfg["temperature"] if temperature is None else temperature,
                                "max_tokens": self.cfg["max_tokens"]}
        if json_mode and self.cfg.get("json_mode", True):
            body["response_format"] = {"type": "json_object"}
        if self.cfg.get("reasoning_effort") and "gpt-oss" in self.model:
            body["reasoning_effort"] = self.cfg["reasoning_effort"]
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        t0 = time.time()
        for attempt in range(3):                      # retry on rate limits / transient errors
            r = requests.post(f"{self.base_url}/chat/completions", headers=headers, json=body,
                              timeout=self.cfg.get("timeout_s", 60))
            if r.status_code in (429, 500, 502, 503) and attempt < 2:
                time.sleep(float(r.headers.get("retry-after", 2 * (attempt + 1))))
                continue
            break
        if r.status_code != 200:
            raise LLMError(f"{self.provider} {r.status_code}: {r.text[:300]}")
        data = r.json()
        usage = data.get("usage", {}) or {}
        return LLMResponse(text=data["choices"][0]["message"].get("content") or "", model=data.get("model", self.model),
                           latency_s=time.time() - t0, prompt_tokens=usage.get("prompt_tokens", 0),
                           completion_tokens=usage.get("completion_tokens", 0), raw=data)


class MockLLM:
    """Offline stand-in. `responder(messages) -> str`; the default echoes a valid empty JSON."""

    provider = "mock"

    def __init__(self, responder: Callable[[list[dict[str, str]]], str] | None = None, model: str = "mock"):
        self.responder = responder or (lambda m: "{}")
        self.model = model
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages, json_mode: bool = False, temperature: float | None = None) -> LLMResponse:
        self.calls.append(messages)
        t0 = time.time()
        text = self.responder(messages)
        return LLMResponse(text=text, model=self.model, latency_s=time.time() - t0,
                           prompt_tokens=sum(len(m["content"]) for m in messages) // 4,
                           completion_tokens=len(text) // 4)


def make_llm(cfg: dict[str, Any], purpose: str = "report"):
    """purpose: 'report' or 'rag' (only matters for the offline mock)."""
    if cfg["llm"]["provider"] == "mock":
        if purpose == "rag":
            from cxr.rag.assistant import mock_rag_responder
            return MockLLM(mock_rag_responder)
        from cxr.report.template import mock_report_responder
        return MockLLM(mock_report_responder)
    return ChatLLM(cfg["llm"])


def parse_json(text: str) -> dict[str, Any]:
    """Tolerant JSON extraction (code fences, leading prose)."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise
