"""LLM client: Anthropic (Claude), OpenAI-compatible, or Ollama — over plain HTTP.

Using `requests` instead of each vendor's SDK keeps dependencies small and
makes switching providers a one-line .env change.

When no provider is configured the client runs in **offline mode**:
`available` is False, `complete()` returns None, and every copilot capability
falls back to deterministic templates (still grounded in the database), so the
whole app works without an API key.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

import requests

from src import config


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    seconds: float


class LLMClient:
    def __init__(self, provider: str | None = None):
        self.provider = self._resolve(provider or config.LLM_PROVIDER)
        self.model = {"anthropic": config.ANTHROPIC_MODEL, "openai": config.OPENAI_MODEL,
                      "ollama": config.OLLAMA_MODEL}.get(self.provider, "templates")
        self.last_error: str | None = None

    @staticmethod
    def _resolve(p: str) -> str:
        p = (p or "auto").lower()
        if p == "auto":
            if config.ANTHROPIC_API_KEY:
                return "anthropic"
            if config.OPENAI_API_KEY:
                return "openai"
            return "offline"
        if p == "anthropic" and not config.ANTHROPIC_API_KEY:
            return "offline"
        if p == "openai" and not config.OPENAI_API_KEY:
            return "offline"
        return p if p in ("anthropic", "openai", "ollama") else "offline"

    @property
    def available(self) -> bool:
        return self.provider != "offline"

    def label(self) -> str:
        return "Offline templates (no LLM configured)" if not self.available else f"{self.provider} · {self.model}"

    # ------------------------------------------------------------------ calls
    def complete(self, system: str, messages: list[dict] | str, max_tokens: int = 1200,
                 temperature: float = 0.0) -> LLMResponse | None:
        """Return the model's reply, or None in offline mode / on failure (error kept in last_error)."""
        if not self.available:
            return None
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        t0 = time.perf_counter()
        try:
            text = getattr(self, f"_{self.provider}")(system, messages, max_tokens, temperature)
            self.last_error = None
            return LLMResponse(text=text.strip(), provider=self.provider, model=self.model,
                               seconds=time.perf_counter() - t0)
        except Exception as e:  # network, quota, bad key ... -> caller falls back
            self.last_error = f"{type(e).__name__}: {e}"
            return None

    def complete_json(self, system: str, messages, max_tokens: int = 1200) -> dict | None:
        resp = self.complete(system + "\n\nReply with a single JSON object and nothing else.", messages, max_tokens)
        return None if resp is None else extract_json(resp.text)

    # -------------------------------------------------------------- providers
    def _anthropic(self, system, messages, max_tokens, temperature) -> str:
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": config.ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                  "system": system, "messages": messages},
            timeout=config.LLM_TIMEOUT_SECONDS)
        if r.status_code != 200:
            raise LLMError(f"Anthropic API {r.status_code}: {r.text[:300]}")
        return "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")

    def _openai(self, system, messages, max_tokens, temperature) -> str:
        r = requests.post(
            config.OPENAI_BASE_URL.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}", "Content-Type": "application/json"},
            json={"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                  "messages": [{"role": "system", "content": system}] + messages},
            timeout=config.LLM_TIMEOUT_SECONDS)
        if r.status_code != 200:
            raise LLMError(f"OpenAI API {r.status_code}: {r.text[:300]}")
        return r.json()["choices"][0]["message"]["content"]

    def _ollama(self, system, messages, max_tokens, temperature) -> str:
        r = requests.post(
            config.OLLAMA_URL.rstrip("/") + "/api/chat",
            json={"model": self.model, "stream": False, "options": {"temperature": temperature, "num_predict": max_tokens},
                  "messages": [{"role": "system", "content": system}] + messages},
            timeout=max(config.LLM_TIMEOUT_SECONDS, 120))
        if r.status_code != 200:
            raise LLMError(f"Ollama {r.status_code}: {r.text[:300]}")
        return r.json()["message"]["content"]


def extract_json(text: str) -> dict | None:
    """Pull the first JSON object out of a model reply (handles ```json fences)."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start = text.find("{")
        if start < 0:
            return None
        depth, end = 0, None
        in_str, esc = False, False
        for i, ch in enumerate(text[start:], start):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            return None
        candidate = text[start:end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


_CLIENT: LLMClient | None = None


def get_llm() -> LLMClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = LLMClient()
    return _CLIENT


def set_llm(client: LLMClient) -> None:
    global _CLIENT
    _CLIENT = client
