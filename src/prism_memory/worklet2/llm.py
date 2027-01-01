"""Optional small local model (for example qwen2.5:3b in Ollama or llama.cpp). Loopback only: nothing leaves the device."""
from __future__ import annotations
import json
import os
from urllib.parse import urlsplit
import httpx


class LocalModel:
    def __init__(self, url, name, timeout=8.0):
        parts = urlsplit(url)
        if parts.scheme != "http" or parts.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("Worklet 2 only talks to a model on this device")
        self.url, self.name, self.timeout = url.rstrip("/"), name, timeout

    @classmethod
    def from_env(cls):
        """PRISM_W2_MODEL=qwen2.5:3b-instruct switches it on; without it the rules run alone."""
        name = os.getenv("PRISM_W2_MODEL")
        return cls(os.getenv("PRISM_W2_MODEL_URL", "http://127.0.0.1:11434/v1"), name) if name else None

    def generate(self, system, user):
        try:
            r = httpx.post(self.url + "/chat/completions", timeout=self.timeout, trust_env=False, json={
                "model": self.name, "temperature": 0, "max_tokens": 500, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status()
            return json.loads(r.json()["choices"][0]["message"]["content"])
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as e:
            raise RuntimeError("local model failed") from e
