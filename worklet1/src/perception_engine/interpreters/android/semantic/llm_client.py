"""Minimal Ollama client; uses only Python standard-library networking."""
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

class LLMClientError(RuntimeError):
    pass

class OllamaClient:
    def __init__(self, base_url="http://localhost:11434", model="qwen3.5:9b",
                 timeout_seconds=120, temperature=0.1, num_ctx=8192, num_predict=None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        # Ollama defaults to 4k tokens below 24 GiB of VRAM and cuts longer prompts without an error.
        self.num_ctx = num_ctx
        self.num_predict = num_predict

    def generate_json(self, messages, schema=None):
        """[schema] makes Ollama return exactly that structure, which small models otherwise miss."""
        options = {"temperature": self.temperature, "num_ctx": self.num_ctx}
        if self.num_predict:
            options["num_predict"] = self.num_predict
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "format": schema or "json", "options": options}
        request = Request(self.base_url + "/api/chat",
                          data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                result = json.loads(response.read().decode())
        except HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:1000]
            raise LLMClientError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError) as exc:
            raise LLMClientError(f"Cannot reach Ollama: {exc}") from exc
        content = result.get("message", {}).get("content")
        try:
            parsed = json.loads(content)
        except (TypeError, json.JSONDecodeError) as exc:
            raise LLMClientError("Ollama did not return a JSON object") from exc
        if not isinstance(parsed, dict):
            raise LLMClientError("Model output must be a JSON object")
        return parsed
