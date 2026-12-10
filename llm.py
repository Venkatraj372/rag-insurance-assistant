"""LLM backends.

  ollama      a local model on your own GPU (default: qwen2.5:3b, ~2 GB, fits a 4 GB RTX 3050). Free, private, offline.
  openai      any OpenAI-compatible API (OpenAI, Groq, Together, LM Studio, vLLM ...): set --base-url and an API key env var.
  extractive  no LLM at all: copies the first sentences of the top source. A baseline, and what the tests use.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


def _post_json(url, payload, headers=None, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise LLMError(f"Could not reach {url}: {e}") from e


class OllamaLLM:
    def __init__(self, model="qwen2.5:3b", host="http://localhost:11434", temperature=0.0, max_tokens=300,
                 num_ctx=4096):
        self.model, self.host = model, host.rstrip("/")
        self.options = {"temperature": temperature, "num_predict": max_tokens, "num_ctx": num_ctx, "seed": 0}
        self.name = f"ollama:{model}"

    def check(self):
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=5) as r:
                tags = json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            raise LLMError("Ollama is not running. Install it from https://ollama.com, then run "
                           f"`ollama pull {self.model}`.") from e
        names = {m["name"] for m in tags.get("models", [])}
        if self.model not in names and f"{self.model}:latest" not in names:
            raise LLMError(f"Model {self.model} not found in Ollama. Run: ollama pull {self.model}")

    def chat(self, system, user):
        t0 = time.time()
        out = _post_json(f"{self.host}/api/chat", {
            "model": self.model, "stream": False, "options": self.options,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        return out["message"]["content"].strip(), {
            "seconds": round(time.time() - t0, 2),
            "prompt_tokens": out.get("prompt_eval_count"), "output_tokens": out.get("eval_count")}


class OpenAICompatibleLLM:
    def __init__(self, model, base_url="https://api.openai.com/v1", api_key_env="OPENAI_API_KEY",
                 temperature=0.0, max_tokens=300):
        key = os.environ.get(api_key_env)
        if not key:
            raise LLMError(f"Set the {api_key_env} environment variable.")
        self.model, self.url = model, base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {key}"}
        self.temperature, self.max_tokens = temperature, max_tokens
        self.name = f"api:{model}"

    def check(self):
        pass

    def chat(self, system, user):
        t0 = time.time()
        out = _post_json(self.url, {"model": self.model, "temperature": self.temperature,
                                    "max_tokens": self.max_tokens,
                                    "messages": [{"role": "system", "content": system},
                                                 {"role": "user", "content": user}]}, self.headers)
        u = out.get("usage", {})
        return out["choices"][0]["message"]["content"].strip(), {
            "seconds": round(time.time() - t0, 2),
            "prompt_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")}


class ExtractiveLLM:
    """Not a language model: returns the first two sentences of source [1] with a citation.
    With no sources it refuses. Useful as a no-LLM baseline and for tests."""
    name = "extractive (no LLM)"

    def check(self):
        pass

    def chat(self, system, user):
        m = re.search(r"\[1\]\s*(.+?)(?:\n\[2\]|\n\nQuestion:)", user, re.S)
        if not m:
            return "I don't know based on the provided sources.", {"seconds": 0.0}
        sents = re.split(r"(?<=[.!?])\s+", m.group(1).strip())
        return " ".join(sents[:2]) + " [1]", {"seconds": 0.0}


def make_llm(backend="ollama", model=None, **kw):
    if backend == "ollama":
        return OllamaLLM(model or "qwen2.5:3b", **kw)
    if backend == "openai":
        return OpenAICompatibleLLM(model or "gpt-4o-mini", **kw)
    if backend == "extractive":
        return ExtractiveLLM()
    raise ValueError(f"unknown backend {backend}")
