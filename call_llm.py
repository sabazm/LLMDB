import os
import time
import json
import requests
from typing import Optional


class LLMError(RuntimeError):
    pass


def _http_post(url: str, headers: dict, payload: dict, timeout_s: int = 180) -> dict:
    r = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
    if r.status_code >= 400:
        raise LLMError(f"HTTP {r.status_code}: {r.text[:2000]}")
    return r.json()


def call_llm(prompt: str) -> str:
    """
    Env vars:
      LLM_BACKEND = "ollama" | "gemini"   (default: ollama)

    Ollama:
      OLLAMA_BASE_URL = "http://localhost:11434" (default)
      OLLAMA_MODEL    = e.g. "llama3.1:8b" or whatever you've pulled
      OLLAMA_TEMPERATURE = "0.2" (default)
      OLLAMA_NUM_CTX      = "8192" (optional)
      OLLAMA_NUM_PREDICT  = "4096" (optional)

    Gemini:
      GEMINI_API_KEY  = your key
      GEMINI_MODEL    = e.g. "gemini-2.5-flash" (default)
      GEMINI_TEMPERATURE = "0.2" (default)
      GEMINI_MAX_OUTPUT_TOKENS = "4096" (default)
    """
    backend = os.getenv("LLM_BACKEND", "ollama").strip().lower()

    if backend == "ollama":
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        temperature = float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))
        num_ctx = os.getenv("OLLAMA_NUM_CTX")
        num_predict = os.getenv("OLLAMA_NUM_PREDICT")

        url = f"{base}/api/generate"  # Ollama generate endpoint :contentReference[oaicite:2]{index=2}
        options = {"temperature": temperature}
        if num_ctx:
            options["num_ctx"] = int(num_ctx)
        if num_predict:
            options["num_predict"] = int(num_predict)

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": options,
        }
        data = _http_post(url, headers={"Content-Type": "application/json"}, payload=payload)
        # Ollama returns {"response": "...", ...}
        text = data.get("response", "")
        if not text.strip():
            raise LLMError(f"Ollama empty response. Raw: {json.dumps(data)[:1000]}")
        return text

    if backend == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set.")
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        temperature = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))
        max_out = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "4096"))

        # Gemini generateContent endpoint :contentReference[oaicite:3]{index=3}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_out,
            },
        }
        data = _http_post(url, headers={"Content-Type": "application/json"}, payload=payload)

        # Response shape: candidates[0].content.parts[*].text
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts)
        except Exception:
            raise LLMError(f"Unexpected Gemini response: {json.dumps(data)[:1500]}")

        if not text.strip():
            raise LLMError(f"Gemini empty response. Raw: {json.dumps(data)[:1000]}")
        return text

    raise LLMError(f"Unknown LLM_BACKEND={backend!r} (use 'ollama' or 'gemini').")