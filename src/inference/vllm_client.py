"""Client for a vLLM server (OpenAI-compatible API) serving the base model + LoRA adapters.

Start the server with `scripts/serve_vllm.sh`; adapter names (`lora`, `qlora`) are the
`model` values, and the base model name serves the un-tuned model.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import requests

from src.config import SYSTEM_PROMPT


@dataclass(frozen=True)
class VllmAnswer:
    text: str
    new_tokens: int
    latency_s: float


def list_models(base_url: str, timeout: float = 3) -> list[str]:
    """Model ids the server exposes (base model and adapters); empty if unreachable."""
    try:
        response = requests.get(f"{base_url.rstrip('/')}/v1/models", timeout=timeout)
        response.raise_for_status()
        return [m["id"] for m in response.json()["data"]]
    except (requests.RequestException, ValueError, KeyError):
        return []


def chat(
    base_url: str,
    model: str,
    message: str,
    max_tokens: int = 256,
    system_prompt: str = SYSTEM_PROMPT,
    timeout: float = 120,
) -> VllmAnswer:
    start = time.perf_counter()
    response = requests.post(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message},
            ],
            "max_tokens": max_tokens,
            "temperature": 0,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    body = response.json()
    return VllmAnswer(
        text=body["choices"][0]["message"]["content"].strip(),
        new_tokens=body["usage"]["completion_tokens"],
        latency_s=time.perf_counter() - start,
    )
