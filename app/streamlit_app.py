"""Streamlit demo UI for the fine-tuned customer support assistant.

Two backends:
  * FastAPI service (`src/api/server.py`, one adapter merged into the model)
  * vLLM server (`scripts/serve_vllm.sh`, base model + LoRA/QLoRA adapters to compare)

Run:
    streamlit run app/streamlit_app.py
Env: API_URL (default http://localhost:8000), VLLM_URL (default http://localhost:8001)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests
import streamlit as st

from src.inference import vllm_client

DEFAULT_API_URL = os.getenv("API_URL", "http://localhost:8000")
DEFAULT_VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8001")
FASTAPI, VLLM = "FastAPI", "vLLM"
EXAMPLES = [
    "How can I get a refund for my order?",
    "Where is my order?",
    "I want to change my shipping address.",
    "How do I cancel my subscription?",
]


def api_health(base_url: str) -> bool:
    try:
        return requests.get(f"{base_url}/health", timeout=3).json().get("model_loaded", False)
    except (requests.RequestException, ValueError):
        return False


def ask(base_url: str, message: str, max_new_tokens: int) -> dict:
    response = requests.post(
        f"{base_url}/chat",
        json={"message": message, "max_new_tokens": max_new_tokens},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def main() -> None:
    st.set_page_config(page_title="Customer Support Chatbot", page_icon="💬")
    st.title("💬 Customer Support Chatbot")
    st.caption("Qwen2.5-1.5B-Instruct fine-tuned with LoRA / QLoRA on the BiTexT dataset")

    with st.sidebar:
        st.header("Settings")
        backend = st.radio("Backend", [FASTAPI, VLLM], horizontal=True)
        model_id = None
        if backend == FASTAPI:
            base_url = st.text_input("API URL", DEFAULT_API_URL).rstrip("/")
            ready = api_health(base_url)
        else:
            base_url = st.text_input("vLLM URL", DEFAULT_VLLM_URL).rstrip("/")
            models = vllm_client.list_models(base_url)
            ready = bool(models)
            if ready:
                model_id = st.selectbox("Model / adapter", models)
        max_new_tokens = st.slider("Max new tokens", 32, 512, 256, step=32)
        if ready:
            st.success("Server ready")
        else:
            st.error("Server unreachable or model not loaded")
        st.header("Try an example")
        example = next((e for e in EXAMPLES if st.button(e)), None)
        if st.button("Clear conversation"):
            st.session_state.history = []

    history: list[dict] = st.session_state.setdefault("history", [])
    for turn in history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("meta"):
                st.caption(turn["meta"])

    prompt = st.chat_input("Ask a customer support question") or example
    if not prompt:
        return

    history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Generating..."):
                if backend == FASTAPI:
                    result = ask(base_url, prompt, max_new_tokens)
                    answer, tokens, latency = result["answer"], result["new_tokens"], result["latency_s"]
                    label = ""
                elif model_id:
                    reply = vllm_client.chat(base_url, model_id, prompt, max_new_tokens)
                    answer, tokens, latency = reply.text, reply.new_tokens, reply.latency_s
                    label = f" ({model_id})"
                else:
                    raise requests.RequestException("no model available on the vLLM server")
            meta = f"{tokens} tokens in {latency:.1f}s{label}"
            st.markdown(answer)
            st.caption(meta)
            history.append({"role": "assistant", "content": answer, "meta": meta})
        except requests.RequestException as error:
            st.error(f"Request failed: {error}")


if __name__ == "__main__":
    main()
