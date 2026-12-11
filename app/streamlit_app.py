from __future__ import annotations

import os

import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("API_URL", "http://localhost:8000")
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
        base_url = st.text_input("API URL", DEFAULT_API_URL).rstrip("/")
        max_new_tokens = st.slider("Max new tokens", 32, 512, 256, step=32)
        if api_health(base_url):
            st.success("API ready, model loaded")
        else:
            st.error("API unreachable or model not loaded")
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
                result = ask(base_url, prompt, max_new_tokens)
            meta = f"{result['new_tokens']} tokens in {result['latency_s']:.1f}s"
            st.markdown(result["answer"])
            st.caption(meta)
            history.append({"role": "assistant", "content": result["answer"], "meta": meta})
        except requests.RequestException as error:
            st.error(f"Request failed: {error}")


if __name__ == "__main__":
    main()
