"""Interval generation helpers for the Qwen base model."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from src.config import MODEL_NAME, SYSTEM_PROMPT


@dataclass(frozen=True)
class GenerationResult:
    """A single model answer with basic latency statistics."""

    text: str
    new_tokens: int
    latency_s: float

    @property
    def tokens_per_second(self) -> float:
        return self.new_tokens / self.latency_s if self.latency_s > 0 else 0.0


def build_prompt(tokenizer, question: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    """Render the chat template with a generation prompt appended."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


class SupportGenerator:
    """Thin wrapper around a causal LM for support-answer generation."""

    def __init__(self, tokenizer, model, system_prompt: str = SYSTEM_PROMPT):
        self.tokenizer = tokenizer
        self.model = model
        self.system_prompt = system_prompt

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = MODEL_NAME,
        device: str | None = None,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> "SupportGenerator":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch_dtype = torch.bfloat16 if device == "cuda" else torch.float32

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map="auto" if device == "cuda" else None,
        )
        model = model.to(device) if device != "cuda" else model
        model.eval()
        return cls(tokenizer, model, system_prompt)

    @torch.inference_mode()
    def generate(
        self,
        question: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = False,
    ) -> GenerationResult:
        prompt = build_prompt(self.tokenizer, question, self.system_prompt)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        kwargs: dict[str, object] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            kwargs.update(temperature=temperature, top_p=top_p)

        start = time.perf_counter()
        output = self.model.generate(**inputs, **kwargs)
        latency_s = time.perf_counter() - start

        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return GenerationResult(text.strip(), len(new_tokens), latency_s)
