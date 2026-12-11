"""Minimal FastAPI service for the fine-tuned support assistant.

Run:
    ADAPTER_PATH=models/qlora/qwen2.5-1.5b-support uvicorn src.api.server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.config import MODEL_NAME
from src.inference.generate import SupportGenerator

_generator: SupportGenerator | None = None


class ChatRequest(BaseModel):
    message: str
    max_new_tokens: int = 256


class ChatResponse(BaseModel):
    answer: str
    new_tokens: int
    latency_s: float


def load_model() -> None:
    global _generator
    _generator = SupportGenerator.from_pretrained(os.getenv("MODEL_NAME", MODEL_NAME))
    adapter = os.getenv("ADAPTER_PATH")
    if adapter:  # local directory or Hugging Face repo id
        from peft import PeftModel

        _generator.model = PeftModel.from_pretrained(_generator.model, adapter).merge_and_unload()
        _generator.model.eval()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield


app = FastAPI(title="Customer Support Chatbot", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _generator is not None}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    if _generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    result = _generator.generate(req.message, max_new_tokens=req.max_new_tokens)
    return ChatResponse(answer=result.text, new_tokens=result.new_tokens, latency_s=result.latency_s)
