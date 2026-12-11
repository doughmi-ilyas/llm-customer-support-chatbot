"""Project-wide configuration, loaded from the environment when available."""

from __future__ import annotations

import os
from pathlib import Path

try:  # python-dotenv is optional at runtime
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - trivial fallback
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _path_from_env(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")
MAX_SEQ_LENGTH = int(os.getenv("MAX_SEQ_LENGTH", "512"))
SEED = int(os.getenv("SEED", "42"))

RAW_DATA_PATH = _path_from_env(
    "RAW_DATA_PATH", PROJECT_ROOT / "data" / "raw" / "bitext-customer-support"
)
PROCESSED_DATA_PATH = _path_from_env(
    "PROCESSED_DATA_PATH", PROJECT_ROOT / "data" / "processed" / "bitext_clean.csv"
)
SPLITS_PATH = _path_from_env(
    "SPLITS_PATH", PROJECT_ROOT / "data" / "splits" / "bitext-chat"
)
RESULTS_PATH = _path_from_env("RESULTS_PATH", PROJECT_ROOT / "results")

SYSTEM_PROMPT = (
    "You are a helpful and polite customer support assistant for an e-commerce "
    "company. You help customers with orders, payments, refunds, deliveries and "
    "account management."
)

TEXT_COLUMNS = ("instruction", "response")
REQUIRED_COLUMNS = ("instruction", "response", "category", "intent")
CHAT_COLUMNS = ("instruction", "response", "category", "intent", "flags", "messages")
