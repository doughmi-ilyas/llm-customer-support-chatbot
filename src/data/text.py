"""Text normalization helpers shared by the data pipeline."""

from __future__ import annotations

import re
import unicodedata

PLACEHOLDER_RE = re.compile(r"\{\{[^}]+\}\}")
_MULTIPLE_SPACES_RE = re.compile(r"[ \t]+")
_MULTIPLE_NEWLINES_RE = re.compile(r"\n{3,}")


def normalize_text(text: object) -> str:
    """Normalize unicode, curly quotes and whitespace in a single string."""
    normalized = unicodedata.normalize("NFKC", str(text))
    normalized = normalized.replace("\u2019", "'").replace("\u2018", "'")
    normalized = normalized.replace("\u201c", '"').replace("\u201d", '"')
    normalized = _MULTIPLE_SPACES_RE.sub(" ", normalized)
    normalized = _MULTIPLE_NEWLINES_RE.sub("\n\n", normalized)
    return normalized.strip()


def has_placeholder(text: str) -> bool:
    """Return True if the text contains a ``{{placeholder}}`` token."""
    return bool(PLACEHOLDER_RE.search(text))


def word_count(text: str) -> int:
    """Count whitespace-separated words in a string."""
    return len(text.split())
