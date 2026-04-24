"""Token-aware chunking using tiktoken."""
from __future__ import annotations

import tiktoken

from ..config import CHUNK_OVERLAP_TOKENS, CHUNK_SIZE_TOKENS

_ENCODER = tiktoken.get_encoding("cl100k_base")


def chunk_text(text: str, size: int = CHUNK_SIZE_TOKENS, overlap: int = CHUNK_OVERLAP_TOKENS) -> list[str]:
    """Split text into overlapping token windows."""
    if not text.strip():
        return []

    tokens = _ENCODER.encode(text)
    if len(tokens) <= size:
        return [text]

    chunks: list[str] = []
    start = 0
    step = max(1, size - overlap)
    while start < len(tokens):
        window = tokens[start:start + size]
        if not window:
            break
        chunks.append(_ENCODER.decode(window))
        if start + size >= len(tokens):
            break
        start += step
    return chunks


def count_tokens(text: str) -> int:
    return len(_ENCODER.encode(text))
