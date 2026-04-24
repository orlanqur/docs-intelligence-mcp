"""Embedding client — supports OpenAI, OpenRouter, and Ollama."""
from __future__ import annotations

import os
import time

import httpx
from openai import OpenAI

from .config import Settings

EMBED_BATCH_SIZE = 64
MAX_RETRIES = 3


def create_embedder(settings: Settings) -> "EmbeddingClient":
    """Factory: pick the right embedder based on config."""
    provider = os.environ.get("EMBEDDING_PROVIDER", "").lower()

    if provider == "ollama" or (not settings.openai_api_key and not provider):
        return OllamaEmbeddingClient(settings)
    return OpenAIEmbeddingClient(settings)


class EmbeddingClient:
    """Base interface."""
    dim: int = 1536

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class OpenAIEmbeddingClient(EmbeddingClient):
    """Works with OpenAI direct and OpenRouter (both expose /v1/embeddings)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        kwargs = {"api_key": settings.openai_api_key}
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        self.client = OpenAI(**kwargs)
        self.model = settings.embedding_model
        # text-embedding-3-small → 1536; text-embedding-3-large → 3072
        self.dim = 3072 if "large" in self.model else 1536

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[i:i + EMBED_BATCH_SIZE]
            vectors.extend(self._embed_batch(batch))
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        last_err: Exception | None = None
        for attempt in range(MAX_RETRIES):
            try:
                resp = self.client.embeddings.create(model=self.model, input=batch)
                return [item.embedding for item in resp.data]
            except Exception as e:
                last_err = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"embedding failed after {MAX_RETRIES} retries: {last_err}")


class OllamaEmbeddingClient(EmbeddingClient):
    """Ollama local embeddings — free, offline, no API key needed."""

    def __init__(self, settings: Settings):
        self.base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        # nomic-embed-text → 768 dim; mxbai-embed-large → 1024
        self.dim = int(os.environ.get("OLLAMA_EMBED_DIM", "768"))

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for text in texts:
            vectors.append(self._embed_one(text))
        return vectors

    def _embed_one(self, text: str) -> list[float]:
        last_err: Exception | None = None
        for attempt in range(MAX_RETRIES):
            try:
                resp = httpx.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": text},
                    timeout=30.0,
                )
                resp.raise_for_status()
                data = resp.json()
                return data["embeddings"][0]
            except Exception as e:
                last_err = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Ollama embedding failed after {MAX_RETRIES} retries: {last_err}")
