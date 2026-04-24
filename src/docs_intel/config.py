"""Configuration for docs-intelligence-mcp."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Directories and files we never index — mostly code artifacts, VCS, caches,
# and binary formats embeddings cannot help with.
DEFAULT_EXCLUDE_DIRS = {
    "node_modules", ".git", ".venv", "venv", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", "dist", "build",
    ".next", ".nuxt", ".cache", "target", ".gradle", ".idea", ".vscode",
    ".docs-intel", "coverage", ".nyc_output", ".tox", "site-packages",
    ".turbo", ".parcel-cache", "bower_components",
}

# Only these extensions are ingested. Images/videos/binaries are skipped.
SUPPORTED_EXTENSIONS = {
    ".md", ".markdown", ".txt", ".text",
    ".docx", ".xlsx", ".xlsm", ".csv",
    ".pdf", ".html", ".htm",
    ".json", ".yaml", ".yml",
}

# Files larger than this are skipped (embedding cost + noise).
MAX_FILE_SIZE_MB = 10

# Chunking config
CHUNK_SIZE_TOKENS = 800
CHUNK_OVERLAP_TOKENS = 100


@dataclass
class Settings:
    openai_api_key: str
    openai_base_url: str | None
    embedding_model: str
    chat_model: str

    @classmethod
    def load(cls) -> "Settings":
        return cls(
            openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
            openai_base_url=os.environ.get("OPENAI_BASE_URL") or None,
            embedding_model=os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small"),
            chat_model=os.environ.get("CHAT_MODEL", "gpt-4o-mini"),
        )


def index_dir(root: Path) -> Path:
    """Return the .docs-intel/ directory for a given indexed root."""
    d = root / ".docs-intel"
    d.mkdir(parents=True, exist_ok=True)
    return d
