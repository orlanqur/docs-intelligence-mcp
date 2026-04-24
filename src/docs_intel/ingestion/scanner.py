"""Walk a root folder and yield (path, relative_path, size) for files worth indexing."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from ..config import DEFAULT_EXCLUDE_DIRS, MAX_FILE_SIZE_MB, SUPPORTED_EXTENSIONS

MAX_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


def scan(root: Path) -> Iterator[tuple[Path, str, int]]:
    """Yield files under `root` that match SUPPORTED_EXTENSIONS and size limits."""
    root = root.resolve()
    for path in root.rglob("*"):
        if path.is_dir():
            continue

        # Prune excluded directories anywhere in the path.
        rel_parts = path.relative_to(root).parts
        if any(part in DEFAULT_EXCLUDE_DIRS for part in rel_parts):
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size == 0 or size > MAX_BYTES:
            continue

        rel = str(path.relative_to(root))
        yield path, rel, size
