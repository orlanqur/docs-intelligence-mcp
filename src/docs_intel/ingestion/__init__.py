"""Document ingestion — parsers for various file formats."""
from __future__ import annotations

from pathlib import Path

from .parsers import (
    parse_csv,
    parse_docx,
    parse_html,
    parse_json,
    parse_markdown,
    parse_pdf,
    parse_text,
    parse_xlsx,
    parse_yaml,
)


def parse_file(path: Path) -> str | None:
    """Dispatch a file to the right parser. Returns plain text or None on failure."""
    ext = path.suffix.lower()
    try:
        if ext in (".md", ".markdown"):
            return parse_markdown(path)
        if ext in (".txt", ".text"):
            return parse_text(path)
        if ext == ".docx":
            return parse_docx(path)
        if ext in (".xlsx", ".xlsm"):
            return parse_xlsx(path)
        if ext == ".csv":
            return parse_csv(path)
        if ext == ".pdf":
            return parse_pdf(path)
        if ext in (".html", ".htm"):
            return parse_html(path)
        if ext == ".json":
            return parse_json(path)
        if ext in (".yaml", ".yml"):
            return parse_yaml(path)
    except Exception as e:
        # Log and skip; one broken file should not abort indexing.
        print(f"[parse error] {path}: {e}")
    return None


__all__ = ["parse_file"]
