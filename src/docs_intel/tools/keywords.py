"""extract_doc_keywords — list the stored TF-IDF keywords for a doc."""
from __future__ import annotations

from pathlib import Path

from ..config import index_dir
from ..storage import MetaStore


def extract_doc_keywords(root: Path, rel_path: str, top_n: int = 20) -> dict:
    data_dir = index_dir(root)
    meta = MetaStore(data_dir / "meta.sqlite3")
    try:
        file_info = meta.get_file_by_rel(rel_path)
        if not file_info:
            return {"error": f"file not found in index: {rel_path}"}

        keywords = meta.file_keywords(file_info["id"], limit=top_n)
        entities = meta.file_entities(file_info["id"])
        urls = meta.file_urls(file_info["id"])

        # Group entities by kind for a cleaner response.
        ent_by_kind: dict[str, list[str]] = {}
        for e in entities:
            ent_by_kind.setdefault(e["kind"], []).append(e["value"])

        return {
            "rel_path": rel_path,
            "tokens": file_info["token_count"],
            "keywords": keywords,
            "entities": ent_by_kind,
            "urls": urls[:50],
            "total_urls": len(urls),
        }
    finally:
        meta.close()
