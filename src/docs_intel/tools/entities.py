"""find_by_entity — all docs mentioning an entity (domain, brand, term)."""
from __future__ import annotations

from pathlib import Path

from ..config import index_dir
from ..storage import MetaStore


def find_by_entity(root: Path, value: str, kind: str | None = None) -> dict:
    data_dir = index_dir(root)
    meta = MetaStore(data_dir / "meta.sqlite3")
    try:
        rows = meta.find_by_entity(value, kind)
        # Deduplicate: one file may have multiple entity rows.
        by_file: dict[str, dict] = {}
        for r in rows:
            if r["rel_path"] not in by_file:
                by_file[r["rel_path"]] = {
                    "rel_path": r["rel_path"],
                    "extension": r["extension"],
                    "tokens": r["token_count"],
                    "matched_kinds": set(),
                    "matched_values": set(),
                }
            by_file[r["rel_path"]]["matched_kinds"].add(r["kind"])
            by_file[r["rel_path"]]["matched_values"].add(r["value"])

        results = []
        for f in by_file.values():
            f["matched_kinds"] = sorted(f["matched_kinds"])
            f["matched_values"] = sorted(f["matched_values"])[:10]
            results.append(f)

        return {
            "query": value,
            "kind": kind,
            "total": len(results),
            "results": results,
        }
    finally:
        meta.close()
