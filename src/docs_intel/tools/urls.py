"""get_url_inventory — all URLs across the corpus, grouped by domain."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ..config import index_dir
from ..storage import MetaStore


def get_url_inventory(root: Path, domain: str | None = None) -> dict:
    data_dir = index_dir(root)
    meta = MetaStore(data_dir / "meta.sqlite3")
    try:
        urls = meta.all_urls()
        if domain:
            urls = [u for u in urls if domain in u["domain"]]

        by_domain: dict[str, list[dict]] = defaultdict(list)
        for u in urls:
            by_domain[u["domain"]].append({
                "url": u["url"],
                "source": u["rel_path"],
            })

        summary = [
            {"domain": d, "count": len(items), "sample": items[:5]}
            for d, items in sorted(by_domain.items(), key=lambda kv: -len(kv[1]))
        ]

        return {
            "total_urls": len(urls),
            "unique_domains": len(by_domain),
            "domains": summary[:50],
        }
    finally:
        meta.close()
