"""MCP server exposing the docs-intelligence tools — supports multiple roots."""
from __future__ import annotations

import json
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .config import index_dir
from .storage import MetaStore, VectorStore
from .tools import (
    compare_documents,
    extract_doc_keywords,
    find_by_entity,
    find_related,
    get_topic_clusters,
    get_url_inventory,
    search_docs,
)

# Multiple roots: comma-separated in DOCS_INTEL_ROOTS, or single in DOCS_INTEL_ROOT.
def _parse_roots() -> list[Path]:
    raw = os.environ.get("DOCS_INTEL_ROOTS") or os.environ.get("DOCS_INTEL_ROOT", ".")
    roots = [Path(p.strip()).resolve() for p in raw.split(",") if p.strip()]
    return [r for r in roots if r.is_dir()]

ROOTS = _parse_roots()

mcp = FastMCP("docs-intelligence")


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _find_root_for_path(rel_path: str) -> tuple[Path, str] | None:
    """Resolve a prefixed path like 'projects/finuslugi/seo/file.xlsx' to (root, rel)."""
    for root in ROOTS:
        label = root.name
        if rel_path.startswith(label + "/"):
            actual_rel = rel_path[len(label) + 1:]
            return root, actual_rel
        # Also try direct match without prefix.
        idx_dir = index_dir(root)
        meta_path = idx_dir / "meta.sqlite3"
        if meta_path.exists():
            meta = MetaStore(meta_path)
            try:
                if meta.get_file_by_rel(rel_path):
                    return root, rel_path
            finally:
                meta.close()
    return None


def _multi_search(query: str, k: int = 10) -> dict:
    """Search across all roots, merge and sort by distance."""
    all_results = []
    for root in ROOTS:
        idx = index_dir(root)
        if not (idx / "meta.sqlite3").exists():
            continue
        try:
            result = search_docs(root, query, k=k)
            label = root.name
            for r in result.get("results", []):
                r["root"] = label
                r["rel_path"] = f"{label}/{r['rel_path']}"
                all_results.append(r)
        except Exception:
            continue

    all_results.sort(key=lambda x: x.get("distance", 999))
    return {
        "query": query,
        "total_results": len(all_results[:k]),
        "roots": [str(r) for r in ROOTS],
        "results": all_results[:k],
    }


def _multi_entity(value: str, kind: str | None = None) -> dict:
    """Search entities across all roots."""
    all_results = []
    for root in ROOTS:
        idx = index_dir(root)
        if not (idx / "meta.sqlite3").exists():
            continue
        try:
            result = find_by_entity(root, value, kind=kind)
            label = root.name
            for r in result.get("results", []):
                r["root"] = label
                r["rel_path"] = f"{label}/{r['rel_path']}"
                all_results.append(r)
        except Exception:
            continue
    return {"query": value, "kind": kind, "total": len(all_results), "results": all_results}


def _multi_urls(domain: str | None = None) -> dict:
    """URL inventory across all roots."""
    from collections import defaultdict
    by_domain: dict[str, list] = defaultdict(list)
    total = 0
    for root in ROOTS:
        idx = index_dir(root)
        if not (idx / "meta.sqlite3").exists():
            continue
        try:
            result = get_url_inventory(root, domain=domain)
            for d in result.get("domains", []):
                for s in d.get("sample", []):
                    s["source"] = f"{root.name}/{s['source']}"
                by_domain[d["domain"]].extend(d.get("sample", []))
            total += result.get("total_urls", 0)
        except Exception:
            continue
    summary = [
        {"domain": d, "count": len(items), "sample": items[:5]}
        for d, items in sorted(by_domain.items(), key=lambda kv: -len(kv[1]))
    ]
    return {"total_urls": total, "unique_domains": len(by_domain), "domains": summary[:50]}


def _multi_stats() -> dict:
    """Stats across all roots."""
    combined = {"roots": [], "total_files": 0, "total_chunks": 0, "total_tokens": 0}
    for root in ROOTS:
        idx = index_dir(root)
        meta_path = idx / "meta.sqlite3"
        if not meta_path.exists():
            combined["roots"].append({"root": str(root), "name": root.name, "indexed": False})
            continue
        meta = MetaStore(meta_path)
        try:
            s = meta.stats()
            combined["roots"].append({
                "root": str(root),
                "name": root.name,
                "indexed": True,
                **s,
            })
            combined["total_files"] += s["files"]
            combined["total_chunks"] += s["chunks"]
            combined["total_tokens"] += s["tokens"]
        finally:
            meta.close()
    return combined


# --- MCP Tools ---

@mcp.tool()
def docs_search(query: str, k: int = 10) -> str:
    """Semantic search over all indexed documents across all roots.

    Args:
        query: Natural-language question or topic (RU/EN).
        k: Number of chunks to return (default 10).

    Returns:
        JSON with matched chunks, their source files (prefixed with root name), and distance scores.
    """
    return _json(_multi_search(query, k=k))


@mcp.tool()
def docs_find_related(rel_path: str, k: int = 10) -> str:
    """Find documents semantically similar to a given one.

    Args:
        rel_path: Prefixed path like 'projects/finuslugi/seo/file.xlsx'.
        k: Number of related files to return.

    Returns:
        JSON with related files ranked by similarity.
    """
    resolved = _find_root_for_path(rel_path)
    if not resolved:
        return _json({"error": f"cannot resolve path: {rel_path}"})
    root, actual_rel = resolved
    result = find_related(root, actual_rel, k=k)
    if "results" in result:
        for r in result["results"]:
            r["rel_path"] = f"{root.name}/{r['rel_path']}"
    return _json(result)


@mcp.tool()
def docs_get_keywords(rel_path: str, top_n: int = 20) -> str:
    """Return TF-IDF keywords, entities, and URLs for a document.

    Args:
        rel_path: Prefixed path like 'projects/dzen/strategy.docx'.
        top_n: How many keywords to return.

    Returns:
        JSON with keywords, entities grouped by kind, and URLs.
    """
    resolved = _find_root_for_path(rel_path)
    if not resolved:
        return _json({"error": f"cannot resolve path: {rel_path}"})
    root, actual_rel = resolved
    return _json(extract_doc_keywords(root, actual_rel, top_n=top_n))


@mcp.tool()
def docs_find_by_entity(value: str, kind: str = "") -> str:
    """Find all documents mentioning an entity across all roots.

    Args:
        value: Entity to search (e.g. 'finuslugi.ru', 'Ahrefs', 'ОСАГО').
        kind: Optional filter: domain, email, money, percent, proper_noun, tech.

    Returns:
        JSON with matched files from all roots.
    """
    return _json(_multi_entity(value, kind=kind or None))


@mcp.tool()
def docs_url_inventory(domain: str = "") -> str:
    """List all URLs across all roots, grouped by domain.

    Args:
        domain: Optional domain filter substring.

    Returns:
        JSON with domains sorted by URL count.
    """
    return _json(_multi_urls(domain=domain or None))


@mcp.tool()
def docs_topic_clusters(root_name: str = "", n_clusters: int = 8) -> str:
    """Cluster documents into topic groups via KMeans.

    Args:
        root_name: Name of root folder to cluster (e.g. 'projects'). Empty = first root.
        n_clusters: Number of clusters (default 8).

    Returns:
        JSON with cluster labels (top keywords), sizes, and member files.
    """
    target = ROOTS[0]
    if root_name:
        for r in ROOTS:
            if r.name == root_name:
                target = r
                break
    return _json(get_topic_clusters(target, n_clusters=n_clusters))


@mcp.tool()
def docs_compare(rel_path_a: str, rel_path_b: str) -> str:
    """Compare two documents: semantic similarity, shared keywords, shared entities.

    Both paths must be from the same root.

    Args:
        rel_path_a: First document (prefixed, e.g. 'projects/dzen/a.docx').
        rel_path_b: Second document (prefixed).

    Returns:
        JSON with similarity score, common and unique keywords/entities.
    """
    ra = _find_root_for_path(rel_path_a)
    rb = _find_root_for_path(rel_path_b)
    if not ra:
        return _json({"error": f"cannot resolve: {rel_path_a}"})
    if not rb:
        return _json({"error": f"cannot resolve: {rel_path_b}"})
    if ra[0] != rb[0]:
        return _json({"error": "both docs must be from the same root for comparison"})
    return _json(compare_documents(ra[0], ra[1], rb[1]))


@mcp.tool()
def docs_stats() -> str:
    """Return stats about all indexed roots: file counts, chunks, tokens, extensions.

    Returns:
        JSON with per-root and combined statistics.
    """
    return _json(_multi_stats())


def main():
    mcp.run()


if __name__ == "__main__":
    main()
