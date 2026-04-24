"""search_docs — semantic search over all indexed chunks."""
from __future__ import annotations

from pathlib import Path

from ..config import Settings, index_dir
from ..embeddings import create_embedder
from ..storage import MetaStore, VectorStore


def search_docs(root: Path, query: str, k: int = 10) -> dict:
    """Semantic search. Returns top-k chunks with their source files."""
    data_dir = index_dir(root)
    settings = Settings.load()
    embedder = create_embedder(settings)
    vectors = VectorStore(data_dir / "lancedb")
    meta = MetaStore(data_dir / "meta.sqlite3")

    try:
        query_vec = embedder.embed([query])[0]
        hits = vectors.search(query_vec, k=k)

        results = []
        seen_files = set()
        for hit in hits:
            file_id = hit.get("file_id")
            file_info = meta.get_file_by_id(file_id) if file_id else None
            if not file_info:
                continue
            results.append({
                "rel_path": hit.get("rel_path"),
                "chunk_idx": hit.get("chunk_idx"),
                "excerpt": (hit.get("text") or "")[:400],
                "distance": float(hit.get("_distance", 0)),
                "extension": file_info["extension"],
                "tokens": file_info["token_count"],
            })
            seen_files.add(file_id)

        return {
            "query": query,
            "total_results": len(results),
            "unique_files": len(seen_files),
            "results": results,
        }
    finally:
        meta.close()
