"""find_related — given a document, find semantically similar ones."""
from __future__ import annotations

from pathlib import Path

from ..config import index_dir
from ..storage import MetaStore, VectorStore


def find_related(root: Path, rel_path: str, k: int = 10) -> dict:
    """Find documents related to a given one.

    Uses the average of the source doc's chunk vectors as a query. LanceDB
    searches for the closest other chunks; we then aggregate back to files
    and score by number of hit chunks.
    """
    data_dir = index_dir(root)
    meta = MetaStore(data_dir / "meta.sqlite3")
    vectors = VectorStore(data_dir / "lancedb")

    try:
        file_info = meta.get_file_by_rel(rel_path)
        if not file_info:
            return {"error": f"file not found in index: {rel_path}"}

        file_id = file_info["id"]

        # Pull all chunks for the source file to compute the average vector.
        # LanceDB doesn't expose a clean "get by filter" for vectors, so we
        # search with a zero-ish vector and filter. Instead we fetch via
        # to_pandas with a predicate.
        import numpy as np
        df = vectors.table.to_pandas()
        src = df[df["file_id"] == file_id]
        if src.empty:
            return {"error": f"no vectors found for: {rel_path}"}

        src_vecs = np.array([np.array(v) for v in src["vector"].tolist()])
        avg_vec = src_vecs.mean(axis=0).tolist()

        # Search and filter out the source file.
        hits = vectors.search(avg_vec, k=k * 5)

        # Aggregate by file_id.
        file_scores: dict[int, dict] = {}
        for hit in hits:
            hit_file_id = hit.get("file_id")
            if hit_file_id == file_id:
                continue
            dist = float(hit.get("_distance", 1))
            if hit_file_id not in file_scores:
                file_scores[hit_file_id] = {
                    "file_id": hit_file_id,
                    "rel_path": hit.get("rel_path"),
                    "hits": 0,
                    "min_distance": dist,
                }
            file_scores[hit_file_id]["hits"] += 1
            file_scores[hit_file_id]["min_distance"] = min(
                file_scores[hit_file_id]["min_distance"], dist
            )

        # Sort by min distance (ascending) and take top k.
        sorted_results = sorted(
            file_scores.values(), key=lambda x: x["min_distance"]
        )[:k]

        enriched = []
        for r in sorted_results:
            fi = meta.get_file_by_id(r["file_id"])
            if fi:
                enriched.append({
                    "rel_path": r["rel_path"],
                    "extension": fi["extension"],
                    "tokens": fi["token_count"],
                    "hits": r["hits"],
                    "min_distance": round(r["min_distance"], 4),
                })

        return {
            "source": rel_path,
            "total": len(enriched),
            "results": enriched,
        }
    finally:
        meta.close()
