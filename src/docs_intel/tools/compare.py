"""compare_documents — what's common, what's unique between two docs."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import index_dir
from ..storage import MetaStore, VectorStore


def compare_documents(root: Path, rel_path_a: str, rel_path_b: str) -> dict:
    data_dir = index_dir(root)
    meta = MetaStore(data_dir / "meta.sqlite3")
    vectors = VectorStore(data_dir / "lancedb")

    try:
        file_a = meta.get_file_by_rel(rel_path_a)
        file_b = meta.get_file_by_rel(rel_path_b)
        if not file_a:
            return {"error": f"not found: {rel_path_a}"}
        if not file_b:
            return {"error": f"not found: {rel_path_b}"}

        # Keywords comparison.
        kw_a = {k["keyword"] for k in meta.file_keywords(file_a["id"], limit=30)}
        kw_b = {k["keyword"] for k in meta.file_keywords(file_b["id"], limit=30)}
        common_kw = sorted(kw_a & kw_b)
        unique_a_kw = sorted(kw_a - kw_b)
        unique_b_kw = sorted(kw_b - kw_a)

        # Entities comparison.
        ent_a = {(e["kind"], e["value"]) for e in meta.file_entities(file_a["id"])}
        ent_b = {(e["kind"], e["value"]) for e in meta.file_entities(file_b["id"])}
        common_ent = sorted(ent_a & ent_b)
        unique_a_ent = sorted(ent_a - ent_b)[:20]
        unique_b_ent = sorted(ent_b - ent_a)[:20]

        # Cosine similarity between averaged vectors.
        df = vectors.table.to_pandas()
        vecs_a = [np.array(v) for v in df[df["file_id"] == file_a["id"]]["vector"].tolist()]
        vecs_b = [np.array(v) for v in df[df["file_id"] == file_b["id"]]["vector"].tolist()]
        similarity = None
        if vecs_a and vecs_b:
            avg_a = np.mean(vecs_a, axis=0)
            avg_b = np.mean(vecs_b, axis=0)
            denom = (np.linalg.norm(avg_a) * np.linalg.norm(avg_b))
            similarity = float(np.dot(avg_a, avg_b) / denom) if denom > 0 else 0.0

        return {
            "a": rel_path_a,
            "b": rel_path_b,
            "semantic_similarity": round(similarity, 4) if similarity is not None else None,
            "common_keywords": common_kw[:30],
            "unique_to_a_keywords": unique_a_kw[:20],
            "unique_to_b_keywords": unique_b_kw[:20],
            "common_entities": [{"kind": k, "value": v} for k, v in common_ent[:30]],
            "unique_to_a_entities": [{"kind": k, "value": v} for k, v in unique_a_ent],
            "unique_to_b_entities": [{"kind": k, "value": v} for k, v in unique_b_ent],
        }
    finally:
        meta.close()
