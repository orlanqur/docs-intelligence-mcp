"""get_topic_clusters — KMeans clustering over document-level embeddings."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from ..config import index_dir
from ..storage import MetaStore, VectorStore


def get_topic_clusters(root: Path, n_clusters: int = 8) -> dict:
    """Cluster all indexed files into topic groups.

    Each file's vector is the mean of its chunk vectors. KMeans groups them.
    The top TF-IDF keywords of the files in each cluster label it.
    """
    data_dir = index_dir(root)
    meta = MetaStore(data_dir / "meta.sqlite3")
    vectors = VectorStore(data_dir / "lancedb")

    try:
        df = vectors.table.to_pandas()
        if df.empty:
            return {"error": "index is empty"}

        # Average chunks per file_id.
        file_vectors: dict[int, list] = {}
        for _, row in df.iterrows():
            fid = int(row["file_id"])
            file_vectors.setdefault(fid, []).append(np.array(row["vector"]))

        file_ids = list(file_vectors.keys())
        matrix = np.array([np.mean(v, axis=0) for v in file_vectors.values()])

        k = min(n_clusters, max(2, len(file_ids) // 3))
        if len(file_ids) < k:
            return {"error": f"not enough files ({len(file_ids)}) to form {k} clusters"}

        kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
        labels = kmeans.fit_predict(matrix)

        clusters: dict[int, dict] = {}
        for i, file_id in enumerate(file_ids):
            label = int(labels[i])
            if label not in clusters:
                clusters[label] = {"cluster_id": label, "files": [], "keywords": Counter()}

            fi = meta.get_file_by_id(file_id)
            if fi:
                clusters[label]["files"].append({
                    "rel_path": fi["rel_path"],
                    "extension": fi["extension"],
                })
                # Pull the file's top keywords into the cluster counter.
                for kw in meta.file_keywords(file_id, limit=10):
                    clusters[label]["keywords"][kw["keyword"]] += kw["score"]

        # Build cluster summary with top 8 keywords as the label.
        summary = []
        for cid, c in clusters.items():
            top_kws = [kw for kw, _ in c["keywords"].most_common(8)]
            summary.append({
                "cluster_id": cid,
                "size": len(c["files"]),
                "top_keywords": top_kws,
                "files": c["files"][:20],
                "has_more": len(c["files"]) > 20,
            })

        summary.sort(key=lambda x: -x["size"])
        return {
            "total_clusters": len(summary),
            "total_files": len(file_ids),
            "clusters": summary,
        }
    finally:
        meta.close()
