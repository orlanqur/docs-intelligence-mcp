"""LanceDB vector store for document chunks."""
from __future__ import annotations

from pathlib import Path

import lancedb
import pyarrow as pa


CHUNK_SCHEMA = pa.schema([
    pa.field("id", pa.string()),
    pa.field("file_id", pa.int64()),
    pa.field("rel_path", pa.string()),
    pa.field("chunk_idx", pa.int32()),
    pa.field("text", pa.string()),
    pa.field("vector", pa.list_(pa.float32())),
])


class VectorStore:
    def __init__(self, db_path: Path, dim: int = 1536):
        self.dim = dim
        self.db = lancedb.connect(str(db_path))
        if "chunks" in self.db.table_names():
            self.table = self.db.open_table("chunks")
        else:
            # LanceDB requires fixed-size list for vectors; override here.
            schema = pa.schema([
                pa.field("id", pa.string()),
                pa.field("file_id", pa.int64()),
                pa.field("rel_path", pa.string()),
                pa.field("chunk_idx", pa.int32()),
                pa.field("text", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), dim)),
            ])
            self.table = self.db.create_table("chunks", schema=schema)

    def delete_file(self, file_id: int) -> None:
        try:
            self.table.delete(f"file_id = {file_id}")
        except Exception:
            pass

    def add_chunks(
        self,
        file_id: int,
        rel_path: str,
        chunks: list[str],
        vectors: list[list[float]],
    ) -> None:
        rows = []
        for i, (text, vec) in enumerate(zip(chunks, vectors)):
            rows.append({
                "id": f"{file_id}:{i}",
                "file_id": file_id,
                "rel_path": rel_path,
                "chunk_idx": i,
                "text": text,
                "vector": vec,
            })
        if rows:
            self.table.add(rows)

    def search(self, query_vec: list[float], k: int = 10) -> list[dict]:
        results = (
            self.table.search(query_vec)
            .limit(k)
            .to_list()
        )
        return results

    def count(self) -> int:
        return self.table.count_rows()
