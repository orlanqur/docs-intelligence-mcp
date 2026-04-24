"""SQLite metadata store — files, entities, urls, keywords."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rel_path TEXT UNIQUE NOT NULL,
    abs_path TEXT NOT NULL,
    extension TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime REAL NOT NULL,
    hash TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    chunks INTEGER NOT NULL,
    indexed_at REAL NOT NULL,
    metadata_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_files_rel ON files(rel_path);
CREATE INDEX IF NOT EXISTS idx_files_ext ON files(extension);

CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    value TEXT NOT NULL,
    FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_entities_value ON entities(value);
CREATE INDEX IF NOT EXISTS idx_entities_kind ON entities(kind);
CREATE INDEX IF NOT EXISTS idx_entities_file ON entities(file_id);

CREATE TABLE IF NOT EXISTS urls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER NOT NULL,
    url TEXT NOT NULL,
    domain TEXT NOT NULL,
    FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_urls_domain ON urls(domain);
CREATE INDEX IF NOT EXISTS idx_urls_file ON urls(file_id);

CREATE TABLE IF NOT EXISTS keywords (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER NOT NULL,
    keyword TEXT NOT NULL,
    score REAL NOT NULL,
    FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_keywords_kw ON keywords(keyword);
CREATE INDEX IF NOT EXISTS idx_keywords_file ON keywords(file_id);
"""


class MetaStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    @contextmanager
    def tx(self):
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def close(self):
        self.conn.close()

    # --- files ---------------------------------------------------------

    def upsert_file(
        self,
        rel_path: str,
        abs_path: str,
        extension: str,
        size: int,
        mtime: float,
        file_hash: str,
        token_count: int,
        chunks: int,
        indexed_at: float,
        metadata: dict | None = None,
    ) -> int:
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        cur = self.conn.execute(
            """
            INSERT INTO files (rel_path, abs_path, extension, size, mtime, hash, token_count, chunks, indexed_at, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(rel_path) DO UPDATE SET
                abs_path=excluded.abs_path,
                extension=excluded.extension,
                size=excluded.size,
                mtime=excluded.mtime,
                hash=excluded.hash,
                token_count=excluded.token_count,
                chunks=excluded.chunks,
                indexed_at=excluded.indexed_at,
                metadata_json=excluded.metadata_json
            """,
            (rel_path, abs_path, extension, size, mtime, file_hash, token_count, chunks, indexed_at, meta_json),
        )
        self.conn.commit()
        row = self.conn.execute("SELECT id FROM files WHERE rel_path = ?", (rel_path,)).fetchone()
        return int(row["id"])

    def get_file_by_rel(self, rel_path: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM files WHERE rel_path = ?", (rel_path,)).fetchone()
        return dict(row) if row else None

    def get_file_by_id(self, file_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM files WHERE id = ?", (file_id,)).fetchone()
        return dict(row) if row else None

    def all_files(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM files ORDER BY rel_path").fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        n_files = self.conn.execute("SELECT COUNT(*) AS c FROM files").fetchone()["c"]
        n_chunks = self.conn.execute("SELECT COALESCE(SUM(chunks),0) AS c FROM files").fetchone()["c"]
        n_tokens = self.conn.execute("SELECT COALESCE(SUM(token_count),0) AS c FROM files").fetchone()["c"]
        by_ext = self.conn.execute(
            "SELECT extension, COUNT(*) AS c FROM files GROUP BY extension ORDER BY c DESC"
        ).fetchall()
        return {
            "files": n_files,
            "chunks": n_chunks,
            "tokens": n_tokens,
            "by_extension": {r["extension"]: r["c"] for r in by_ext},
        }

    # --- entities/urls/keywords ---------------------------------------

    def clear_file_extras(self, file_id: int) -> None:
        self.conn.execute("DELETE FROM entities WHERE file_id = ?", (file_id,))
        self.conn.execute("DELETE FROM urls WHERE file_id = ?", (file_id,))
        self.conn.execute("DELETE FROM keywords WHERE file_id = ?", (file_id,))

    def add_entity(self, file_id: int, kind: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO entities (file_id, kind, value) VALUES (?, ?, ?)",
            (file_id, kind, value),
        )

    def add_url(self, file_id: int, url: str, domain: str) -> None:
        self.conn.execute(
            "INSERT INTO urls (file_id, url, domain) VALUES (?, ?, ?)",
            (file_id, url, domain),
        )

    def add_keyword(self, file_id: int, keyword: str, score: float) -> None:
        self.conn.execute(
            "INSERT INTO keywords (file_id, keyword, score) VALUES (?, ?, ?)",
            (file_id, keyword, score),
        )

    def find_by_entity(self, value: str, kind: str | None = None) -> list[dict]:
        if kind:
            q = """SELECT f.*, e.kind, e.value FROM files f
                   JOIN entities e ON f.id = e.file_id
                   WHERE e.value LIKE ? AND e.kind = ?"""
            rows = self.conn.execute(q, (f"%{value}%", kind)).fetchall()
        else:
            q = """SELECT f.*, e.kind, e.value FROM files f
                   JOIN entities e ON f.id = e.file_id
                   WHERE e.value LIKE ?"""
            rows = self.conn.execute(q, (f"%{value}%",)).fetchall()
        return [dict(r) for r in rows]

    def all_urls(self) -> list[dict]:
        rows = self.conn.execute(
            """SELECT u.url, u.domain, f.rel_path FROM urls u
               JOIN files f ON u.file_id = f.id
               ORDER BY u.domain"""
        ).fetchall()
        return [dict(r) for r in rows]

    def file_keywords(self, file_id: int, limit: int = 20) -> list[dict]:
        rows = self.conn.execute(
            "SELECT keyword, score FROM keywords WHERE file_id = ? ORDER BY score DESC LIMIT ?",
            (file_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def file_entities(self, file_id: int) -> list[dict]:
        rows = self.conn.execute(
            "SELECT kind, value FROM entities WHERE file_id = ?",
            (file_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def file_urls(self, file_id: int) -> list[dict]:
        rows = self.conn.execute(
            "SELECT url, domain FROM urls WHERE file_id = ?",
            (file_id,),
        ).fetchall()
        return [dict(r) for r in rows]
