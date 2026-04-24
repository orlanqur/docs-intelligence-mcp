"""Indexing pipeline — scan, parse, chunk, embed, store."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from .config import Settings, index_dir
from .embeddings import create_embedder
from .extraction import extract_entities, extract_urls
from .extraction.keywords import extract_keywords_corpus
from .ingestion import parse_file
from .ingestion.chunker import chunk_text, count_tokens
from .ingestion.scanner import scan
from .storage import MetaStore, VectorStore

console = Console()


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:16]


def index_root(root: Path, force: bool = False) -> dict:
    """Index a folder. Returns summary stats.

    If force=False, files with unchanged hash are skipped.
    """
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"not a directory: {root}")

    settings = Settings.load()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set (check .env or environment)")

    data_dir = index_dir(root)
    meta = MetaStore(data_dir / "meta.sqlite3")
    embedder = create_embedder(settings)
    vectors = VectorStore(data_dir / "lancedb", dim=embedder.dim)

    console.print(f"[bold]Indexing[/bold] {root}")
    console.print(f"  data: {data_dir}")
    console.print(f"  model: {settings.embedding_model}")

    # Step 1: scan
    console.print("[dim]Scanning files…[/dim]")
    candidates = list(scan(root))
    console.print(f"  found {len(candidates)} candidate files")

    # For TF-IDF keyword extraction we need all docs at once (corpus-aware).
    corpus: list[tuple[int, str]] = []
    stats = {
        "files_seen": len(candidates),
        "files_indexed": 0,
        "files_skipped_unchanged": 0,
        "files_failed": 0,
        "chunks_added": 0,
        "tokens_embedded": 0,
    }

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Parsing & embedding…", total=len(candidates))

        for path, rel, size in candidates:
            progress.update(task, description=f"[cyan]{rel[:60]}")

            try:
                file_hash = _file_hash(path)
                mtime = path.stat().st_mtime

                existing = meta.get_file_by_rel(rel)
                if existing and not force and existing["hash"] == file_hash:
                    stats["files_skipped_unchanged"] += 1
                    # Still gather text for corpus TF-IDF.
                    text = parse_file(path) or ""
                    if text.strip():
                        corpus.append((existing["id"], text))
                    progress.advance(task)
                    continue

                text = parse_file(path)
                if not text or not text.strip():
                    stats["files_failed"] += 1
                    progress.advance(task)
                    continue

                chunks = chunk_text(text)
                if not chunks:
                    stats["files_failed"] += 1
                    progress.advance(task)
                    continue

                token_count = count_tokens(text)

                # Embed this file's chunks.
                vecs = embedder.embed(chunks)
                stats["tokens_embedded"] += sum(count_tokens(c) for c in chunks)

                file_id = meta.upsert_file(
                    rel_path=rel,
                    abs_path=str(path),
                    extension=path.suffix.lower(),
                    size=size,
                    mtime=mtime,
                    file_hash=file_hash,
                    token_count=token_count,
                    chunks=len(chunks),
                    indexed_at=time.time(),
                )

                # Replace any existing vectors for this file.
                vectors.delete_file(file_id)
                vectors.add_chunks(file_id, rel, chunks, vecs)

                # Clear and re-extract metadata.
                meta.clear_file_extras(file_id)
                for kind, value in extract_entities(text):
                    meta.add_entity(file_id, kind, value)
                for url, domain in extract_urls(text):
                    meta.add_url(file_id, url, domain)

                corpus.append((file_id, text))
                stats["files_indexed"] += 1
                stats["chunks_added"] += len(chunks)
                meta.conn.commit()

            except Exception as e:
                stats["files_failed"] += 1
                console.print(f"[red]failed:[/red] {rel}: {e}")
            finally:
                progress.advance(task)

    # Step 2: corpus-aware keywords (all docs together, TF-IDF).
    if corpus:
        console.print("[dim]Extracting TF-IDF keywords…[/dim]")
        kw_map = extract_keywords_corpus(corpus, top_n=20)
        with meta.tx():
            for file_id, kws in kw_map.items():
                # Clear existing keywords first.
                meta.conn.execute("DELETE FROM keywords WHERE file_id = ?", (file_id,))
                for kw, score in kws:
                    meta.add_keyword(file_id, kw, score)

    meta.close()

    console.print()
    console.print("[bold green]Done.[/bold green]")
    console.print(f"  indexed: {stats['files_indexed']}")
    console.print(f"  skipped (unchanged): {stats['files_skipped_unchanged']}")
    console.print(f"  failed: {stats['files_failed']}")
    console.print(f"  chunks: {stats['chunks_added']}")
    console.print(f"  tokens embedded: {stats['tokens_embedded']:,}")
    est_cost = stats["tokens_embedded"] * 0.00002 / 1000  # $0.02 per 1M for text-embedding-3-small
    console.print(f"  estimated cost: ${est_cost:.4f}")

    return stats
