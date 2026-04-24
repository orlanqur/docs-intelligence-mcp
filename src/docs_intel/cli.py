"""CLI — index, stats, search, serve."""
from __future__ import annotations

import json
import os
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from .config import index_dir
from .indexer import index_root
from .storage import MetaStore
from .tools import search_docs as do_search

console = Console()


@click.group()
def main():
    """docs-intelligence-mcp — document intelligence for research/SEO folders."""


@main.command()
@click.argument("root", type=click.Path(exists=True, file_okay=False, resolve_path=True))
@click.option("--force", is_flag=True, help="Re-index files even if unchanged.")
def index(root: str, force: bool):
    """Scan and index a folder."""
    root_path = Path(root)
    index_root(root_path, force=force)


@main.command()
@click.argument("root", type=click.Path(exists=True, file_okay=False, resolve_path=True))
def stats(root: str):
    """Show index stats for a folder."""
    root_path = Path(root)
    data_dir = index_dir(root_path)
    db = data_dir / "meta.sqlite3"
    if not db.exists():
        console.print("[red]No index found.[/red] Run: [bold]docs-intel index[/bold] " + str(root_path))
        return
    meta = MetaStore(db)
    try:
        s = meta.stats()
        console.print(f"[bold]{root_path}[/bold]")
        console.print(f"  files: {s['files']}")
        console.print(f"  chunks: {s['chunks']}")
        console.print(f"  tokens: {s['tokens']:,}")
        console.print()

        table = Table(title="By extension")
        table.add_column("ext")
        table.add_column("count", justify="right")
        for ext, c in s["by_extension"].items():
            table.add_row(ext, str(c))
        console.print(table)
    finally:
        meta.close()


@main.command()
@click.argument("root", type=click.Path(exists=True, file_okay=False, resolve_path=True))
@click.argument("query")
@click.option("-k", default=10, help="Number of results.")
def search(root: str, query: str, k: int):
    """Semantic search over an indexed folder."""
    root_path = Path(root)
    result = do_search(root_path, query, k=k)
    console.print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


@main.command()
@click.argument("roots", nargs=-1, type=click.Path(exists=True, file_okay=False, resolve_path=True))
def serve(roots: tuple[str, ...]):
    """Run the MCP server. Pass one or more root folders."""
    if roots:
        os.environ["DOCS_INTEL_ROOTS"] = ",".join(str(Path(r).resolve()) for r in roots)
    from .server import main as server_main
    server_main()


if __name__ == "__main__":
    main()
