"""MCP tools — the public API exposed to Claude Code."""
from .compare import compare_documents
from .entities import find_by_entity
from .keywords import extract_doc_keywords
from .related import find_related
from .search import search_docs
from .topics import get_topic_clusters
from .urls import get_url_inventory

__all__ = [
    "search_docs",
    "find_related",
    "extract_doc_keywords",
    "find_by_entity",
    "get_url_inventory",
    "get_topic_clusters",
    "compare_documents",
]
