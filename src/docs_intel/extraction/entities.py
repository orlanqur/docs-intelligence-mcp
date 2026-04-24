"""Lightweight entity extraction using regex heuristics.

This is a fast, no-model extractor. For SEO/research docs the most useful
"entities" are: email addresses, domains, money/percent numbers, and
Cyrillic/Latin capitalized names. No spaCy, no LLM calls — keeps indexing fast.
"""
from __future__ import annotations

import re

EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
DOMAIN_RE = re.compile(r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b", re.IGNORECASE)
MONEY_RE = re.compile(r"(?:\$|USD |€|EUR |₽|руб\.?|RUB )\s?\d[\d\s.,]*", re.IGNORECASE)
PERCENT_RE = re.compile(r"\d+(?:[.,]\d+)?\s?%")

# Proper nouns — sequences of 2-4 capitalized words (works for RU and EN).
CAPS_NAME_RE = re.compile(
    r"\b(?:[A-ZА-ЯЁ][a-zа-яё-]+(?:\s+[A-ZА-ЯЁ][a-zа-яё-]+){1,3})\b"
)

# Tech/product terms that often appear in SEO research (to surface as entities).
TECH_TERMS = {
    "google", "yandex", "яндекс", "bing", "seo", "sem", "cpc", "cpm",
    "gsc", "search console", "ahrefs", "semrush", "keys.so", "moab",
    "wordstat", "chatgpt", "claude", "gemini", "perplexity", "llm",
    "schema", "json-ld", "sitemap", "robots.txt", "canonical",
}


def extract_entities(text: str) -> list[tuple[str, str]]:
    """Return list of (kind, value) tuples. Deduplicated within a document."""
    entities: dict[tuple[str, str], None] = {}
    lower_text = text.lower()

    for m in EMAIL_RE.finditer(text):
        entities[("email", m.group(0).lower())] = None

    for m in DOMAIN_RE.finditer(text):
        val = m.group(0).lower()
        # Filter out common file extensions and version strings.
        if val.endswith((".txt", ".md", ".docx", ".xlsx", ".pdf", ".py", ".js", ".ts", ".json", ".yaml", ".yml")):
            continue
        if any(c.isdigit() for c in val.split(".")[0]):
            continue
        entities[("domain", val)] = None

    for m in MONEY_RE.finditer(text):
        entities[("money", m.group(0).strip())] = None

    for m in PERCENT_RE.finditer(text):
        entities[("percent", m.group(0).strip())] = None

    for m in CAPS_NAME_RE.finditer(text):
        val = m.group(0).strip()
        if len(val) > 3:
            entities[("proper_noun", val)] = None

    for term in TECH_TERMS:
        if term in lower_text:
            entities[("tech", term)] = None

    return list(entities.keys())
