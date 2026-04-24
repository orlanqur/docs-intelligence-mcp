"""Parsers for the supported document formats.

Each parser takes a Path and returns plain text ready for chunking and embedding.
Parsers are intentionally lenient — return best-effort text and let the caller
handle empty results.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import chardet


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    enc = chardet.detect(raw).get("encoding") or "utf-8"
    try:
        return raw.decode(enc, errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def parse_text(path: Path) -> str:
    return _read_text(path)


def parse_markdown(path: Path) -> str:
    # Markdown is already human-readable; we keep it as-is so that headings,
    # links, and code fences are preserved for downstream extraction.
    return _read_text(path)


def parse_docx(path: Path) -> str:
    from docx import Document

    doc = Document(str(path))
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)
    # Tables inside Word docs are frequently where the real data lives.
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def parse_xlsx(path: Path) -> str:
    from openpyxl import load_workbook

    wb = load_workbook(str(path), data_only=True, read_only=True)
    parts: list[str] = []
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        parts.append(f"## Sheet: {sheet_name}")
        for row in ws.iter_rows(values_only=True):
            cells = [str(c) if c is not None else "" for c in row]
            if any(c.strip() for c in cells):
                parts.append(" | ".join(cells))
    wb.close()
    return "\n".join(parts)


def parse_csv(path: Path) -> str:
    text = _read_text(path)
    lines: list[str] = []
    try:
        reader = csv.reader(text.splitlines())
        for row in reader:
            lines.append(" | ".join(row))
    except Exception:
        return text
    return "\n".join(lines)


def parse_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    parts: list[str] = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(parts)


def parse_html(path: Path) -> str:
    from bs4 import BeautifulSoup

    html = _read_text(path)
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


def parse_json(path: Path) -> str:
    text = _read_text(path)
    try:
        data = json.loads(text)
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception:
        return text


def parse_yaml(path: Path) -> str:
    # We keep YAML as raw text — most useful info is human-readable already,
    # and no PyYAML dep needed.
    return _read_text(path)
