"""URL extraction and domain normalization."""
from __future__ import annotations

import re
from urllib.parse import urlparse

URL_RE = re.compile(
    r"https?://[^\s\)\]\}\"'<>,]+",
    re.IGNORECASE,
)


def extract_urls(text: str) -> list[tuple[str, str]]:
    """Return list of (url, domain) pairs. Deduplicated."""
    seen: dict[str, str] = {}
    for match in URL_RE.finditer(text):
        url = match.group(0).rstrip(".,;:")
        try:
            host = urlparse(url).netloc.lower()
            if host.startswith("www."):
                host = host[4:]
            if host and url not in seen:
                seen[url] = host
        except Exception:
            continue
    return [(u, d) for u, d in seen.items()]
