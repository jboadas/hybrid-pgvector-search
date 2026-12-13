from __future__ import annotations

import re

from .embeddings import tokenize

WHITESPACE_RE = re.compile(r"\s+")


def make_snippet(body: str, query: str, max_chars: int = 220) -> str:
    """Return a plain-text window around the first query token in ``body``."""
    clean = WHITESPACE_RE.sub(" ", body).strip()
    if len(clean) <= max_chars:
        return clean

    lowered = clean.lower()
    position = -1
    for token in tokenize(query):
        found = lowered.find(token)
        if found >= 0 and (position < 0 or found < position):
            position = found

    if position < 0:
        snippet = clean[:max_chars].rstrip()
        return snippet + "..."
    start = max(0, position - max_chars // 3)
    end = min(len(clean), start + max_chars)
    snippet = clean[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(clean):
        snippet = snippet + "..."
    return snippet
