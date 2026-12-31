"""Remove pasted OAuth callbacks from ordinary input, not login submissions."""

from __future__ import annotations

import re
from urllib.parse import unquote

OAUTH_CALLBACK_REDACTION = "[OAuth callback redacted]"

# Find URLs in prose without treating arbitrary `code=` text as OAuth.
_URL = re.compile(r"https?://([^\s<>\"'`?#]+)([?#][^\s<>\"'`]*)?", re.IGNORECASE)
_SPACE = re.compile(r"\s")
_LOOPBACK = re.compile(r"(?:localhost\.?|127(?:\.\d{1,3}){3}|\[::1\])(?::\d+)?\Z", re.IGNORECASE)
_CALLBACK_PATH = re.compile(r"(?:^|/)(?:[\w.-]+[-_])?callback(?:/|$)", re.IGNORECASE)
_CODE = re.compile(r"(?:^|[?&#;])(?:amp;)?code=", re.IGNORECASE)


def redact_oauth_callbacks(text: str) -> str:
    """Replace code-bearing callback URLs through the end of their token."""
    parts = []
    copied_to = scanned_to = 0
    for match in _URL.finditer(text):
        start = match.start()
        if start < scanned_to:
            continue
        if match[2] is None:
            continue
        host, _, path = match[1].partition("/")
        if not (_LOOPBACK.fullmatch(host) or _CALLBACK_PATH.search(unquote(path))):
            continue

        # Login accepts terminal punctuation as query bytes. Do not try to
        # distinguish a closing prose delimiter from part of the callback.
        space = _SPACE.search(text, match.end())
        scanned_to = end = space.start() if space else len(text)
        # Decode only to detect the key. Remove the original token suffix.
        if _CODE.search(unquote(text[match.start(2):end])):
            parts.extend((text[copied_to:start], OAUTH_CALLBACK_REDACTION))
            copied_to = end

    return "".join(parts) + text[copied_to:] if parts else text
