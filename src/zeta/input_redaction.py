"""Remove pasted OAuth callbacks from ordinary input, not login submissions."""

from __future__ import annotations

import re
from urllib.parse import unquote

OAUTH_CALLBACK_REDACTION = "[OAuth callback redacted]"

# Match the whole URL token so state, duplicate parameters and alternate
# percent encodings do not survive. Do not treat arbitrary `code=` text as OAuth.
_URL = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)
_LOOPBACK = re.compile(r"(?:localhost\.?|127(?:\.\d{1,3}){3}|\[::1\])(?::\d+)?\Z", re.IGNORECASE)
_CALLBACK_PATH = re.compile(r"(?:^|/)(?:[\w.-]+[-_])?callback(?:/|$)", re.IGNORECASE)
_CODE = re.compile(r"(?:^|[?&#;])(?:amp;)?code=", re.IGNORECASE)


def redact_oauth_callbacks(text: str) -> str:
    """Replace code-bearing callback URLs without retaining any part of the URL."""
    def replace(match: re.Match[str]) -> str:
        url = match[0]
        target = url.split("://", 1)[1]
        head = re.split(r"[?#]", target, maxsplit=1)[0]
        host, _, path = head.partition("/")
        if not (_LOOPBACK.fullmatch(host) or _CALLBACK_PATH.search(unquote(path))):
            return url
        # Decode only to detect the key. The original match is what is removed.
        if not _CODE.search(unquote(target[len(head):])):
            return url
        return OAUTH_CALLBACK_REDACTION

    return _URL.sub(replace, text)
