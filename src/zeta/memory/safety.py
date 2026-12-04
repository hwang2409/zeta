"""Shared secret detection and redaction for persisted project evidence."""

from __future__ import annotations

import re

_KEY_PREFIX = r"\b(?:\w*_|)(?:password|passwd|api[_ -]?key|access[_ -]?token|secret)\s*[:=]\s*"
# Token patterns cannot hide a match of their own kind inside one match, so a
# plain scan finds all of them. Key matches can overlap, so find their
# prefixes separately from their values.
_TOKEN_PATTERNS = (
    re.compile(
        r"-----BEGIN (?P<label>(?:RSA |EC |OPENSSH )?PRIVATE KEY)-----"
        r".*?-----END (?P=label)-----",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    # Limit the prose exception to three short words and 40 characters total.
    re.compile(
        r"\b(?!(?-i:sk-learn-(?=[a-z-]{1,31}(?![\w-]))"
        r"[a-z]{1,12}-[a-z]{1,12}-[a-z]{1,12})(?![\w-]))"
        r"(?:sk[-_]|ghp_|github_pat_)[A-Za-z0-9_-]{16,}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:xox[abcprs]-|xapp-|xoxe(?:\.xox[bp])?-)[A-Za-z0-9-]{16,}"),
    # JWT: base64url header (`{"` encodes to `eyJ`), payload, and signature.
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{16,}"),
    # Only the token after `Bearer ` is masked, so the auth scheme stays readable.
    # shortcut: exactly one whitespace after Bearer, widen if multi-space headers show up.
    re.compile(r"(?<=\bBearer\s)[A-Za-z0-9._~+/-]{16,}=*", re.IGNORECASE),
)
_SECRET_PATTERNS = (*_TOKEN_PATTERNS, re.compile(_KEY_PREFIX + r"\S+", re.IGNORECASE))
_DEFAULT_TOKEN_PATTERNS = _TOKEN_PATTERNS
_DEFAULT_SECRET_PATTERNS = _SECRET_PATTERNS
_SECRET_SUBSTRINGS = (
    "-----begin ",
    "akia",
    "sk-",
    "sk_",
    "ghp_",
    "github_pat_",
    "xox",
    "xapp-",
    "eyj",
    "bearer",
    "password",
    "passwd",
    "api",
    "access",
    "secret",
)
_KEY_START = re.compile(_KEY_PREFIX + r"(?=\S)", re.IGNORECASE)
_RUN = re.compile(r"\S+")

REDACTED_SECRET = "[secret omitted]"


def _may_contain_default_secret(value: str) -> bool:
    lower = value.lower()
    return any(token in lower for token in _SECRET_SUBSTRINGS)


def contains_secret(value: str) -> bool:
    """Return whether text matches a shared secret pattern."""

    if _SECRET_PATTERNS is _DEFAULT_SECRET_PATTERNS and not _may_contain_default_secret(value):
        return False
    return any(pattern.search(value) for pattern in _SECRET_PATTERNS)


def _quoted_end(value: str, start: int) -> int:
    quote = value[start]
    cursor = start + 1
    while cursor < len(value):
        char = value[cursor]
        if char == quote:
            return cursor + 1
        cursor += 2 if char == "\\" else 1
    return len(value)


def _secret_spans(value: str) -> list[tuple[int, int]]:
    spans = [
        match.span() for pattern in _TOKEN_PATTERNS for match in pattern.finditer(value)
    ]
    run_end = quoted_end = 0
    for match in _KEY_START.finditer(value):
        if match.start() < quoted_end:  # never rescan assignments inside a quoted value
            continue
        start = match.end()
        if value[start] in "\"'":
            quoted_end = end = _quoted_end(value, start)
        else:
            if start >= run_end:  # unquoted values in one run share its end
                run_end = _RUN.match(value, start).end()
            end = run_end
        spans.append((match.start(), end))
    return spans


def redact_secrets(value: str) -> str:
    """Replace complete secret-bearing matches while retaining safe context."""

    if _TOKEN_PATTERNS is _DEFAULT_TOKEN_PATTERNS and not _may_contain_default_secret(value):
        return value
    # Match on the original text and merge overlapping spans, so one pattern
    # never matches inside another pattern's marker or leftover fragment.
    spans = _secret_spans(value)
    if not spans:
        return value
    spans.sort()
    merged: list[list[int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    parts: list[str] = []
    cursor = 0
    for start, end in merged:
        parts.append(value[cursor:start])
        parts.append(REDACTED_SECRET)
        cursor = end
    parts.append(value[cursor:])
    return "".join(parts)
