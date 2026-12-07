"""Relay address syntax shared by storage and the HTTP client."""

import re

SLUG = re.compile(r"(?=.{1,32}$)[a-z0-9]+(?:-[a-z0-9]+)*")
_PROJECT = re.compile(r"(?!\.{1,2}$)[a-zA-Z0-9_.-]{1,128}")
_NAME = re.compile(r"[a-zA-Z0-9_-]{1,32}")


def valid_address(value: str) -> bool:
    parts = value.split("/")
    return len(parts) == 3 and all(
        regex.fullmatch(part) for regex, part in zip((SLUG, _PROJECT, _NAME), parts)
    )
