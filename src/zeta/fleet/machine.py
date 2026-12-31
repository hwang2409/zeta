"""Display-only machine metadata for fleet."""

import socket


def display_hostname() -> str | None:
    """Return a bounded display-only hostname, never used as an identity key."""
    try:
        return socket.gethostname().strip()[:255] or None
    except OSError:
        return None
