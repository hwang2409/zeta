"""Suppress transport diagnostics during secret-bearing management I/O."""

from ..core.http_privacy import private_http_io


def private_management_io():
    return private_http_io("zeta.mcp.")
