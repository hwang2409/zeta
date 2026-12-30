"""Validation shared by the pure lane model and the role document."""

from __future__ import annotations

import re

MAX_GENERATION = (1 << 63) - 1
_HEX = re.compile(r"[0-9a-f]{32}")


class RoleError(ValueError):
    """Invalid or unavailable role authority."""


class RoleConflict(RoleError):
    """The requested transition does not match the durable pointer."""


def check_id(value: str) -> None:
    if type(value) is not str or _HEX.fullmatch(value) is None:
        raise RoleError("invalid role, switch, root or attention identity")


def check_revision(value: int) -> None:
    if type(value) is not int or not 1 <= value <= MAX_GENERATION:
        raise RoleError("invalid role revision")
