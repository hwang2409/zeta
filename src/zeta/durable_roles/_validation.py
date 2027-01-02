"""Validation shared by the pure lane model and the role document."""

from __future__ import annotations

import hashlib
import re

MAX_GENERATION = (1 << 63) - 1
_HEX = re.compile(r"[0-9a-f]{32}")
_NAME = re.compile(r"[a-z][a-z0-9-]{0,63}")
ROLE_EXPECTED = "expected a name ([a-z][a-z0-9-]*, up to 64 characters) or a 32-hex role id"


class RoleError(ValueError):
    """Invalid or unavailable role authority."""


class RoleConflict(RoleError):
    """The requested transition does not match the durable pointer."""


def check_id(value: str) -> None:
    if type(value) is not str or _HEX.fullmatch(value) is None:
        raise RoleError("invalid role, switch, root or attention identity")


def role_name_id(name: str) -> str:
    """The role id a name always opens. Roles are keyed per project document, so the name alone is the key."""
    if type(name) is not str or _NAME.fullmatch(name) is None or _HEX.fullmatch(name) is not None:
        raise RoleError(f"invalid role name: {ROLE_EXPECTED}")
    return hashlib.sha256(b"zeta-role\0" + name.encode("ascii")).hexdigest()[:32]


def resolve_role(value: object) -> tuple[str, str | None]:
    """Every role open's address: a 32-hex id as is, or a name and the id it derives."""
    if type(value) is str and _HEX.fullmatch(value) is not None:
        return value, None
    if type(value) is str and _NAME.fullmatch(value) is not None:
        return role_name_id(value), value
    raise RoleError(f"invalid role: {ROLE_EXPECTED}")


def check_revision(value: int) -> None:
    if type(value) is not int or not 1 <= value <= MAX_GENERATION:
        raise RoleError("invalid role revision")
