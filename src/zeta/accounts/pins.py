"""Durable account pin keys and live pin checks for logout."""

import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..core.session_files import read_session_file
from ..models.catalog import ENDPOINT_SLUG, OpenAIModelName
from .registry import AccountError, AccountId


def account_provider(provider: str) -> str | None:
    if provider == "claude":
        return "anthropic"
    return provider if provider in {"anthropic", "codex", "openai"} else None


def account_pin_key(provider: str, model: str | None) -> str | None:
    if provider == "openai":
        return f"openai:{OpenAIModelName.parse(model or '').profile}"
    return account_provider(provider)


def pin_key_provider(key: str) -> str | None:
    if key in {"anthropic", "codex"}:
        return key
    provider, _, profile = key.partition(":")
    if provider == "openai" and ENDPOINT_SLUG.fullmatch(profile):
        return provider
    return None


def _read_child_account_pins(path: Path) -> Mapping[str, Any]:
    directory_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        lifecycle = json.loads(read_session_file(directory_fd, "agent_lifecycle.json"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise AccountError("could not verify live child account pins") from exc
    finally:
        os.close(directory_fd)
    if not isinstance(lifecycle, Mapping) or not isinstance(
        lifecycle.get("selected_accounts"), Mapping
    ):
        raise AccountError("could not verify live child account pins")
    return lifecycle["selected_accounts"]


def _live_child_pins(session_path: Path, account: AccountId) -> bool:
    from ..session_liveness import session_is_live

    agents = session_path / "agents"
    try:
        agents_info = agents.stat(follow_symlinks=False)
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(agents_info.st_mode):
        return False
    for root, directories, files in os.walk(agents, followlinks=False):
        directories[:] = [
            name for name in directories if not (Path(root) / name).is_symlink()
        ]
        if "agent_lifecycle.json" not in files or not session_is_live(Path(root)):
            continue
        pins = _read_child_account_pins(Path(root))
        if str(account) in pins.values():
            return True
    return False


def live_session_pins(sessions_root: Path, account: AccountId) -> bool:
    """Check root and child pins while the caller holds account lifecycle locks."""
    from ..core.session import SessionError, SessionManager
    from ..session_liveness import session_is_live

    try:
        entries = list(os.scandir(sessions_root))
    except FileNotFoundError:
        return False
    manager = SessionManager(sessions_root.parent)
    for entry in entries:
        if not entry.is_dir(follow_symlinks=False):
            continue
        path = sessions_root / entry.name
        if session_is_live(path):
            try:
                metadata = manager.read_metadata(entry.name)
            except (OSError, SessionError, ValueError) as exc:
                raise AccountError(
                    "could not verify live session account pins"
                ) from exc
            if str(account) in metadata.selected_accounts.values():
                return True
        if _live_child_pins(path, account):
            return True
    return False
