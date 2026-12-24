"""Read and atomically publish the private relay machine credential."""
from __future__ import annotations

import fcntl
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from .._unix_permissions import open_directory, open_file, publish
from .address import SLUG

ID = re.compile(r"[0-9a-f]{32}")
BEARER = re.compile(r"[!-~]+")
_FILENAME = "relay.json"


class CredentialError(Exception):
    """The relay credential is invalid, unsafe, or unavailable."""


def validate_origin(server: str) -> None:
    # Reject characters parsers may silently remove or interpret differently.
    if isinstance(server, str) and re.fullmatch(r"https://(?:[a-zA-Z0-9.-]+|\[[0-9a-fA-F:.]+\])(?::[0-9]+)?", server):
        try:
            parts = urlsplit(server)
            if parts.hostname and parts.port != 0:
                return
        except ValueError:
            pass
    raise CredentialError("relay server must be an https origin without a path, query, fragment, or credentials")


@dataclass(frozen=True)
class Credential:
    server: str
    machine_id: str
    slug: str
    bearer: str = field(repr=False)

    def __post_init__(self) -> None:
        validate_origin(self.server)
        for value, pattern in ((self.machine_id, ID), (self.slug, SLUG), (self.bearer, BEARER)):
            if not isinstance(value, str) or not pattern.fullmatch(value):
                raise CredentialError("invalid relay credential")


def credential_path(home: Path) -> Path:
    return home / "secrets" / _FILENAME


def _open_directory(home: Path, *, create: bool):
    directory = credential_path(home).parent
    if create:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    return open_directory(directory, label="relay secrets", error=CredentialError)


def _open_safe(directory: int):
    return open_file(directory, _FILENAME, label="relay credential", error=CredentialError)


def _read(directory: int) -> Credential:
    with _open_safe(directory) as file:
        try:
            return Credential(**json.load(file))
        except (CredentialError, ValueError, TypeError, RecursionError):
            pass
    raise CredentialError("invalid relay credential; run `zeta relay enroll --replace` to replace it")


def _exists(directory: int) -> bool:
    try:
        with _open_safe(directory):
            return True
    except FileNotFoundError:
        return False


def require_safe_credential(home: Path) -> None:
    """Raise when an existing credential or its directory is unsafe; never parse it."""
    try:
        with _open_directory(home, create=False) as directory:
            _exists(directory)
            return
    except FileNotFoundError:
        return
    except OSError:
        pass
    raise CredentialError("cannot read the relay credential")


def load_credential(home: Path) -> Credential | None:
    """Return None only when the credential is absent; never follow a symlink."""
    try:
        with _open_directory(home, create=False) as directory:
            return _read(directory)
    except FileNotFoundError:
        return None
    except OSError:
        pass
    raise CredentialError("cannot read the relay credential")


def save_credential(home: Path, credential: Credential, *, replace: bool = False) -> Path:
    try:
        with _open_directory(home, create=True) as directory:
            # Serialize the existence check and rename between concurrent enroll commands.
            fcntl.flock(directory, fcntl.LOCK_EX)
            # Refuse an unsafe file even with replace; a corrupt one may be replaced.
            if _exists(directory) and not replace:
                raise CredentialError("relay credential already exists; use --replace to replace it")
            publish(directory, _FILENAME, json.dumps(asdict(credential)).encode("utf-8"))
            return credential_path(home)
    except OSError:
        pass
    raise CredentialError("cannot write the relay credential")
