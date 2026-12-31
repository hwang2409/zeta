"""Off-loop persistence and live lifecycle management for MCP servers."""

from __future__ import annotations

import asyncio
import copy
import fcntl
import hashlib
import json
import os
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit, urlunsplit

from ..locking import open_created
from . import connection as mcp_connection
from .client import safe_close
from .config import (
    _ENV_PATTERN,
    MCPConfig,
    MCPServerConfig,
    home_config_path,
    overlay_mcp_configs,
    parse_mcp_config,
    parse_project_mcp_config,
    project_overlay_path,
)
from .envelope import MCPCallLimits
from .fs import ensure_directory_below_existing_root
from .oauth_store import (
    MCPCredentialStore,
    MCPCredentialStoreError,
    MCPOAuthToken,
    PublicCredentialStoreError,
    SaveDisposition,
    public_credential_store_error,
    token_state,
)

if TYPE_CHECKING:
    from ..tools.registry import ToolRegistry
    from .oauth import CallbackOffer

Scope = Literal["user", "project", "effective"]
_ConfigScope = Literal["user", "project"]
_LOCK_TIMEOUT_SECONDS = 1.0
_DiskSnapshot = dict[Path | None, bytes | None]
_Mutation = Callable[[Path, Path | None, Path, _DiskSnapshot], None]


class MCPManagementError(RuntimeError):
    """A user-correctable MCP management error."""

    def __init__(self, message: str, *, code: str = "state_unavailable") -> None:
        super().__init__(message)
        self.code = code


class MCPManagementClosedError(MCPManagementError):
    """The MCP management service is closed."""


def _freeze(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType(
            {str(key): _freeze(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class ManagedServer:
    name: str
    scope: _ConfigScope
    config: Mapping[str, object]
    enabled: bool
    trusted: bool
    status: str = "configured"
    auth: str = "none"
    tool_count: int = 0

    def as_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "scope": self.scope,
            "enabled": self.enabled,
            "trusted": self.trusted,
            "status": self.status,
            "auth": self.auth,
            "tool_count": self.tool_count,
            "config": _thaw(self.config),
        }


@dataclass(frozen=True, slots=True)
class _MCPManagerView:
    entries: tuple[ManagedServer, ...]
    generation: int
    revision: str | None = None


@dataclass(frozen=True, slots=True)
class _ManagementCandidate:
    entries: tuple[ManagedServer, ...]
    runtime_config: MCPConfig
    home_path: Path
    project_path: Path | None
    revision: str | None = None


class MCPManagementService:
    """Own bounded config/trust transactions and one immutable display snapshot."""

    def __init__(
        self,
        *,
        home: str | Path | None = None,
        project_dir: str | Path | None = None,
        mount: object | None = None,
        lock_timeout: float = _LOCK_TIMEOUT_SECONDS,
    ) -> None:
        # These values are deliberately lexical. Canonicalization belongs to the
        # first worker transaction because Path.resolve() can access storage.
        self.home = Path(home) if home is not None else None
        self.project_dir = Path(project_dir) if project_dir is not None else None
        self.mount = mount
        self._lock_timeout = lock_timeout
        self._transaction_gate = asyncio.Lock()
        self._view = _MCPManagerView((), 0)
        self._published_candidate: _ManagementCandidate | None = None
        self._durable_candidate: _ManagementCandidate | None = None
        self._transaction_task: asyncio.Task[_ManagementCandidate] | None = None
        self._closed = threading.Event()
        self._runtime: MCPConfig | None = None
        self._home_path: Path | None = None
        self._project_path: Path | None = None
        self._paths_ready = False
        self._credential_store = MCPCredentialStore(home=self.home)
        self._credential_status: dict[str, str] = {}
        self.credential_store_error: PublicCredentialStoreError | None = None

    def path(self, scope: _ConfigScope) -> Path:
        if scope == "project":
            if self._project_path is not None:
                return self._project_path
            if self.project_dir is None:
                raise MCPManagementError("project scope requires a repository")
            path = project_overlay_path(self.project_dir, home=self.home)
            if path is None:
                raise MCPManagementError(
                    "project scope is unavailable: the project .zeta directory is a zeta home"
                )
            return path
        if self._home_path is not None:
            return self._home_path
        override = os.environ.get("ZETA_MCP_CONFIG")
        return Path(override).expanduser() if override else home_config_path(self.home)

    @staticmethod
    def _redacted_url(value: str) -> str:
        try:
            parsed = urlsplit(value)
            host = parsed.hostname
            port = parsed.port
            if parsed.scheme not in {"http", "https"} or not host:
                return "<redacted-url>"
            if port is not None:
                host += f":{port}"
            return urlunsplit((parsed.scheme, host, parsed.path, "", ""))
        except ValueError:
            return "<redacted-url>"

    @staticmethod
    def _validate_url(value: str) -> None:
        try:
            parsed = urlsplit(value)
            hostname = parsed.hostname
            _port = parsed.port
        except ValueError as exc:
            raise MCPManagementError("invalid MCP server URL", code="invalid_params") from exc
        if parsed.scheme not in {"http", "https"} or not hostname:
            raise MCPManagementError("invalid MCP server URL", code="invalid_params")

    @classmethod
    def _safe(cls, value: object, *, key: str | None = None) -> object:
        lowered = (key or "").casefold()
        if isinstance(value, dict):
            if lowered == "headers":
                return {str(k): "<redacted>" for k in value}
            return {str(k): cls._safe(v, key=str(k)) for k, v in value.items()}
        if isinstance(value, list):
            return [cls._safe(item, key=key) for item in value]
        if isinstance(value, str):
            if _ENV_PATTERN.fullmatch(value):
                return value
            if lowered == "url":
                return cls._redacted_url(value)
            if lowered in {
                "token",
                "client_secret",
                "authorization",
                "proxy-authorization",
            }:
                return "<redacted>"
            if (
                lowered
                not in {"transport", "command", "args", "type", "client_id", "scopes"}
                and key is not None
            ):
                return "<redacted>"
        return value

    @classmethod
    def redact(cls, value: dict[str, object], *, wire: bool = False) -> dict[str, object]:
        if wire:
            return cls._redact_wire(value)
        return cls._safe(copy.deepcopy(value))  # type: ignore[return-value]

    @staticmethod
    def _redact_wire(value: dict[str, object]) -> dict[str, object]:
        # Wire clients never receive arbitrary config values, even indirect secrets.
        public: dict[str, object] = {}
        for key in ("env", "headers"):
            fields = value.get(key)
            if isinstance(fields, dict):
                public[key] = {name: "<redacted>" for name in fields}
        if "url" in value:
            public["url"] = "<redacted-url>"
        if "command" in value:
            public["command"] = "<redacted>"
        args = value.get("args")
        if isinstance(args, list):
            public["args"] = ["<redacted>"] * len(args)
        auth = value.get("auth")
        if isinstance(auth, dict) and auth.get("type") == "oauth":
            public["auth"] = {
                "type": "oauth", **({"client_secret": "<redacted>"} if "client_secret" in auth else {}),
            }
        transport = value.get("transport")
        if transport in ("stdio", "streamable-http"):
            public["transport"] = transport
        return public

    @staticmethod
    def trust_fingerprint(raw: dict[str, object]) -> str:
        security = {
            key: raw.get(key)
            for key in (
                "transport",
                "command",
                "args",
                "env",
                "url",
                "headers",
                "auth",
                "client",
            )
        }
        # Tool filters join the hash only when set, so older trust records stay valid.
        security.update(
            {key: raw[key] for key in ("allowed_tools", "disallowed_tools") if key in raw}
        )
        payload = json.dumps(security, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    @staticmethod
    def _invalid_json_error(path: Path) -> MCPManagementError:
        if path.name == "mcp-trust.json":
            return MCPManagementError(
                f"mcp-trust.json is not valid: {path}; move it aside to a backup, "
                "then re-approve the servers or restore it from a backup"
            )
        return MCPManagementError(f"invalid JSON file: {path}")

    @classmethod
    def _read_snapshot(cls, paths: tuple[Path | None, ...]) -> _DiskSnapshot:
        files: _DiskSnapshot = dict.fromkeys(paths)
        for path in files:
            if path is None:
                continue
            try:
                files[path] = path.read_bytes()
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise cls._invalid_json_error(path) from exc
        return files

    @classmethod
    def _parse_object(cls, path: Path, files: _DiskSnapshot) -> dict[str, object]:
        data = files[path]
        if data is None:
            return {}
        try:
            value = json.loads(data.decode("utf-8"))
        except ValueError as exc:
            raise cls._invalid_json_error(path) from exc
        if type(value) is not dict:
            raise cls._invalid_json_error(path)
        return value

    def _ensure_open(self) -> None:
        if self._closed.is_set():
            raise MCPManagementClosedError("MCP management service is closed")

    def _no_project_error(self) -> MCPManagementError:
        if self.project_dir is None:
            return MCPManagementError("project scope requires a repository")
        return MCPManagementError(
            "project directory no longer exists; cannot write MCP config"
        )

    def _ensure_nonproject_parent(self, path: Path) -> None:
        home_root = home_config_path(self.home).parent.resolve()
        try:
            path.parent.relative_to(home_root)
        except ValueError:
            if not path.parent.is_dir():
                raise MCPManagementError(
                    f"MCP config directory does not exist: {path.parent}"
                )
            try:
                ensure_directory_below_existing_root(path.parent, path.parent)
            except FileNotFoundError as exc:
                raise MCPManagementError(
                    f"MCP config directory does not exist: {path.parent}"
                ) from exc
        else:
            try:
                ensure_directory_below_existing_root(home_root.parent, path.parent)
            except FileNotFoundError as exc:
                raise MCPManagementError(
                    f"MCP config directory does not exist: {home_root.parent}"
                ) from exc

    def _project_root_for_path(self, path: Path) -> Path | None:
        if self.project_dir is None:
            return None
        project_path = self._project_path
        if project_path is None:
            overlay = project_overlay_path(self.project_dir, home=self.home)
            project_path = overlay.resolve() if overlay is not None else None
        if project_path is None or path != project_path:
            return None
        return project_path.parent.parent

    def _atomic_json(
        self, path: Path, data: object, *, mode: int | None = None
    ) -> None:
        self._ensure_open()
        project_root = self._project_root_for_path(path)
        if project_root is not None:
            if not project_root.is_dir():
                raise self._no_project_error()
            try:
                path.parent.mkdir(parents=False, exist_ok=True)
            except FileNotFoundError as exc:
                raise self._no_project_error() from exc
        else:
            self._ensure_nonproject_parent(path)
        self._ensure_open()
        fd, temporary = tempfile.mkstemp(
            prefix=".mcp-management.", dir=str(path.parent)
        )
        try:
            if mode is not None:
                self._ensure_open()
                os.fchmod(fd, mode)
            payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
            self._ensure_open()
            output = os.fdopen(fd, "w", encoding="utf-8")
            fd = -1
            with output:
                output.write(payload)
                self._ensure_open()
                output.flush()
                self._ensure_open()
                os.fsync(output.fileno())
            self._ensure_open()
            os.replace(temporary, path)
            self._ensure_open()
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                self._ensure_open()
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if fd >= 0:
                os.close(fd)
            Path(temporary).unlink(missing_ok=True)

    def _canonical_paths(self) -> tuple[Path, Path | None, Path]:
        if self._paths_ready:
            assert self._home_path is not None
            return (
                self._home_path,
                self._project_path,
                self._home_path.parent / "mcp-trust.json",
            )
        override = os.environ.get("ZETA_MCP_CONFIG")
        home_path = (
            Path(override).expanduser() if override else home_config_path(self.home)
        ).resolve()
        project_dir = (
            self.project_dir.expanduser().resolve()
            if self.project_dir is not None
            else None
        )
        overlay = (
            project_overlay_path(project_dir, home=self.home)
            if project_dir is not None
            else None
        )
        project_path = overlay.resolve() if overlay is not None else None
        trust_path = home_path.parent / "mcp-trust.json"
        return home_path, project_path, trust_path

    def _acquire_locks(
        self, paths: tuple[Path, ...], *, write: bool
    ) -> tuple[list[object], set[Path]]:
        # A read never creates the project `.zeta/` or its lock: writers lock
        # the home and trust files too, so those locks alone exclude them.
        handles: list[object] = []
        unavailable: set[Path] = set()
        deadline = time.monotonic() + self._lock_timeout
        try:
            for path in sorted(set(paths), key=str):
                self._ensure_open()
                project_root = self._project_root_for_path(path)
                if project_root is not None:
                    try:
                        if not project_root.is_dir():
                            unavailable.add(path)
                            continue
                        if write:
                            path.parent.mkdir(parents=False, exist_ok=True)
                    except FileNotFoundError:
                        unavailable.add(path)
                        continue
                else:
                    self._ensure_nonproject_parent(path)
                lock_path = path.with_name(f".{path.name}.lock")
                self._ensure_open()
                try:
                    handle = (
                        # held across this call; _release_locks closes it
                        open(open_created(lock_path, os.O_RDWR | os.O_CREAT, 0o666), "r+")  # noqa: SIM115
                        if write or project_root is None
                        else lock_path.open("r")
                    )
                except FileNotFoundError:
                    if project_root is None:
                        raise
                    if write or not project_root.is_dir():
                        unavailable.add(path)
                    continue
                try:
                    while True:
                        self._ensure_open()
                        try:
                            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            if time.monotonic() >= deadline:
                                raise MCPManagementError(
                                    "mcp busy: configuration is being updated; retry", code="busy"
                                ) from None
                            self._closed.wait(0.01)
                except BaseException:
                    handle.close()
                    raise
                handles.append(handle)
            return handles, unavailable
        except BaseException:
            self._release_locks(handles)
            raise

    @staticmethod
    def _release_locks(handles: list[object]) -> None:
        for handle in reversed(handles):
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)  # type: ignore[attr-defined]
            handle.close()  # type: ignore[attr-defined]

    @staticmethod
    def _servers(document: dict[str, object], path: Path) -> dict[str, object]:
        raw = document.get("servers", {})
        if type(raw) is not dict:
            raise MCPManagementError(f"MCP config servers must be an object: {path}")
        return raw

    def _trust_key(self, name: str, project_path: Path) -> str:
        identity = f"{project_path.parent.parent}\0{name}".encode()
        return hashlib.sha256(identity).hexdigest()

    def _is_trusted(
        self,
        name: str,
        raw: dict[str, object],
        scope: _ConfigScope,
        trust: dict[str, object],
        project_path: Path | None,
    ) -> bool:
        if scope != "project":
            return True
        assert project_path is not None
        return trust.get(self._trust_key(name, project_path)) == self.trust_fingerprint(
            raw
        )

    def _managed(
        self,
        name: str,
        scope: _ConfigScope,
        raw: object,
        trust: dict[str, object],
        project_path: Path | None,
    ) -> ManagedServer:
        if type(raw) is not dict:
            return ManagedServer(
                name,
                scope,
                MappingProxyType(
                    {"malformed_reason": "server definition must be an object"}
                ),
                False,
                False,
                "malformed",
            )
        enabled = raw.get("enabled", True) is not False
        trusted = self._is_trusted(name, raw, scope, trust, project_path)
        auth = raw.get("auth")
        auth_type = str(auth.get("type", "none")) if isinstance(auth, dict) else "none"
        auth_status = (
            self._credential_status.get(name, "unauthorized")
            if auth_type == "oauth"
            else auth_type
        )
        status = (
            "disabled"
            if not enabled
            else "pending trust"
            if not trusted
            else "configured"
        )
        return ManagedServer(
            name,
            scope,
            _freeze(self.redact(raw)),  # type: ignore[arg-type]
            enabled,
            trusted,
            status,
            auth_status,
        )

    def _candidate_locked(
        self, home_path: Path, project_path: Path | None, trust_path: Path, files: _DiskSnapshot
    ) -> _ManagementCandidate:
        user_document = self._parse_object(home_path, files)
        project_document = self._parse_object(project_path, files) if project_path else {}
        trust = self._parse_object(trust_path, files)
        user_entries = tuple(
            self._managed(name, "user", raw, trust, project_path)
            for name, raw in self._servers(user_document, home_path).items()
        )
        project_entries = (
            tuple(
                self._managed(name, "project", raw, trust, project_path)
                for name, raw in self._servers(project_document, project_path).items()
            )
            if project_path is not None
            else ()
        )
        config = parse_mcp_config(home_path, user_document)
        if project_path is not None and project_path != home_path:
            config = overlay_mcp_configs(
                config, parse_project_mcp_config(project_path, project_document, home=self.home)
            )
        allowed: set[str] = set()
        sources: dict[str, Path] = {}
        project_servers = (
            self._servers(project_document, project_path) if project_path else {}
        )
        user_servers = self._servers(user_document, home_path)
        for name, server in config.configured_servers.items():
            source = config.sources.get(name, config.path)
            is_project = project_path is not None and source == project_path
            raw = (
                project_servers.get(name, {})
                if is_project
                else user_servers.get(name, {})
            )
            if type(raw) is not dict:
                continue
            if raw.get("enabled", server.enabled) is False:
                continue
            if is_project and not self._is_trusted(
                name, raw, "project", trust, project_path
            ):
                continue
            allowed.add(name)
            sources[name] = source
        runtime = replace(
            config,
            path=home_path,
            servers={
                name: value for name, value in config.servers.items() if name in allowed
            },
            skipped_servers={
                name: value
                for name, value in config.skipped_servers.items()
                if name in allowed
            },
            malformed_servers={
                name: value
                for name, value in config.malformed_servers.items()
                if name in allowed
            },
            sources=sources,
        )
        entries = tuple(
            replace(
                item,
                status=(
                    "skipped-missing-env"
                    if item.name in runtime.skipped_servers
                    else "malformed"
                    if item.name in runtime.malformed_servers
                    else item.status
                ),
            )
            for item in user_entries + project_entries
        )
        return _ManagementCandidate(
            entries,
            runtime,
            home_path,
            project_path,
        )

    @staticmethod
    def _content_revision(paths: tuple[Path | None, ...], files: _DiskSnapshot) -> str:
        digest = hashlib.sha256()
        for path in paths:
            identity = os.fsencode(path) if path is not None else b""
            digest.update(len(identity).to_bytes(8, "big"))
            digest.update(identity)
            data = files[path]
            digest.update(b"\x00" if data is None else b"\x01")
            if data is not None:
                digest.update(len(data).to_bytes(8, "big"))
                digest.update(data)
        return digest.hexdigest()

    def _check_revision(
        self, revision: str | None, paths: tuple[Path | None, ...], files: _DiskSnapshot
    ) -> None:
        if revision is not None and revision != self._content_revision(paths, files):
            raise MCPManagementError("MCP revision is stale", code="stale_revision")

    def read_disk(self, *, require_project: bool = False) -> tuple[str, tuple[ManagedServer, ...]]:
        """Read disk state under the writer locks, without reconciling any mount."""
        candidate = self._transaction(snapshot=True, require_project=require_project)
        assert candidate.revision is not None
        return candidate.revision, candidate.entries

    @contextmanager
    def _locked_paths(self, *, write: bool):
        self._ensure_open()
        home_path, project_path, trust_path = self._canonical_paths()
        paths = tuple(path for path in (home_path, project_path, trust_path) if path is not None)
        handles, unavailable = self._acquire_locks(paths, write=write)
        try:
            yield home_path, None if project_path in unavailable else project_path, trust_path, project_path
        finally:
            self._release_locks(handles)

    def _transaction(
        self,
        mutation: _Mutation | None = None,
        *,
        revision: str | None = None,
        snapshot: bool = False,
        require_project: bool = False,
    ) -> _ManagementCandidate:
        with self._locked_paths(write=mutation is not None) as (
            home_path, usable_project, trust_path, project_path
        ):
            if require_project and usable_project is None:
                raise self._no_project_error()
            revision_paths = (home_path, usable_project, trust_path)
            files = self._read_snapshot(revision_paths)
            self._check_revision(revision, revision_paths, files)
            if mutation is not None:
                mutation(home_path, usable_project, trust_path, files)
                files = self._read_snapshot(revision_paths)
            candidate = self._candidate_locked(home_path, usable_project, trust_path, files)
            current = self._content_revision(revision_paths, files) if snapshot or revision is not None else None
            return replace(candidate, project_path=project_path, revision=current)

    def _with_runtime(
        self, entries: tuple[ManagedServer, ...]
    ) -> tuple[ManagedServer, ...]:
        statuses = getattr(self.mount, "statuses", {}) if self.mount is not None else {}
        actors = getattr(self.mount, "_actors", {}) if self.mount is not None else {}
        updated: list[ManagedServer] = []
        for item in entries:
            if item.status == "malformed":
                updated.append(item)
                continue
            status = statuses.get(item.name) if isinstance(statuses, dict) else None
            state = getattr(status, "state", None)
            actor = actors.get(item.name) if isinstance(actors, dict) else None
            tools = getattr(actor, "_tools", ()) if actor is not None else ()
            runtime_status = str(state) if state else item.status
            if not item.enabled:
                runtime_status = "disabled"
            elif not item.trusted:
                runtime_status = "pending trust"
            updated.append(replace(item, status=runtime_status, tool_count=len(tools)))
        return tuple(updated)

    def _publish(self, candidate: _ManagementCandidate) -> _MCPManagerView:
        assert self._transaction_gate.locked(), "publication requires transaction gate"
        self._home_path = candidate.home_path
        self._project_path = candidate.project_path
        self._paths_ready = True
        view = _MCPManagerView(
            self._with_runtime(candidate.entries), self._view.generation + 1, candidate.revision
        )
        self._runtime = candidate.runtime_config
        self._published_candidate = candidate
        self._view = view
        return view

    async def _run_transaction_locked(
        self,
        mutation: _Mutation | None = None,
        *,
        revision: str | None = None,
    ) -> _ManagementCandidate:
        assert self._transaction_gate.locked(), "transaction requires transaction gate"
        self._ensure_open()
        kwargs = {"revision": revision} if revision is not None else {}
        task = asyncio.create_task(asyncio.to_thread(self._transaction, mutation, **kwargs))
        self._transaction_task = task

        outcome = asyncio.gather(task, return_exceptions=True)
        try:
            results = await asyncio.shield(outcome)
        except asyncio.CancelledError:
            raise
        except BaseException:
            if self._transaction_task is task:
                self._transaction_task = None
            raise
        result = results[0]
        if isinstance(result, BaseException):
            if self._transaction_task is task:
                self._transaction_task = None
            raise result
        candidate = result
        self._durable_candidate = candidate
        if self._transaction_task is task:
            self._transaction_task = None
        return candidate

    async def aclose(self) -> None:
        """Stop new transactions and join the transaction owned by this service."""

        self._closed.set()
        task = self._transaction_task
        if task is None or task.get_loop().is_closed():
            return
        if task.done():
            try:
                task.result()
            except BaseException:  # noqa: BLE001,S110 - consume the owned outcome
                pass
            return
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if not task.cancelled() or (current is not None and current.cancelling()):
                raise
        except MCPManagementClosedError:
            pass

    async def _repair_lag_locked(self) -> None:
        assert self._transaction_gate.locked(), "repair requires transaction gate"
        task = self._transaction_task
        if task is not None:
            try:
                self._durable_candidate = await asyncio.shield(task)
            except asyncio.CancelledError:
                if task.cancelled() and self._transaction_task is task:
                    self._transaction_task = None
                raise
            except BaseException:
                if self._transaction_task is task:
                    self._transaction_task = None
                raise
            if self._transaction_task is task:
                self._transaction_task = None
        durable = self._durable_candidate
        if durable is not None and durable != self._published_candidate:
            await self._reconcile(durable.runtime_config)
            self._publish(durable)

    async def _transact_reconcile_publish(
        self,
        mutation: _Mutation | None = None,
        *,
        revision: str | None = None,
    ) -> _MCPManagerView:
        async with self._transaction_gate:
            await self._repair_lag_locked()
            candidate = await self._run_transaction_locked(mutation, revision=revision)
            await self._reconcile(candidate.runtime_config)
            return self._publish(candidate)

    async def view(self) -> _MCPManagerView:
        """Return repaired resident state without re-reading unchanged files."""
        async with self._transaction_gate:
            await self._repair_lag_locked()
            if self._published_candidate is None:
                candidate = await self._run_transaction_locked()
                await self._reconcile(candidate.runtime_config)
                self._publish(candidate)
            return self._view

    async def resolve(self, name: str, *, scope: Scope = "effective") -> ManagedServer:
        """Resolve a server from repaired resident state."""
        view = await self.view()
        item = next(
            (
                entry
                for entry in reversed(view.entries)
                if entry.name == name and (scope == "effective" or entry.scope == scope)
            ),
            None,
        )
        if item is None:
            raise MCPManagementError(f"unknown MCP server: {name}", code="invalid_params")
        return item

    async def refresh(self) -> _MCPManagerView:
        return await self._transact_reconcile_publish()

    def _config_mutation(
        self,
        scope: _ConfigScope,
        change: Callable[[dict[str, object]], None],
    ) -> _Mutation:
        def mutate(
            home_path: Path, project_path: Path | None, _trust_path: Path, files: _DiskSnapshot
        ) -> None:
            path = project_path if scope == "project" else home_path
            if path is None:
                raise self._no_project_error()
            document = self._parse_object(path, files)
            servers = copy.deepcopy(self._servers(document, path))
            change(servers)
            document["servers"] = servers
            self._atomic_json(path, document)

        return mutate

    async def _commit(
        self, mutation: _Mutation, *, revision: str | None
    ) -> _MCPManagerView:
        return await self._transact_reconcile_publish(mutation, revision=revision)

    async def add(
        self,
        name: str,
        *,
        scope: _ConfigScope,
        command: str | None = None,
        args: tuple[str, ...] = (),
        url: str | None = None,
        env: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        oauth: bool = False,
        enabled: bool = True,
        client_id: str | None = None,
        client_secret: str | None = None,
        revision: str | None = None,
    ) -> _MCPManagerView:
        if not name:
            raise MCPManagementError("server name must not be empty", code="invalid_params")
        if (command is None) == (url is None):
            raise MCPManagementError("specify exactly one of command or url", code="invalid_params")
        raw: dict[str, object] = {
            "transport": "stdio" if command is not None else "streamable-http",
        }
        if not enabled:
            raw["enabled"] = False
        if command is not None:
            raw.update(command=command, args=list(args))
        else:
            assert url is not None
            self._validate_url(url)
            raw["url"] = url
        if env:
            raw["env"] = dict(env)
        if headers:
            raw["headers"] = dict(headers)
        if (not oauth and (client_id is not None or client_secret is not None)) or (
            client_id is None and client_secret is not None
        ):
            raise MCPManagementError("invalid OAuth client settings", code="invalid_params")
        if oauth:
            if command is not None:
                raise MCPManagementError("OAuth requires HTTP", code="invalid_params")
            raw["auth"] = {"type": "oauth", **{
                key: value for key, value in (("client_id", client_id), ("client_secret", client_secret))
                if value is not None
            }}

        def change(servers: dict[str, object]) -> None:
            if name in servers:
                raise MCPManagementError(f"MCP server already configured: {name}", code="invalid_params")
            servers[name] = raw

        return await self._commit(self._config_mutation(scope, change), revision=revision)

    async def remove(
        self, name: str, *, scope: _ConfigScope, revision: str | None = None
    ) -> _MCPManagerView:
        def change(servers: dict[str, object]) -> None:
            if name not in servers:
                raise MCPManagementError(f"unknown MCP server: {name}", code="invalid_params")
            del servers[name]

        return await self._commit(self._config_mutation(scope, change), revision=revision)

    async def set_enabled(
        self, name: str, *, scope: _ConfigScope, enabled: bool, revision: str | None = None
    ) -> _MCPManagerView:
        def change(servers: dict[str, object]) -> None:
            raw = servers.get(name)
            if type(raw) is not dict:
                raise MCPManagementError(f"unknown MCP server: {name}", code="invalid_params")
            raw["enabled"] = enabled

        return await self._commit(self._config_mutation(scope, change), revision=revision)

    async def set_trusted(
        self, name: str, *, trusted: bool, revision: str | None = None
    ) -> _MCPManagerView:
        def mutate(_home: Path, project_path: Path | None, trust_path: Path, files: _DiskSnapshot) -> None:
            if project_path is None:
                raise self._no_project_error()
            project = self._servers(self._parse_object(project_path, files), project_path)
            raw = project.get(name)
            if type(raw) is not dict:
                raise MCPManagementError(f"unknown project MCP server: {name}", code="invalid_params")
            data = self._parse_object(trust_path, files)
            key = self._trust_key(name, project_path)
            if trusted:
                data[key] = self.trust_fingerprint(raw)
            else:
                data.pop(key, None)
            self._atomic_json(trust_path, data, mode=0o600)

        return await self._commit(mutate, revision=revision)

    async def refresh_credentials(self) -> _MCPManagerView:
        view = await self.refresh()
        self.credential_store_error = None
        for item in view.entries:
            auth = item.config.get("auth")
            if not isinstance(auth, Mapping) or auth.get("type") != "oauth":
                continue
            try:
                credential = await self._credential_store.load(item.name)
            except MCPCredentialStoreError as exc:
                self.credential_store_error = public_credential_store_error(exc)
                raise
            self._credential_status[item.name] = token_state(credential.token)
        return await self._transact_reconcile_publish()

    async def runtime_config(self) -> MCPConfig:
        if self._runtime is None:
            await self.refresh()
        assert self._runtime is not None
        return self._runtime

    async def _reconcile(self, desired: MCPConfig) -> None:
        assert self._transaction_gate.locked(), (
            "reconciliation requires transaction gate"
        )
        if self.mount is None or getattr(self.mount, "pinned", False):
            return
        configured = desired.configured_servers
        current = dict(getattr(self.mount, "configs", {}))
        for name in tuple(current):
            if name not in configured or current[name] != configured[name]:
                await self.mount.remove_server(name)
        current_names = set(getattr(self.mount, "configs", {}))
        for name, config in configured.items():
            if name not in current_names:
                await self.mount.add_server(
                    config, source=desired.sources.get(name, desired.path)
                )

    async def sync_runtime(self) -> _MCPManagerView:
        return await self._transact_reconcile_publish()

    def _policy_registry(self) -> ToolRegistry | None:
        return getattr(self.mount, "registry", None)

    async def action_target(
        self, name: str, *, scope: Scope, revision: str | None = None,
    ) -> tuple[ManagedServer, MCPServerConfig | None]:
        return await asyncio.to_thread(self._command_target, name, scope, revision)

    async def connectable_target(
        self, name: str, *, scope: Scope, revision: str | None = None,
        target: tuple[ManagedServer, MCPServerConfig | None] | None = None,
    ) -> tuple[ManagedServer, MCPServerConfig | None]:
        """Return the entry for an action that connects or sends requests to it.

        This is the one trust gate for test, login, and serve OAuth; mounting
        uses the same `_is_trusted` decision through `runtime_config`.
        """
        item, config = target if target is not None else await self.action_target(
            name, scope=scope, revision=revision
        )
        if not item.trusted:
            raise MCPManagementError(
                f"trust the server definition first (zeta mcp trust {name})"
            )
        return item, config

    def _command_target(
        self, name: str, scope: Scope, revision: str | None,
    ) -> tuple[ManagedServer, MCPServerConfig | None]:
        # The writer locks cannot stop external edits; validate and parse the same bytes.
        with self._locked_paths(write=False) as (home, project, trust_path, _):
            paths = (home, project, trust_path)
            files = self._read_snapshot(paths)
            self._check_revision(revision, paths, files)
            if scope == "project" and project is None:
                raise self._no_project_error()
            for selected, path in (("project", project), ("user", home)):
                if path is None or scope not in ("effective", selected):
                    continue
                document = self._parse_object(path, files)
                servers = self._servers(document, path)
                if name in servers:
                    item = self._managed(name, selected, servers[name], self._parse_object(trust_path, files), project)
                    config = (
                        parse_project_mcp_config(path, document, home=self.home)
                        if selected == "project"
                        else parse_mcp_config(path, document)
                    )
                    return item, config.configured_servers.get(name)
        raise MCPManagementError("unknown MCP server", code="invalid_params")

    async def test(
        self, name: str, *, scope: Scope = "effective", wire: bool = False,
        registry: ToolRegistry | None = None, revision: str | None = None,
    ) -> dict[str, object]:
        registry = registry if registry is not None else self._policy_registry()
        item, config = await self.action_target(name, scope=scope, revision=revision)
        if not mcp_connection.mcp_server_allowed(registry, name):
            return {
                "name": name,
                "tools": [],
                "status": "skipped-policy",
                "detail": "skipped by tool policy",
            }
        try:
            await self.connectable_target(name, scope=scope, target=(item, config))
        except MCPManagementError as exc:
            return {"name": name, "tools": [], "status": "untrusted", "detail": str(exc)}
        if config is None:
            raise MCPManagementError("server cannot be tested")
        if config.malformed_reason is not None:
            return {"name": name, "tools": [], "status": "malformed", "detail": config.malformed_reason}
        if config.missing_env:
            return {
                "name": name,
                "tools": [],
                "status": "skipped-missing-env",
                "detail": f"missing environment variable(s): {', '.join(config.missing_env)}",
            }
        client = mcp_connection.build_mcp_client(
            config,
            registry=registry,
            home=str(self.home) if self.home else None,
            capture_stderr=not wire,
        )
        limits = (registry.mcp_limits if registry is not None else None) or MCPCallLimits()
        try:
            async with asyncio.timeout(limits.deadline_seconds):
                await client.connect()
                tools = await client.list_tools()
            if wire:
                return {"status": "ok", "tool_count": len(tools)}
            summaries = []
            for tool in sorted(tools, key=lambda value: value.name):
                description = tool.description
                if len(description) > 120:
                    description = description[:117] + "..."
                summaries.append({"name": tool.name, "description": description})
            return {"name": name, "tools": summaries, "status": "ok"}
        except TimeoutError:
            return {"name": name, "tools": [], "status": "failed", "detail": "MCP probe timed out"}
        finally:
            await safe_close(client)

    async def login(
        self, name: str, *, scope: Scope = "effective", no_browser: bool = False,
        launch_ready: Callable[[str], None] | None = None,
        before_commit: Callable[[], None] | None = None,
        registry: ToolRegistry | None = None,
        target: tuple[ManagedServer, MCPServerConfig | None] | None = None,
        submit_ready: Callable[[CallbackOffer], None] | None = None,
        on_accept: Callable[[], None] | None = None,
        remote: bool = False,
    ) -> None:
        from .oauth import authorize

        registry = registry if registry is not None else self._policy_registry()
        item, config = await self.connectable_target(name, scope=scope, target=target)
        if not mcp_connection.mcp_server_allowed(registry, name):
            raise MCPManagementError("skipped by tool policy")
        if config is None or item.config.get("transport") != "streamable-http":
            raise MCPManagementError("OAuth requires an HTTP MCP server", code="invalid_params")
        flow = partial(
            authorize,
            server_name=name,
            server_url=config.url or "",
            client_id=config.client_id,
            client_secret=config.client_secret,
            callback_port=config.callback_port,
            scopes=config.scopes,
            authorization_server_url=config.authorization_server_url,
            resource_metadata_url=config.resource_metadata_url,
            authorization_params=config.authorization_params,
        )
        if launch_ready is not None:
            token = await self._login_headless(name, partial(
                flow, launch_ready=launch_ready, submit_ready=submit_ready, on_accept=on_accept, remote=remote,
            ), before_commit)
        else:
            await self._credential_store.load(name)
            candidate = await flow(no_browser=no_browser)
            if before_commit is not None:
                before_commit()
            token = (await self._credential_store.save_login(name, candidate)).token
        self._credential_status[name] = token_state(token)
        self.credential_store_error = None
        await self.refresh()

    async def _login_headless(
        self, name: str, flow: Callable[[], Awaitable[MCPOAuthToken]],
        before_commit: Callable[[], None] | None,
    ) -> MCPOAuthToken | None:
        initial = await self._credential_store.load(name)
        candidate = await flow()
        if before_commit is not None:
            before_commit()
        saved = await self._credential_store.save_if_current(
            name, initial.generation, candidate, allow_new_login=True,
        )
        if saved.disposition is not SaveDisposition.COMMITTED:
            raise MCPManagementError("credentials changed during login")
        return saved.snapshot.token

    async def logout(
        self, name: str, *, scope: Scope = "effective", revision: str | None = None,
        before_delete: Callable[[], Awaitable[object]] | None = None,
    ) -> None:
        await self.action_target(name, scope=scope, revision=revision)
        if before_delete is not None:
            await before_delete()
        await self._credential_store.delete(name)
        self._credential_status[name] = "unauthorized"
        self.credential_store_error = None
        await self.refresh()


__all__ = [
    "MCPManagementError",
    "MCPManagementService",
    "ManagedServer",
    "Scope",
]
