"""Foreground composition for the explicit Codex account and trusted executable."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
import shutil
import signal
import stat
import tempfile
from contextlib import suppress
from importlib.resources import files
from pathlib import Path

from ..accounts.registry import AccountId
from ..config.settings import SettingsError, load_settings
from ..core.session import env_home
from ..runtime.offload import await_joined_offload
from ..telemetry.receiver.process import set_producer_kind
from .codex_child import (
    CodexChildOwner,
    CodexStartupError,
    admit_executable,
    child_environment,
    parse_arguments,
    platform_identity,
    require_platform,
)
from .responses import MODEL
from .runtime import ProxyRuntime, _status
from .status import CodexProcessStatusOwner


def _parse(argv: list[str]):
    try:
        if len(argv) < 3 or argv[0] != "--account" or argv[2] != "--":
            raise ValueError
        provider, name = argv[1].split(":", 1)
        account = AccountId(provider, name)
        if provider != "codex" or str(account) != argv[1]:
            raise ValueError
        return account, parse_arguments(argv[3:])
    except ValueError as exc:
        raise CodexStartupError("codex_config_invalid") from exc


def _write(directory: int, name: str, data: bytes) -> None:
    flags = os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | flags, 0o600, dir_fd=directory)
    with os.fdopen(fd, "wb") as file:
        os.fchmod(file.fileno(), 0o600)
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    with os.fdopen(os.open(name, os.O_RDONLY | flags, dir_fd=directory), "rb") as file:
        info = os.fstat(file.fileno())
        if (
            info.st_mode != stat.S_IFREG | 0o600 or info.st_uid != os.geteuid()
            or info.st_nlink != 1 or info.st_size != len(data)
            or hashlib.sha256(file.read(len(data) + 1)).digest() != hashlib.sha256(data).digest()
        ):
            raise OSError("private configuration verification failed")


class _PrivateHome:
    """Own the private home by directory identity through configuration and cleanup."""

    def __init__(self) -> None:
        parent = Path(tempfile.gettempdir()).resolve(strict=True)
        self.root = parent / f"zeta-codex-{secrets.token_hex(16)}"
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        self._parent = os.open(parent, flags)
        try:
            os.mkdir(self.root.name, 0o700, dir_fd=self._parent)
            try:
                self.fd = os.open(self.root.name, flags, dir_fd=self._parent)
                try:
                    info = os.fstat(self.fd)
                    if info.st_uid != os.geteuid() or info.st_mode != stat.S_IFDIR | 0o700:
                        raise OSError("private home not owner-only")
                except BaseException:
                    os.close(self.fd)
                    raise
            except BaseException:
                os.rmdir(self.root.name, dir_fd=self._parent)
                raise
        except BaseException:
            os.close(self._parent)
            raise

    def cleanup(self) -> None:
        try:
            info = os.stat(self.root.name, dir_fd=self._parent, follow_symlinks=False)
            if not os.path.samestat(info, os.fstat(self.fd)):
                raise OSError("private home identity changed")
            shutil.rmtree(self.root.name, dir_fd=self._parent)
        finally:
            os.close(self.fd)
            os.close(self._parent)


def _configure(private: _PrivateHome, account: AccountId, port: int, bearer: str) -> None:
    catalog = files(__package__).joinpath("data/codex_model_catalog.json").read_bytes()
    model = f"{account}/{MODEL}"
    config = f'''model = "{model}"
model_provider = "zeta-loopback"
model_catalog_json = {json.dumps(str(private.root / 'models.json'), ensure_ascii=False)}
model_reasoning_effort = "medium"
model_verbosity = "low"

[features]
content_item_kinds = false
multi_agent_v2 = false

[model_providers.zeta-loopback]
name = "OpenAI"
base_url = "http://127.0.0.1:{port}/v1"
wire_api = "responses"
experimental_bearer_token = "{bearer}"
requires_openai_auth = false
supports_websockets = false
'''
    try:
        _write(private.fd, "models.json", catalog.replace(b"<account>", account.name.encode("ascii"), 1))
        _write(private.fd, "config.toml", config.encode("utf-8"))
        os.fsync(private.fd)
    except (OSError, ValueError) as exc:
        raise CodexStartupError("codex_private_home_failed") from exc


async def _wait(child: CodexChildOwner, stop: asyncio.Event) -> int:
    while not stop.is_set():
        status = child.status()
        if status is not None:
            return status if status >= 0 else 128 - status
        try:
            await asyncio.wait_for(stop.wait(), timeout=0.05)
        except TimeoutError:
            continue
    return 2


def _load_configuration(home: Path, directory: str | None):
    try:
        cwd = Path(directory or os.getcwd()).resolve(strict=True)
        config = load_settings(home=home, project_dir=cwd / ".zeta").settings.codex_proxy
        if config is None or not cwd.is_dir():
            raise ValueError
        return cwd, config
    except (OSError, SettingsError, ValueError) as exc:
        raise CodexStartupError("codex_config_invalid") from exc


async def run_codex(argv: list[str], *, _platform=platform_identity, _child=CodexChildOwner, _client=None) -> int:
    child = owner = runtime = private = None
    status = 2
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    signals = []
    try:
        account, args = _parse(argv)
        platform = _platform()
        require_platform(platform)
        home = env_home()
        set_producer_kind("subscription_proxy_codex")
        cwd, config = await await_joined_offload(_load_configuration, home, args.directory)
        child = _child(config, platform)
        await await_joined_offload(admit_executable, config, platform)
        try:
            private = await await_joined_offload(_PrivateHome)
        except (OSError, ValueError) as exc:
            raise CodexStartupError("codex_private_home_failed") from exc
        env = child_environment(private.root)
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(signum, stop.set)
            signals.append(signum)
        await await_joined_offload(child.probe, cwd, env)
        owner = await await_joined_offload(CodexProcessStatusOwner, home)
        runtime = ProxyRuntime(home, _codex_account=account, _codex_client=_client)
        port, bearer = await runtime.bind_codex()
        await await_joined_offload(_configure, private, account, port, bearer)
        await runtime.admit_codex()
        await await_joined_offload(child.start, args, cwd, env)
        try:
            async with asyncio.timeout(0.5):
                await _wait(child, stop)
        except TimeoutError:
            pass
        else:
            raise CodexStartupError("codex_child_start_failed")
        status = await _wait(child, stop)
    except CodexStartupError as exc:
        _status(exc.code)
    except Exception:  # noqa: BLE001 - emit fixed diagnostic only.
        _status("codex_runtime_failed")
    finally:
        if runtime is not None and not await runtime.close_codex(child, owner, private):
            status = status or 2
        elif runtime is None:
            for resource, method in ((child, "settle"), (owner, "deactivate"), (private, "cleanup")):
                if resource is not None:
                    with suppress(OSError):
                        await await_joined_offload(getattr(resource, method))
        for signum in signals:
            loop.remove_signal_handler(signum)
    return status
