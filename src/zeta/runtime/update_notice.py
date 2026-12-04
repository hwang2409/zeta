"""Detect source updates without blocking the TUI loop."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import weakref
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

_LOGGER = logging.getLogger(__name__)

CHECK_INTERVAL_SECONDS = 180.0


def _git_directory_from_marker(marker: Path) -> tuple[Path, Path] | None:
    try:
        if marker.is_dir():
            git_dir = marker
        elif marker.is_file() and (
            line := marker.read_text(encoding="utf-8").strip()
        ).startswith("gitdir: "):
            git_dir = (marker.parent / line[8:]).resolve()
        else:
            return None
        common = git_dir
        commondir = git_dir / "commondir"
        if commondir.is_file():
            common = (git_dir / commondir.read_text(encoding="utf-8").strip()).resolve()
        return git_dir, common
    except OSError:
        return None


def _git_directory(package_dir: Path) -> tuple[Path, Path] | None:
    for directory in (package_dir, *package_dir.parents):
        marker = directory / ".git"
        try:
            if not marker.exists():
                continue
        except OSError:
            return None
        resolved = _git_directory_from_marker(marker)
        if resolved is not None:
            return resolved
    return None


def _ref_value(git_dir: Path, common_dir: Path, ref: str) -> str | None:
    for directory in (git_dir, common_dir):
        try:
            value = (directory / ref).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if value:
            return value
    try:
        packed = (common_dir / "packed-refs").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in packed:
        if line and not line.startswith("#") and not line.startswith("^"):
            value, separator, packed_ref = line.partition(" ")
            if separator and packed_ref == ref:
                return value
    return None


def _checkout_revision_from_dirs(git_dir: Path, common_dir: Path) -> str | None:
    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if head.startswith("ref: "):
        return _ref_value(git_dir, common_dir, head[5:].strip())
    return head or None


def _checkout_revision(package_dir: Path) -> str | None:
    directories = _git_directory(package_dir)
    if directories is None:
        return None
    return _checkout_revision_from_dirs(*directories)


def source_revision(package_file: str | Path) -> str | None:
    """Return the checkout revision, or a bounded installed-source fingerprint."""
    package_dir = Path(package_file).resolve().parent
    for directory in (package_dir, *package_dir.parents):
        marker = directory / ".git"
        if marker.exists():
            directories = _git_directory_from_marker(marker)
            if directories is None:
                return _checkout_revision(package_dir)
            return _checkout_revision_from_dirs(*directories)
    try:
        digest = hashlib.sha256()
        for count, path in enumerate(package_dir.rglob("*.py")):
            if count >= 512:
                break
            stat = path.stat()
            digest.update(str(path.relative_to(package_dir)).encode())
            digest.update(f"{stat.st_mtime_ns}:{stat.st_size}".encode())
        # shortcut: 512 files, enough for an installed package and bounded so a
        # damaged or hostile tree cannot make polling expensive.
        return digest.hexdigest()
    except OSError:
        return None


class UpdateChecker:
    """Poll the imported package revision and report each distinct change."""

    def __init__(
        self,
        package_file: str | Path,
        on_update: Callable[[str, str], Awaitable[None]],
        *,
        interval: float = CHECK_INTERVAL_SECONDS,
        read_revision: Callable[[str | Path], str | None] = source_revision,
        defer_initial: bool = False,
    ) -> None:
        self._package_file = package_file
        self._on_update: Callable[[str, str], Awaitable[None]] | None = on_update
        self._interval = interval
        self._read_revision = read_revision
        self._initial = None if defer_initial else read_revision(package_file)
        self._task: asyncio.Task[None] | None = None
        self._last_seen = self._initial

    def start(self) -> None:
        loop = asyncio.get_running_loop()
        if (
            self._task is None
            or self._task.done()
            or self._task.get_loop() is not loop
        ):
            self._task = asyncio.create_task(self._run())

    async def close(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)
        self._task = None

    async def tick(self) -> bool:
        """Check once; this seam lets tests trigger a check without sleeping."""
        try:
            current = await asyncio.to_thread(self._read_revision, self._package_file)
        except (OSError, ValueError):
            return False
        if self._last_seen is None:
            self._initial = self._last_seen = current
            return False
        if current is None or current == self._last_seen or current == self._initial:
            return False
        old = self._initial
        self._last_seen = current
        on_update = self._on_update
        if on_update is not None:
            await on_update(old, current)
        return True

    async def _run(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                _LOGGER.exception("update notice subscriber failed")
            await asyncio.sleep(self._interval)


class ProcessUpdateMonitor:
    """One process-owned checker shared by all visible surfaces."""

    def __init__(self, package_file: str | Path) -> None:
        self._subscribers: set[weakref.ReferenceType[Callable[[str, str], Awaitable[None]]]] = set()
        self._notice: tuple[str, str] | None = None
        self._checker = UpdateChecker(package_file, self._publish, defer_initial=True)

    def subscribe(self, callback: Callable[[str, str], Awaitable[None]]) -> Callable[[], None]:
        reference = (
            weakref.WeakMethod(callback)
            if hasattr(callback, "__self__")
            else weakref.ref(callback)
        )
        self._subscribers.add(reference)

        def unsubscribe() -> None:
            self._subscribers.discard(reference)

        return unsubscribe

    @property
    def current(self) -> tuple[str, str] | None:
        return self._notice

    def start(self) -> None:
        self._checker.start()

    async def close(self) -> None:
        await self._checker.close()
        self._subscribers.clear()

    async def tick(self) -> bool:
        return await self._checker.tick()

    async def _publish(self, old: str, new: str) -> None:
        self._notice = (old, new)
        for reference in tuple(self._subscribers):
            callback = reference()
            if callback is None:
                self._subscribers.discard(reference)
                continue
            try:
                await callback(old, new)
            except Exception:
                _LOGGER.exception("update notice subscriber failed")


_process_monitor: ProcessUpdateMonitor | None = None


def process_update_monitor(package_file: str | Path) -> ProcessUpdateMonitor:
    """Return the single monitor for this interpreter process."""
    global _process_monitor
    if _process_monitor is None:
        _process_monitor = ProcessUpdateMonitor(package_file)
    return _process_monitor


def subscribe_tui_update_notice(app: Any) -> None:
    """Connect the process monitor to the TUI without coupling it to TUI imports."""
    import zeta

    package_file = zeta.__file__ or ""
    app_ref = weakref.ref(app)

    async def handle_update(old_revision: str, new_revision: str) -> None:
        # capture the app weakly so a publish in flight cannot keep a closed TUI
        # alive across close() + refcount cleanup (its only strong ref is
        # app._update_notice_callback, which close() nulls).
        app = app_ref()
        if app is None:
            return
        app._invalidate_prompt()
        observer_host = app.observer_host
        if observer_host is None:
            return
        # Do not keep the app alive while an unrelated observer may wait.
        del app
        await observer_host.publish_update(old_revision, new_revision)

    app._update_notice_callback = handle_update
    process_update_monitor(package_file).subscribe(handle_update)


def start_tui_update_notice() -> None:
    import zeta

    process_update_monitor(zeta.__file__ or "").start()
