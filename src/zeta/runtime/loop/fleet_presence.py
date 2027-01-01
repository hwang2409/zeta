"""Shared fleet presence activation and graceful deactivation for writable root loops."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from ...fleet.presence import (
    DEFAULT_ROLE,
    FLEET_SURFACES,
    FleetPresenceError,
    FleetRootPresence,
    activate_root_presence,
    deactivate_root_presence,
)
from ..cleanup import DeferredCancellation

logger = logging.getLogger(__name__)


def _resolve_root_role(loop: Any, metadata: Any) -> str:
    explicit = getattr(loop, "runtime_role", None)
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    project_role = getattr(metadata, "project_role", None)
    if isinstance(project_role, str) and project_role.strip():
        return project_role.strip()
    return DEFAULT_ROLE


class FleetPresenceMixin:
    """Join fleet presence once a writable root runtime is active; leave before lease drop."""

    _fleet_presence: FleetRootPresence | None = None
    _fleet_presence_home: Path | None = None
    _fleet_presence_lock: asyncio.Lock | None = None

    def _fleet_lock(self) -> asyncio.Lock:
        lock = self._fleet_presence_lock
        if lock is None:
            lock = asyncio.Lock()
            self._fleet_presence_lock = lock
        return lock

    def _fleet_home_and_lease(self) -> tuple[Path, Any] | None:
        if (
            self.agent_depth != 0
            or self.parent_session_id is not None
            or self.agent_instance_id is not None
            or self.store._read_only
            or self.store._observer_snapshot
            or self.store._mutation_target
            or getattr(self.store, "_agent_parent", None) is not None
        ):
            return None
        metadata = getattr(self, "session_metadata", None)
        if metadata is not None and metadata.parent_session_id is not None:
            return None
        if self.store.root_dir.name != "sessions":
            return None
        lease = self.store._runtime_lease
        if lease is None or not lease.is_active_owned:
            return None
        if lease.owner_surface not in FLEET_SURFACES:
            return None
        return self.store.root_dir.parent, lease

    @property
    def fleet_presence(self) -> FleetRootPresence | None:
        return self._fleet_presence

    async def _activate_fleet_presence(self) -> None:
        if self._closed:
            return
        async with self._fleet_lock():
            if self._closed or self._fleet_presence is not None or self._fleet_receiver_failed:
                return
            resolved = self._fleet_home_and_lease()
            if resolved is None:
                return
            home, lease = resolved
            metadata = getattr(self, "session_metadata", None)
            project_id = (
                metadata.project_id
                if metadata is not None
                else self.root_project_id
            )
            role = _resolve_root_role(self, metadata)
            name = getattr(metadata, "name", None) if metadata is not None else None
            cwd = getattr(metadata, "cwd", None) if metadata is not None else self.store.cwd
            # The worker commits its row even if this await is cancelled (a TUI exit
            # during activation), so hold the cancel until the owner keeps the record.
            cancellation = DeferredCancellation()
            try:
                record = await cancellation.finish(asyncio.to_thread(
                    activate_root_presence,
                    home,
                    self.store.session_id,
                    execution_epoch=lease.epoch,
                    surface=lease.owner_surface,
                    project_id=project_id,
                    role=role,
                    name=name,
                    cwd=str(cwd or ""),
                ))
            except (FleetPresenceError, OSError):
                logger.warning(
                    "could not activate fleet presence for session %s",
                    self.store.session_id,
                    exc_info=True,
                )
            else:
                self._fleet_presence = record
                self._fleet_presence_home = home
                if self._closed:
                    await self._deactivate_fleet_presence_locked()
            if cancellation.cancelled:
                raise asyncio.CancelledError

    async def _deactivate_fleet_presence_locked(self) -> None:
        record = self._fleet_presence
        home = self._fleet_presence_home
        self._fleet_presence = None
        self._fleet_presence_home = None
        if record is None or home is None:
            return
        try:
            await asyncio.to_thread(
                deactivate_root_presence,
                home,
                record.session_id,
                activation_id=record.activation_id,
            )
        except (FleetPresenceError, OSError):
            logger.warning(
                "could not deactivate fleet presence for session %s",
                record.session_id,
                exc_info=True,
            )

    async def _deactivate_fleet_presence(self) -> None:
        async with self._fleet_lock():
            await self._deactivate_fleet_presence_locked()


__all__ = ["FleetPresenceMixin"]
