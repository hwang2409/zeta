"""Bind relay presence to the registered top-level session."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence

from ...core.session import (
    SessionError,
    SessionManager,
    SessionMetadata,
    persist_metadata_change,
)
from ...project_inbox import ProjectInbox
from ...protocol.types import StreamEvent, StreamEventType, TextContent, harness_notice
from ...relay.address import (
    canonical_relay_assignment_senders,
    format_relay_assignment_senders,
)
from ...relay.bridge import RelayBridge, RelayNotice, RelayPersistenceError
from ...storage_format import StorageFeature, StorageFormatError, feature_enabled

_RELAY_AUTHORITY_USAGE = "usage: /relay-authority [set <address>...|clear]"

_NOTICE_TEXT = {
    "revoked": "access was revoked; ask henry to check machine enrollment",
    "import_degraded": "cannot import a message into the inbox; retrying without acknowledging it",
    "rejoined": "joined again after the previous relay authorization expired",
}


class RelayMixin:
    mesh_status_owner = None
    _relay_bridge: RelayBridge | None = None
    _relay_notice_task: asyncio.Task[None] | None = None

    _relay_session: tuple[SessionManager, SessionMetadata] | None = None
    _relay_claimed = False
    _durable_relay = False
    _relay_transport: object | None = None
    _relay_state_callback: Callable[[], None] | None = None

    def configure_relay(
        self, manager: SessionManager, metadata: SessionMetadata, *, durable: bool,
    ) -> None:
        self._relay_session = (manager, metadata)
        self._durable_relay = durable
        self._relay_metadata_lock = asyncio.Lock()

    def configure_mesh_status(self, manager, metadata):
        from ...mesh_status.runtime import StatusOwner

        if feature_enabled(manager.observed_storage_epoch, StorageFeature.MESH_STATUS):
            self.mesh_status_owner = StatusOwner(
                self, manager.home, manager.observed_storage_epoch, metadata, tui=manager._owner_surface == "tui")

    @property
    def relay_assignment_senders(self) -> tuple[str, ...]:
        if self._relay_session is None:
            return ()
        manager, metadata = self._relay_session
        if not feature_enabled(manager.observed_storage_epoch, StorageFeature.RELAY_ASSIGNMENT_SENDERS):
            return ()
        return metadata.relay_assignment_senders

    async def set_relay_assignment_senders(
        self, senders: Sequence[str]
    ) -> tuple[tuple[str, ...], str | None]:
        canonical = canonical_relay_assignment_senders(senders)
        if self._relay_session is None or self.tool_registry.project_registry is None:
            raise SessionError("relay authority requires a top-level project session")
        manager, metadata = self._relay_session
        if not metadata.project_id or metadata.parent_session_id is not None:
            raise SessionError("relay authority requires a top-level project session")
        async with self._relay_metadata_lock:
            warning = await persist_metadata_change(
                manager,
                metadata,
                lambda candidate: manager.set_relay_assignment_senders(candidate, canonical),
            )
        return metadata.relay_assignment_senders, warning

    async def slash_relay_authority(self, args: str) -> str:
        tokens = args.split()
        if not tokens:
            return f"relay assignment senders: {format_relay_assignment_senders(self.relay_assignment_senders)}"
        verb = tokens[0]
        if verb == "clear":
            if len(tokens) != 1:
                return _RELAY_AUTHORITY_USAGE
            requested: tuple[str, ...] = ()
        elif verb == "set":
            if len(tokens) < 2:
                return _RELAY_AUTHORITY_USAGE
            requested = tuple(tokens[1:])
        else:
            return _RELAY_AUTHORITY_USAGE
        try:
            updated, warning = await self.set_relay_assignment_senders(requested)
        except StorageFormatError as exc:
            return str(exc)
        except SessionError as exc:
            if "top-level project session" in str(exc):
                return str(exc)
            return "cannot save relay assignment senders"
        except ValueError as exc:
            return f"invalid relay assignment senders: {exc}"
        except OSError:
            return "cannot save relay assignment senders"
        text = f"relay assignment senders: {format_relay_assignment_senders(updated)}"
        return f"{text}\n{warning}" if warning is not None else text

    async def _save_relay_address(self, address: str | None) -> None:
        assert self._relay_session is not None
        manager, metadata = self._relay_session
        async with self._relay_metadata_lock:
            try:
                await persist_metadata_change(
                    manager, metadata, lambda candidate: manager.set_relay_address(candidate, address),
                )
            except (SessionError, OSError):
                raise RelayPersistenceError("cannot save relay presence") from None

    async def _activate_relay(self) -> None:
        if self.mesh_status_owner is not None:
            await self.mesh_status_owner.start()
        if not self._durable_relay or self._relay_session is None:
            return
        manager, metadata = self._relay_session
        if self.tool_registry.project_registry is None or metadata.project_id is None or self.agent_depth:
            return
        controls = feature_enabled(manager.observed_storage_epoch, StorageFeature.MESH_CONTROL_DISPATCH)
        if (controls or metadata.relay_address is not None) and self._claim_relay():
            bridge = self.relay_bridge
            if controls:
                bridge.start_control_recovery()
            if metadata.relay_address is not None:
                await bridge.restore(metadata.relay_address)

    def _claim_relay(self) -> bool:
        if not self._relay_claimed:
            self._relay_claimed = self.store.execution_lease.claim_relay(self)
        return self._relay_claimed

    def relay_status(self) -> dict[str, str | None] | None:
        if self._relay_bridge is not None:
            return self._relay_bridge.status()
        if self._durable_relay and self._relay_session is not None and (address := self._relay_session[1].relay_address):
            reason = (
                "project registry is unavailable"
                if self.tool_registry.project_registry is None
                else "another runtime owns relay presence for this session"
            )
            return {"state": "degraded", "address": address, "last_error": reason}
        return None

    @property
    def relay_bridge(self) -> RelayBridge:
        projects = self.tool_registry.project_registry
        project_id = self.tool_registry.project_id
        if self._closed or self.agent_depth > 0 or projects is None or project_id is None:
            raise RuntimeError("relay requires an open top-level project session")
        if self._relay_bridge is None:
            if not self._claim_relay():
                raise RuntimeError("another runtime owns relay presence for this session")
            home = projects.root.parent
            extra = (
                {"transport": self._relay_transport}
                if self._relay_transport is not None
                else {}
            )
            from ...orchestrator_launcher.custody import enabled as control_enabled
            from ...orchestrator_launcher.recovery import recover

            self._relay_bridge = RelayBridge(
                home, ProjectInbox(projects, sessions_root=home / "sessions"),
                project_id=project_id, session_id=self.store.session_id,
                notify=self.notify_project_inbox_publication, notice=self._notice_relay,
                save_address=self._save_relay_address if self._durable_relay else None,
                start_task=self._create_task,
                on_state_change=self._relay_state_callback,
                recover_control=(lambda: recover(home, self)) if control_enabled(projects.observed_storage_epoch) else None,
                **extra,  # type: ignore[arg-type]
            )
        return self._relay_bridge

    def _notice_relay(self, notice: RelayNotice) -> None:
        previous = self._relay_notice_task

        async def publish() -> None:
            if previous is not None:
                await previous
            message = harness_notice("relay", _NOTICE_TEXT[notice], event="relay_status")
            try:
                entry = await self._append_turn_message(message)
            except Exception:  # noqa: BLE001 - a notice must not abort session shutdown
                logging.getLogger(__name__).warning("could not persist relay notice: %s", notice)
                return
            text = "\n".join(block.text for block in message.content if isinstance(block, TextContent))
            self._publish_background_event(StreamEvent(
                StreamEventType.AGENT_NOTIFICATION,
                data={"kind": "harness_notice", "notification_id": entry.id, "text": text},
                row_seq=entry.seq,
            ))

        self._relay_notice_task = self._create_task(publish())
        if self.mesh_status_owner is not None:
            self.mesh_status_owner.changed()

    async def _close_relay(self) -> None:
        try:
            if self.mesh_status_owner is not None:
                await self.mesh_status_owner.close()
            if self._relay_bridge is not None:
                await self._relay_bridge.aclose()
            if self._relay_notice_task is not None:
                await self._relay_notice_task
        finally:
            if self._relay_claimed:
                self.store.execution_lease.release_relay(self)
                self._relay_claimed = False
