"""Bind relay presence to the registered top-level session."""
from __future__ import annotations

import asyncio
import logging

from ...core.session import (
    SessionError,
    SessionManager,
    SessionMetadata,
    persist_metadata_change,
)
from ...project_inbox import ProjectInbox
from ...protocol.types import StreamEvent, StreamEventType, TextContent, harness_notice
from ...relay.bridge import RelayBridge, RelayNotice, RelayPersistenceError

_NOTICE_TEXT = {
    "revoked": "access was revoked; ask henry to check machine enrollment",
    "import_degraded": "cannot import a message into the inbox; retrying without acknowledging it",
    "rejoined": "joined again after the previous relay authorization expired",
}


class RelayMixin:
    _relay_bridge: RelayBridge | None = None
    _relay_notice_task: asyncio.Task[None] | None = None

    _relay_session: tuple[SessionManager, SessionMetadata] | None = None
    _relay_claimed = False
    _durable_relay = False

    def configure_relay(
        self, manager: SessionManager, metadata: SessionMetadata, *, durable: bool,
    ) -> None:
        self._relay_session = (manager, metadata)
        self._durable_relay = durable
        self._relay_metadata_lock = asyncio.Lock()

    @property
    def relay_authority(self) -> str:
        return self._relay_session[1].relay_authority if self._relay_session is not None else "information"

    async def slash_relay_authority(self, args: str) -> str:
        mode = args.strip()
        if not mode:
            return f"relay authority: {self.relay_authority}"
        if mode not in {"on", "off"}:
            return "usage: /relay-authority [on|off]"
        if self._relay_session is None or self.tool_registry.project_registry is None:
            return "relay authority requires a top-level project session"
        manager, metadata = self._relay_session
        authority = "trusted_assignment" if mode == "on" else "information"
        async with self._relay_metadata_lock:
            try:
                await persist_metadata_change(
                    manager, metadata,
                    lambda candidate: manager.set_relay_authority(candidate, authority),
                )
            except (SessionError, OSError):
                return "cannot save relay authority"
        return f"relay authority: {authority}"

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
        if not self._durable_relay or self._relay_session is None:
            return
        _, metadata = self._relay_session
        if self.tool_registry.project_registry is None:
            return
        if metadata.relay_address is not None and self._claim_relay():
            await self.relay_bridge.restore(metadata.relay_address)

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
            self._relay_bridge = RelayBridge(
                home, ProjectInbox(projects, sessions_root=home / "sessions"),
                project_id=project_id, session_id=self.store.session_id,
                notify=self.notify_project_inbox_publication, notice=self._notice_relay,
                save_address=self._save_relay_address if self._durable_relay else None,
                start_task=self._create_task,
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

    async def _close_relay(self) -> None:
        try:
            if self._relay_bridge is not None:
                await self._relay_bridge.aclose()
            if self._relay_notice_task is not None:
                await self._relay_notice_task
        finally:
            if self._relay_claimed:
                self.store.execution_lease.release_relay(self)
                self._relay_claimed = False
