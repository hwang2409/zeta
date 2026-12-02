"""Bind relay presence to the registered top-level session."""
from __future__ import annotations

import asyncio
import logging

from ...project_inbox import ProjectInbox
from ...protocol.types import StreamEvent, StreamEventType, TextContent, harness_notice
from ...relay.bridge import RelayBridge, RelayNotice

_NOTICE_TEXT = {
    "revoked": "access was revoked; ask henry to check machine enrollment",
    "import_degraded": "cannot import a message into the inbox; retrying without acknowledging it",
    "rejoined": "joined again after the previous relay authorization expired",
}


class RelayMixin:
    _relay_bridge: RelayBridge | None = None
    _relay_notice_task: asyncio.Task[None] | None = None

    @property
    def relay_bridge(self) -> RelayBridge:
        projects = self.tool_registry.project_registry
        project_id = self.tool_registry.project_id
        if self._closed or self.agent_depth > 0 or projects is None or project_id is None:
            raise RuntimeError("relay requires an open top-level project session")
        if self._relay_bridge is None:
            home = projects.root.parent
            self._relay_bridge = RelayBridge(
                home, ProjectInbox(projects, sessions_root=home / "sessions"),
                project_id=project_id, session_id=self.store.session_id,
                notify=self.notify_project_inbox_publication, notice=self._notice_relay,
                start_task=self._create_task,
            )
        return self._relay_bridge

    def _get_relay_bridge(self) -> RelayBridge:
        return self.relay_bridge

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
        if self._relay_bridge is not None:
            await self._relay_bridge.aclose()
        if self._relay_notice_task is not None:
            await self._relay_notice_task
