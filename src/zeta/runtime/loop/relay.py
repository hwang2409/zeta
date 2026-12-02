"""Bind relay presence to the registered top-level session."""
from __future__ import annotations

import logging

from ...project_inbox import ProjectInbox
from ...relay.bridge import RelayBridge, RelayNotice


class RelayMixin:
    _relay_bridge: RelayBridge | None = None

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

    def _notice_relay(self, notice: RelayNotice) -> None:
        logging.getLogger(__name__).info("relay session notice: %s", notice)

    async def _close_relay(self) -> None:
        if self._relay_bridge is not None:
            await self._relay_bridge.aclose()
