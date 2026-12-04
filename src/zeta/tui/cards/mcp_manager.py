"""View/controller model for the full-screen MCP manager."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from .. import overlay, theme

if TYPE_CHECKING:
    from ...mcp.management import ManagedServer, MCPManagementService
    from ...mcp.oauth_store import PublicCredentialStoreError

_CONNECTED_STATUSES = frozenset({"mounted", "connected"})
_AUTH_ERROR_STATES = frozenset({"unauthorized", "expired", "refresh-failed"})
_ERROR_STATUSES = frozenset({"degraded", "failed", "timed-out", "malformed"})
_GLYPH_STYLES = {
    "●": theme.SUCCESS,
    "×": theme.ERROR,
    "!": theme.ERROR,
}
_UP_KEYS = frozenset({"up", "k"})
_DOWN_KEYS = frozenset({"down", "j"})


@dataclass(frozen=True, slots=True)
class MCPAddDraft:
    """Secret-safe values collected by the add wizard."""

    name: str
    scope: Literal["user", "project"]
    transport: Literal["stdio", "streamable-http"]
    command: str | None = None
    args: tuple[str, ...] = ()
    url: str | None = None
    oauth: bool = False
    env_refs: dict[str, str] = field(default_factory=dict)
    header_refs: dict[str, str] = field(default_factory=dict)


class MCPManager:
    """Interactive manager state shared by prompt-toolkit bindings and tests."""

    def __init__(self, service: MCPManagementService) -> None:
        self.service = service
        self.selected = 0
        self.details = False
        self.wizard_active = False
        self._pending_remove: str | None = None
        self.last_result: object | None = None
        self.credential_store_error: PublicCredentialStoreError | None = None
        self._entries: tuple[ManagedServer, ...] = ()
        self._all_entries: tuple[ManagedServer, ...] = ()

    def _set_entries(self, entries: tuple[ManagedServer, ...]) -> None:
        self._all_entries = entries
        effective = {item.name: item for item in entries}
        self._entries = tuple(effective.values())

    async def refresh(self) -> None:
        self._set_entries((await self.service.view()).entries)

    @property
    def entries(self) -> tuple[ManagedServer, ...]:
        return self._entries

    def _selected(self) -> ManagedServer | None:
        entries = self.entries
        if not entries:
            self.selected = 0
            return None
        self.selected = min(self.selected, len(entries) - 1)
        return entries[self.selected]

    @staticmethod
    def glyph(item: ManagedServer) -> str:
        if not item.enabled:
            return "○"
        if not item.trusted:
            return "◌"
        if item.status in _CONNECTED_STATUSES:
            return "●"
        if item.auth in _AUTH_ERROR_STATES:
            return "!"
        if item.status in _ERROR_STATUSES:
            return "×"
        return "!"

    _COLUMNS = (
        "    name                 scope    transport        auth          tools status"
    )

    def _glyph_style(self, item: ManagedServer) -> str:
        return _GLYPH_STYLES.get(self.glyph(item), theme.DIM)

    def _entry_line(self, index: int, item: ManagedServer) -> overlay.FragmentLine:
        glyph = self.glyph(item)
        transport = str(item.config.get("transport", "unknown"))
        return overlay.row(
            [
                (_GLYPH_STYLES.get(glyph, theme.DIM), glyph),
                (
                    theme.BODY,
                    (
                        f" {item.name:<20} {item.scope:<8} "
                        f"{transport:<16} {item.auth:<13} "
                        f"{item.tool_count:<5} {item.status}"
                    ),
                ),
            ],
            selected=index == self.selected,
        )

    def render(self) -> list[overlay.FragmentLine]:
        item = self._selected()
        lines: list[overlay.FragmentLine] = [
            overlay.title("MCP servers"),
            overlay.rule(),
            overlay.hint(self._COLUMNS),
        ]
        entries = self.entries
        if not entries:
            lines.append(overlay.hint("(none)"))
        for index, entry in enumerate(entries):
            lines.append(self._entry_line(index, entry))
        if self.details and item is not None:
            lines.append(overlay.blank())
            lines.append([overlay.label(f"details: {item.name}")])
            for detail in str(item.as_json()).splitlines() or [""]:
                lines.append([overlay.value(detail)])
        if self.wizard_active:
            lines.append(overlay.blank())
            lines.append(
                overlay.hint(
                    "add wizard: choose stdio or HTTP and user or project scope"
                )
            )
            lines.append(
                overlay.hint(
                    "secrets use env references, e.g. API_KEY ← $LINEAR_API_KEY"
                )
            )
        if self.last_result is not None:
            lines.append(overlay.blank())
            for result in str(self.last_result).splitlines() or [""]:
                lines.append([overlay.value(result)])
        lines.append(overlay.rule())
        lines.append(
            overlay.hint(
                "↑/↓ select · enter details · a add · e enable/disable · t test"
            )
        )
        lines.append(
            overlay.hint("l login · o logout · d remove · T trust/untrust · esc close")
        )
        return lines

    async def add(self, draft: MCPAddDraft) -> ManagedServer:
        self.wizard_active = False
        env = {name: f"${{{reference}}}" for name, reference in draft.env_refs.items()}
        headers = {
            name: f"${{{reference}}}" for name, reference in draft.header_refs.items()
        }
        if draft.transport == "stdio":
            view = await self.service.add(
                draft.name,
                scope=draft.scope,
                command=draft.command,
                args=draft.args,
                env=env,
            )
        else:
            view = await self.service.add(
                draft.name,
                scope=draft.scope,
                url=draft.url,
                oauth=draft.oauth,
                env=env,
                headers=headers,
            )
        self._set_entries(view.entries)
        return next(
            item
            for item in view.entries
            if item.name == draft.name and item.scope == draft.scope
        )

    async def finish_add(self, draft: MCPAddDraft) -> ManagedServer:
        return await self.add(draft)

    async def dispatch(self, key: str) -> object | None:
        await self.refresh()
        if key == "a":
            self.wizard_active = True
            return None
        if key in _UP_KEYS:
            self.selected = max(0, self.selected - 1)
            return None
        if key in _DOWN_KEYS:
            self.selected = min(max(0, len(self.entries) - 1), self.selected + 1)
            return None
        item = self._selected()
        if item is None:
            return None
        if key == "enter":
            self.details = not self.details
            return None
        if key == "e":
            view = await self.service.set_enabled(
                item.name, scope=item.scope, enabled=not item.enabled
            )
            self._set_entries(view.entries)
            self.last_result = next(
                value
                for value in view.entries
                if value.name == item.name and value.scope == item.scope
            )
        elif key == "d":
            unshadows = item.scope == "project" and any(
                candidate.name == item.name
                for candidate in self._all_entries
                if candidate.scope == "user"
            )
            if unshadows and self._pending_remove != item.name:
                self._pending_remove = item.name
                self.last_result = (
                    "removing this project definition will unshadow the user definition; "
                    "press d again to confirm"
                )
                return self.last_result
            self._set_entries(
                (await self.service.remove(item.name, scope=item.scope)).entries
            )
            self._pending_remove = None
            self.last_result = "removed"
        elif key == "t":
            self.last_result = await self.service.test(item.name, scope=item.scope)
        elif key == "l":
            await self.service.login(item.name, scope=item.scope)
            self.credential_store_error = None
            self._set_entries((await self.service.refresh_credentials()).entries)
            self.last_result = f"authorized {item.name}."
        elif key == "o":
            await self.service.logout(item.name, scope=item.scope)
            await self.refresh()
            self.credential_store_error = None
            self.last_result = f"logged out {item.name}."
        elif key == "T":
            view = await self.service.set_trusted(item.name, trusted=not item.trusted)
            self._set_entries(view.entries)
            self.last_result = next(
                value
                for value in view.entries
                if value.name == item.name and value.scope == item.scope
            )
        else:
            raise ValueError(f"unknown MCP manager key: {key}")
        return self.last_result


__all__ = ["MCPAddDraft", "MCPManager"]
