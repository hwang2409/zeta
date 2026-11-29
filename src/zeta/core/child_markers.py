"""The one owner of a store's child markers (``agent_children`` in ``session_state.json``).

Every write of the map goes through ``ChildMarkers``. Markers are replaced, never mutated,
so snapshots may share them. Two copies of one session's map (the owner store on the loop
and its durable writer) meet only through ``reconcile_stored`` and ``install``, which merge
per key with ``_join``:

- the file decides which keys exist on reload; a delete is final on install;
- ``turns_used`` is the maximum of both sides (the one field written in memory only);
- ``resume.account_pins`` only moves from ``pending`` to ``selected``;
- every other field is set at register and published, so the stored side wins.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

Marker = dict[str, Any]


def _join(live: Marker, stored: Marker) -> Marker:
    """Merge one key that both sides hold."""

    if live is stored or live.get("child_session_path") != stored.get("child_session_path"):
        return stored
    merged = stored
    turns = max(live.get("turns_used", 0), stored.get("turns_used", 0))
    if stored.get("turns_used") != turns:
        merged = {**merged, "turns_used": turns}
    live_resume, stored_resume = live.get("resume"), stored.get("resume")
    if (
        live_resume is not None
        and stored_resume is not None
        and live_resume.get("account_pins") == "selected"
        and stored_resume.get("account_pins") == "pending"
    ):
        merged = {**merged, "resume": live_resume}
    return merged


class ChildMarkers:
    """Running child markers of one store, with the keys its file does not hold yet."""

    __slots__ = ("_agent_children", "_dirty_agent_children", "_journal", "_undo")

    def __init__(self, *, journal: bool = False) -> None:
        self._agent_children: dict[str, Marker] = {}
        # Keys whose memory value the file does not hold yet.
        self._dirty_agent_children: set[str] = set()
        # Values before published writes that are not published yet; a failed publish restores them.
        self._undo: dict[str, Marker | None] = {}
        # A durable writer's keys changed since its last take_changes; None on other stores.
        self._journal: set[str] | None = set() if journal else None

    # Reads.

    def get(self, key: str) -> Marker | None:
        """Return the shared marker; callers must not mutate it."""
        return self._agent_children.get(key)

    def __contains__(self, key: object) -> bool:
        return key in self._agent_children

    def snapshot(self) -> dict[str, Marker]:
        """Return a detached copy of every marker."""
        return copy.deepcopy(self._agent_children)

    def baseline(self) -> dict[str, Marker]:
        """Return the shallow map that ``install`` compares against."""
        return dict(self._agent_children)

    # Writes. A published write is followed by ``_write_session_state`` under the same lock.

    def _set(self, key: str, marker: Marker | None) -> None:
        if marker is None:
            self._agent_children.pop(key, None)
        else:
            self._agent_children[key] = marker
        if self._journal is not None:
            self._journal.add(key)

    def put(self, key: str, marker: Marker) -> None:
        """Published: set one marker."""
        self._undo.setdefault(key, self._agent_children.get(key))
        self._set(key, marker)
        self._dirty_agent_children.add(key)

    def delete(self, key: str) -> bool:
        """Published: remove one marker. Return whether it existed."""
        if key not in self._agent_children:
            return False
        self._undo.setdefault(key, self._agent_children[key])
        self._set(key, None)
        return True

    def note_turns(self, key: str, turns_used: int) -> None:
        """Memory only: the next publish of this store writes it; reload and install keep the max."""
        marker = self._agent_children.get(key)
        if marker is not None and marker.get("turns_used") != turns_used:
            self._set(key, {**marker, "turns_used": turns_used})
            self._dirty_agent_children.add(key)

    # Publish protocol, used only by ``_write_session_state``.

    def take_publish(self) -> tuple[set[str], dict[str, Marker], tuple[str, ...]]:
        """Return the taken dirty keys, the markers to set, and the keys to delete."""
        dirty, self._dirty_agent_children = self._dirty_agent_children, set()
        deleted = tuple(
            key
            for key, old in self._undo.items()
            if old is not None and key not in self._agent_children
        )
        markers = {
            key: self._agent_children[key]
            for key in dirty
            if key in self._agent_children and key not in deleted
        }
        return dirty, markers, deleted

    def published(self) -> None:
        self._undo.clear()

    def publish_failed(self, dirty: set[str]) -> None:
        """Restore memory to the file's state before the failed publish."""
        for key, old in self._undo.items():
            self._set(key, old)
        self._undo.clear()
        self._dirty_agent_children |= dirty

    # Merges of the two copies.

    def reconcile_stored(self, stored: Mapping[str, Marker]) -> None:
        """Reload from the file: its keys exist; a memory-only value above it stays dirty."""
        current = self._agent_children
        merged = dict(stored)
        for key, loaded in stored.items():
            live = current.get(key)
            if live is not None:
                joined = _join(live, loaded)
                if joined is not loaded:
                    merged[key] = joined
                    self._dirty_agent_children.add(key)
        if self._journal is not None:
            self._journal.update(key for key in current if key not in merged)
            self._journal.update(key for key, marker in merged.items() if current.get(key) is not marker)
        self._agent_children = merged

    def take_changes(self) -> dict[str, Marker | None]:
        """Writer side: the keys this copy changed since the last take; None means deleted."""
        if not self._journal:
            return {}
        changes = {key: self._agent_children.get(key) for key in self._journal}
        self._journal.clear()
        return changes

    def install(self, changes: Mapping[str, Marker | None], baseline: Mapping[str, Marker]) -> None:
        """Owner side: merge a writer's changes per key; keys it did not change stay as they are."""
        for key, stored in changes.items():
            live = self._agent_children.get(key)
            if stored is None:
                self._set(key, None)
            elif live is None:
                if key not in baseline:
                    self._set(key, stored)
                # Else this store finished the child while the command ran: the delete is final.
            else:
                joined = _join(live, stored)
                self._set(key, joined)
                if joined is not stored:
                    self._dirty_agent_children.add(key)
