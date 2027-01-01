"""Durable session-state publication, and the one owner of a store's child markers.

Every write of the marker map (``agent_children`` in ``session_state.json``) goes through ``ChildMarkers``. Markers are replaced, never mutated,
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
import logging
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from ...storage_format import WriterLease
from ..agent_state import (
    _apply_agent_state,
    _parse_agent_state,
    _session_state_mutations,
)
from ..checkpoints import ConversationIntegrityError
from ..session_files import write_session_file
from ..todo import TodoItem, parse_todo_items

Marker = dict[str, Any]


def parse_session_state(
    value: object,
    state_path: Path,
    known_markers: Mapping[str, Marker] | None = None,
) -> tuple[str, list[TodoItem], bool, dict[str, Any]]:
    """Validate one decoded ``session_state.json``: bash cwd, todos, dismissal, agent state.

    The one parser for this file: stores and the child todo source both use it.
    """

    bash_cwd = value.get("bash_cwd") if isinstance(value, dict) else None
    if type(bash_cwd) is not str or not bash_cwd:
        raise ConversationIntegrityError(
            f"session state bash cwd is invalid: {state_path}"
        )
    try:
        todo_items = parse_todo_items(value.get("todo_items", []))
    except ValueError as exc:
        raise ConversationIntegrityError(
            f"session state todo list is invalid: {state_path}"
        ) from exc
    agent_state = _parse_agent_state(value, state_path, known_markers)
    todo_dismissed = value.get("todo_dismissed", False)
    if type(todo_dismissed) is not bool:
        raise ConversationIntegrityError(
            f"session state todo dismissal is invalid: {state_path}"
        )
    return bash_cwd, todo_items, todo_dismissed, agent_state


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

    __slots__ = ("_agent_children", "_deleted_since_baseline", "_dirty_agent_children", "_journal", "_undo")

    def __init__(self, *, journal: bool = False) -> None:
        self._agent_children: dict[str, Marker] = {}
        # Keys whose memory value the file does not hold yet.
        self._dirty_agent_children: set[str] = set()
        # Values before published writes that are not published yet; a failed publish restores them.
        self._undo: dict[str, Marker | None] = {}
        # A durable writer's keys changed since its last take_changes; None on other stores.
        self._journal: set[str] | None = set() if journal else None
        # Keys this copy deleted since its last ``baseline``; None before the first one.
        self._deleted_since_baseline: set[str] | None = None

    # Reads.

    def get(self, key: str) -> Marker | None:
        """Return a detached copy of one marker."""
        marker = self._agent_children.get(key)
        return None if marker is None else copy.deepcopy(marker)

    def __contains__(self, key: object) -> bool:
        return key in self._agent_children

    def snapshot(self) -> dict[str, Marker]:
        """Return a detached copy of every marker."""
        return copy.deepcopy(self._agent_children)

    def baseline(self) -> dict[str, Marker]:
        """Return the shallow map that ``install`` compares against, and start noting deletes."""
        self._deleted_since_baseline = set()
        return dict(self._agent_children)

    # Writes. A published write is followed by ``_write_session_state`` under the same lock.

    def _set(self, key: str, marker: Marker | None) -> None:
        if marker is None:
            self._agent_children.pop(key, None)
            if self._deleted_since_baseline is not None:
                self._deleted_since_baseline.add(key)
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
        merged: dict[str, Marker] = {}
        changed = [key for key in current if key not in stored]
        for key, loaded in stored.items():
            live = current.get(key)
            marker = loaded if live is None else _join(live, loaded)
            if marker is not loaded:
                self._dirty_agent_children.add(key)
            if marker is not live:
                changed.append(key)
            merged[key] = marker
        if self._journal is not None:
            self._journal.update(changed)
        self._agent_children = merged

    def note_divergence(self, owner: Mapping[str, Marker]) -> None:
        """Writer side, on first load: journal each key where the file differs from the owner's view."""
        assert self._journal is not None
        current = self._agent_children
        self._journal.update(
            key for key in owner.keys() | current.keys() if owner.get(key) != current.get(key)
        )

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
                # A key this store held at the baseline or deleted since: its delete is final.
                if key not in baseline and key not in (self._deleted_since_baseline or ()):
                    self._set(key, stored)
            else:
                joined = _join(live, stored)
                self._set(key, joined)
                if joined is not stored:
                    self._dirty_agent_children.add(key)


class SessionStatePersistenceMixin:
    """Publish session state through the stored-format writer."""

    _storage_lease: WriterLease

    def set_todo_change_sink(
        self, sink: Callable[[list[TodoItem]], None] | None
    ) -> None:
        """Attach a callback that runs after a todo replacement commits."""
        self._todo_change_sink = sink

    def set_todo_items(self, items: object) -> None:
        """Replace the session todo list in one atomic state-file update."""
        normalized = parse_todo_items(items)
        self._update_session_state(
            _todo_items=[dict(item) for item in normalized], _todo_dismissed=False
        )
        sink = getattr(self, "_todo_change_sink", None)
        if sink is not None:
            try:
                sink([dict(item) for item in normalized])
            except Exception:
                logging.getLogger(__name__).exception("todo change callback failed")

    def _update_session_state(self, **changes: Any) -> None:
        """Change session_state fields over the newest stored state, then publish.

        Another store instance (the durable writer or the resident) may have
        written other fields since this one last read the file.
        """
        with self._append_lock():
            self._load_session_state_file()
            before = {name: getattr(self, name) for name in changes}
            for name, value in changes.items():
                setattr(self, name, value)
            try:
                self._write_session_state(self.bash_cwd, self._todo_items)
            except BaseException:
                for name, value in before.items():
                    setattr(self, name, value)
                raise

    def _write_session_state(
        self,
        bash_cwd: str,
        todo_items: Iterable[TodoItem],
    ) -> None:
        state: dict[str, Any] = {"bash_cwd": bash_cwd}
        normalized_items = [dict(item) for item in todo_items]
        if normalized_items:
            state["todo_items"] = normalized_items
        if self._todo_dismissed:
            state["todo_dismissed"] = True
        dirty, children, deleted = self._child_markers.take_publish()
        _apply_agent_state(
            state,
            agent_counter=self._agent_counter,
            agent_children=children,
            agent_parent=self._agent_parent,
            agent_canceled=self._agent_canceled,
        )
        mutations = _session_state_mutations(state, deleted)
        published: list[bytes] = []

        def publish(directory_fd: int, name: str, data: bytes) -> None:
            write_session_file(directory_fd, name, data)
            published.append(data)

        try:
            output = self._storage_lease.publish_json(
                self.directory_fd, "session_state.json", mutations, publish
            )
        except BaseException:
            self._session_state_cache = None
            self._child_markers.publish_failed(dirty)
            raise
        self._child_markers.published()
        try:
            # Writes hold the session append lock, so these bytes are the file now.
            self._session_state_cache = (published[0], self._parse_session_state(output))
        except ConversationIntegrityError:
            self._session_state_cache = None
