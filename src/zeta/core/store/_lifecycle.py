"""Conversation-store lifetime and refresh operations."""

from __future__ import annotations

import asyncio
from typing import Self

from ...storage_format import release_now
from ..checkpoints import ConversationIntegrityError
from ..checkpoints.mutation import unregister_conversation_target
from ._history_rebuild import settle_history_rebuild


class StoreLifecycleMixin:
    """Close, refresh, and context-manage one conversation store."""

    def close(self) -> None:
        """Drain durable writers, then release this store's activity leases."""
        if getattr(self, "_history_index_owner", False):
            settle_history_rebuild(self)
        if self._drain_durable_writes_for_close():
            if getattr(self, "_history_index_owner", False):
                self._catch_up_history_index_at_close()
                self._history_index.close()
            unregister_conversation_target(self)
            if self._runtime_lease is not None:
                self._runtime_lease.close()
            self.directory_fd = -1
            release_now(self._release_lease)

    def release_durable_writer(self) -> None:
        """Drain and close any cached persistent writer without closing this store."""
        with self._durable_write_condition:
            while self._durable_writes_in_flight:
                self._durable_write_condition.wait()
            writer = self._durable_writer
            self._durable_writer = None
        if writer is not None:
            writer.close()

    def _catch_up_history_index_at_close(self) -> None:
        """Index the rows an on-loop append left out, so the next open stays warm.

        Runs after durable writes drained and before the index and directory
        close. It never runs SQLite on the loop and never rebuilds: it appends
        only the missed suffix, and only when the resident rows are exactly the
        transcript the facts describe.
        """
        if self._read_only or self._history_index.available:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            return
        try:
            facts = self._history_index_facts()
            if (
                (facts["st_dev"], facts["st_ino"], facts["ctime_ns"]) != self._log_identity
                or facts["byte_boundary"] != self._log_offset
                or facts["mtime_ns"] != self._log_mtime_ns
            ):
                return
            self._history_index.catch_up_validated(facts, self._resident_rows.lazy_branch())
        except Exception:  # noqa: BLE001, S110 -- derived state never fails close
            pass

    def refresh(self) -> None:
        """Reload durable state without acquiring ownership of the session."""
        if self._closed:
            raise ConversationIntegrityError("conversation store is closed")
        if self._read_only:
            if self._observer_snapshot:
                self._sync_observer_snapshot()
            else:
                self._load()
            self._load_session_state()
        else:
            with self._append_lock():
                self._load_session_state_with_live_lifecycle()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
