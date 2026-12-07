"""Conversation-store lifetime and refresh operations."""

from __future__ import annotations

from typing import Self

from ...storage_format import release_now
from ..checkpoints import ConversationIntegrityError
from ..checkpoints.mutation import unregister_conversation_target
from ._history_rebuild import settle_history_rebuild


class StoreLifecycleMixin:
    """Close, refresh, and context-manage one conversation store."""

    def close(self) -> None:
        """Drain durable writers, then release this store's activity leases."""
        self.on_entries_installed = None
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
                self._load_session_state()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
