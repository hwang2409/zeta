"""One background owner that rebuilds a store's lost history sidecar."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._store import ConversationStore


def rebuild_history_index(store: ConversationStore) -> None:
    """Rebuild the sidecar from resident rows; runs only on the rebuild thread."""
    if store._read_only:
        observer = type(store)(
            store.root_dir,
            session_id=store.session_id,
            _must_exist=True,
            _read_only=True,
            _history_index=store._history_index,
        )
        try:
            with observer._append_lock(observer=True):
                rows = observer._resident_rows
                observer._sync_history_index(rows.stream_rows(rows.rows))
        finally:
            observer.close()
        return
    writer = store._new_persistent_durable_writer()
    try:
        with writer._append_lock():
            rows = store._resident_rows
            store._sync_history_index(rows.stream_rows(rows.rows))
    finally:
        writer.close()


def _run(store: ConversationStore) -> None:
    try:
        rebuild_history_index(store)
    except Exception:  # noqa: BLE001 -- derived state; the next read schedules again
        store._history_index._mark_unavailable()
    finally:
        with store._history_rebuild_lock:
            store._history_rebuild = None


def history_index_ready(store: ConversationStore) -> bool:
    """Make the sidecar current without a full rebuild on the reader's thread.

    A writer appends only the rows the index missed. Anything more starts, or
    joins, the store's one background rebuild, and the reader answers from
    resident rows until the rebuild installs the sidecar.
    """
    index = store._history_index
    if index.available:
        return True
    with store._history_rebuild_lock:
        settled = store._history_index_owner and not store._history_rebuild_open
        if store._history_rebuild is not None or settled or store._closing or store._closed:
            return False
        if not store._read_only:
            writer = store._new_persistent_durable_writer()
            try:
                with writer._append_lock():
                    if index.catch_up_validated(
                        store._history_index_facts(),
                        store._resident_rows.lazy_branch(),
                    ):
                        return True
            finally:
                writer.close()
        if store._history_rebuild_open:
            store._history_rebuild = threading.Thread(
                target=_run,
                args=(store,),
                name=f"zeta-history-rebuild-{store.session_id}",
                daemon=True,
            )
            store._history_rebuild.start()
    return False


def join_history_index(
    store: ConversationStore, cancel: threading.Event | None = None
) -> bool:
    """Wait for the store's one rebuild instead of starting a second one."""
    if history_index_ready(store):
        return True
    rebuild = store._history_rebuild
    while rebuild is not None and rebuild.is_alive():
        if cancel is not None and cancel.is_set():
            return False
        rebuild.join(0.05)
    return history_index_ready(store)


def settle_history_rebuild(store: ConversationStore) -> None:
    """Stop scheduling rebuilds, then cancel and join the running one."""
    with store._history_rebuild_lock:
        store._history_rebuild_open = False
        rebuild = store._history_rebuild
    if rebuild is not None:
        store._history_index.cancel_rebuilds()
        rebuild.join()
