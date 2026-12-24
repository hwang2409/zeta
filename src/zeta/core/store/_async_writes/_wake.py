"""Durable wake occurrence commands and their status-fence ordering."""

from dataclasses import dataclass
from typing import Any

from ._command import _StoreMutationCommand


@dataclass(frozen=True, slots=True, kw_only=True)
class _AppendWakeStartCommand(_StoreMutationCommand):
    data: dict[str, Any]
    turn_id: str | None

    def apply(self, store: Any) -> Any:
        with store._append_lock():
            return store._append_row_unlocked("warning", self.data, entry_id=self.turn_id)


def _occurrence_fence(store):
    from ....mesh_status.store import status_transaction

    lease = store._storage_lease
    return status_transaction(lease.home, lease.observed_epoch, pinned_fd=lease.directory_fd)


def _wake_notification_rows(store, ids, state, expected):
    from ....mesh_status.occurrence import notification_transition
    from ....protocol.types import Message, MessageRole

    records = []
    for key in sorted(set(ids)):
        row = store._delivery_fold.wake_notifications.get(key)
        if row is None or row["retry_state"] not in expected or row["retry_state"] == state:
            continue
        updated = row | {"retry_state": state}
        notification_transition(row, updated)
        records.append(updated)
    if not records:
        return []
    message = Message(MessageRole.SYSTEM, metadata={"zeta.step_delivery": {"wake_retry": records}})
    return [("message", {"message": message.to_dict()})]


@dataclass(frozen=True, slots=True, kw_only=True)
class _WakeNotificationStateCommand(_StoreMutationCommand):
    ids: tuple[str, ...]
    state: str
    expected: frozenset[str]
    origin: str | None = None

    def apply(self, store: Any) -> None:
        from ....authority import wire as w

        with _occurrence_fence(store), store._append_lock():
            fold = store._delivery_fold
            if self.state == "runnable":
                for key in self.ids:
                    owner = fold.wake_notifications.get(key)
                    w.require(owner is not None and (self.origin is None or owner["origin_turn_id"] == self.origin)
                              and owner["retry_state"] in self.expected, "wake_source_unavailable")
                    if owner["retry_state"] == "waiting":
                        w.require(owner["origin_turn_id"] in fold.wake_retry_allowed, "wake_source_unavailable")
            if rows := _wake_notification_rows(store, self.ids, self.state, self.expected):
                store._append_many_unlocked(rows)


@dataclass(frozen=True, slots=True, kw_only=True)
class _RecoverWakeOccurrencesCommand(_StoreMutationCommand):
    def apply(self, store: Any) -> None:
        from ....authority import wire as w
        from ....mesh_status.occurrence import STATES, settlement

        with _occurrence_fence(store), store._append_lock():
            fold = store._delivery_fold
            rows = []
            if fold.has_split_wake_terminal():
                binding, terminal, end = fold.wake_binding, fold.wake_terminal, fold.last_turn_end
                tip = store.entry(store._resident_rows.rows[-1])
                w.require(binding is not None, "wake_source_unavailable")
                turn_id = binding["turn_id"]
                if end is not None and end.data["turn_id"] == turn_id:
                    w.require(tip.id == end.id and (terminal is None or terminal["turn_id"] != turn_id),
                              "wake_source_unavailable")
                    rows.append(("wake_occurrence", {"op": "terminal", "turn_id": turn_id,
                                                     "state": STATES[end.data["reason"]]}))
                else:
                    # The closed failed state cannot distinguish error/disconnect.
                    # Current writers always leave the exact turn_end first.
                    reasons = {"completed": "completed", "cancelled": "user_stop"}
                    w.require(terminal is not None and terminal["turn_id"] == turn_id
                              and terminal["state"] in reasons
                              and tip.type == "wake_occurrence" and tip.data == {
                                  "op": "terminal", "turn_id": turn_id, "state": terminal["state"],
                              }, "wake_source_unavailable")
                    rows.append(("turn_end", {"turn_id": turn_id, "reason": reasons[terminal["state"]]}))
            for key, owner in fold.wake_notifications.items():
                state, turn_id = owner["retry_state"], owner["origin_turn_id"]
                if state in {"completed", "failed", "cancelled"}:
                    rows.append(("wake_occurrence", settlement(turn_id, "notification", key, state)))
                elif state == "reserved":
                    rows.extend(_wake_notification_rows(store, (key,), "cancelled", {"reserved"}))
                    rows.append(("wake_occurrence", settlement(turn_id, "notification", key, "cancelled")))
            if rows:
                store._append_many_unlocked(rows)


@dataclass(frozen=True, slots=True, kw_only=True)
class _BeginWakeOccurrenceCommand(_StoreMutationCommand):
    row: dict[str, Any]
    ordinary: bool = False

    def apply(self, store: Any) -> None:
        with _occurrence_fence(store), store._append_lock():
            before = store._delivery_fold.wake_binding
            if before == self.row:
                return
            from ....mesh_status.occurrence import settlement

            fold = store._delivery_fold
            rows = []
            if self.ordinary or self.row["request_source"] in {"local", "imessage", "web"}:
                cancelled = [key for key, owner in fold.wake_notifications.items()
                             if owner["retry_state"] in {"waiting", "reserved"}]
                rows.extend(_wake_notification_rows(store, cancelled, "cancelled", {"waiting", "reserved"}))
                rows.extend(("wake_occurrence", settlement(fold.wake_notifications[key]["origin_turn_id"],
                                                           "notification", key, "cancelled")) for key in cancelled)
            store._append_many_unlocked([*rows, ("wake_occurrence", self.row)])


@dataclass(frozen=True, slots=True, kw_only=True)
class _AppendTurnEndCommand(_StoreMutationCommand):
    data: dict[str, Any]
    inbox_message_ids: tuple[str, ...]
    notification_retry: bool = False
    retry_batch: Any = None

    def apply(self, store: Any) -> None:
        binding = store._delivery_fold.wake_binding
        if binding is not None and binding["turn_id"] == self.data["turn_id"]:
            from ....mesh_status.occurrence import STATES

            with _occurrence_fence(store), store._append_lock():
                terminal = {"op": "terminal", "turn_id": self.data["turn_id"], "state": STATES[self.data["reason"]]}
                if (previous := store._delivery_fold.wake_result) is not None and previous["turn_id"] == terminal["turn_id"]:
                    from ...checkpoints import ConversationIntegrityError

                    if previous["state"] != terminal["state"]:
                        raise ConversationIntegrityError("occurrence_conflict")
                    return
                from ....mesh_status.occurrence import settlement

                fold = store._delivery_fold
                batch = self.retry_batch
                owned = {key: owner for key, owner in fold.wake_notifications.items()
                         if owner["origin_turn_id"] == terminal["turn_id"] or (
                             batch is not None and key in batch.ids and owner["origin_turn_id"] == batch.origin
                             and owner["retry_state"] == "runnable"
                         )}
                rows = []
                failed = terminal["state"] == "failed"
                for key, owner in owned.items():
                    origin, state = owner["origin_turn_id"], owner["retry_state"]
                    if failed and state == "runnable":
                        result = "waiting" if self.notification_retry and (
                            origin == terminal["turn_id"] or origin in fold.wake_retry_allowed
                        ) else "failed"
                    elif state == "reserved" or not failed and state in {"runnable", "waiting"}:
                        result = "cancelled"
                    else:
                        continue
                    rows.extend(_wake_notification_rows(store, (key,), result, {state}))
                    if result != "waiting":
                        rows.append(("wake_occurrence", settlement(origin, "notification", key, result)))
                store._append_many_unlocked([*rows, *self.rows(), ("wake_occurrence", terminal)])
            return
        if not self.inbox_message_ids:
            store._append_row("turn_end", self.data)
            return
        store.append_many(self.rows())

    def rows(self):
        if not self.inbox_message_ids:
            return [("turn_end", self.data)]
        return [
            ("warning", {
                "kind": "turn_inbox_delivery",
                "message": "inbox delivery completed by this turn",
                "turn_id": self.data["turn_id"],
                "message_ids": list(self.inbox_message_ids),
            }),
            ("turn_end", self.data),
        ]
