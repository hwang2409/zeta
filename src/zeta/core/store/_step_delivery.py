"""Durable step-delivery transactions owned by the conversation store."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from ...protocol.types import Message, MessageOrigin, MessageRole, TextContent
from ...session_incarnation import SessionOwner, current_owner
from ...storage_format import StorageFeature, feature_enabled
from ..checkpoints import ConversationEntry
from ..checkpoints.mutation import ConversationGenerationConflict
from ..child_notice import CHILD_CATEGORY, CHILD_DISPOSITION, board_only
from ..child_questions import answer_question_id
from ..delivery_tool_policy import DELIVERY_POLICY_BOUNDS
from ._delivery_fold import is_ordinary_child_update, is_waking_notification
from ._pending_prompts import PENDING_PROMPT_ID_METADATA
from ._validation import (
    AGENT_COMPLETION_NOTIFICATION_KIND,
    CHILD_HOLD_NOTIFICATION_KIND,
    CHILD_IDLE_NOTIFICATION_KIND,
    CHILD_QUESTION_NOTIFICATION_KIND,
    CHILD_QUESTION_WITHDRAWN_NOTIFICATION_KIND,
    CHILD_STALL_NOTIFICATION_KIND,
    FLEET_NOTIFICATION_KIND,
    NOTIFICATION_KINDS,
    PROJECT_INBOX_NOTIFICATION_KIND,
    TASK_EXITED_NOTIFICATION_KIND,
    validate_notification_data,
)

if TYPE_CHECKING:
    from ._store import ConversationStore

type JSONValue = (
    None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]
)
type DeliveryKind = Literal[
    "task_exit",
    "watch_result",
    "inbox",
    "fleet_message",
    "child_idle",
    "child_hold",
    "child_stall",
    "child_question",
    "child_question_close",
    "child_question_reroute",
    "question_answer_ack",
    "child_completion",
    "macro_completion",
]
type DeliverySource = Literal["prompt", "notification"]
type TerminalIntent = Literal[
    "segment_end",
    "finish_gate_wait",
    "finish_gate_timeout",
    "foreground_end",
    "idle_wake",
    "finish",
    "nudge",
]
type NotificationSelector = Callable[
    [
        "ConversationStore",
        Sequence[ConversationEntry],
        int | None,
        Callable[[Sequence[Message]], int] | None,
        bool,
    ],
    tuple[list[ConversationEntry], Message | None, bool],
]

def is_reserved_watch_notice(entry: ConversationEntry) -> bool:
    return entry.data.get("kind") == "watch_result" and entry.data["result"].get("selector") != "child"


_LOGGER = logging.getLogger(__name__)
_MUTATION_ONLY_KINDS = {
    "child_question_close",
    "child_question_reroute",
    "question_answer_ack",
}

type SettleOutcome = Literal["keep", "fold", "ack_moot"]
type LateOutcome = Literal["reroute", "keep", "ack_moot"]


class TerminalTargetSealedError(LookupError):
    """A notification met a run whose store the drain already sealed.

    Internal only. The producer catches it and re-resolves to the live
    ancestor; it never reaches a client.
    """


@dataclass(frozen=True, slots=True)
class TerminalRoute:
    """What a terminal run does with one notification kind, by window.

    ``settle`` is window A (staged before the settle command): "keep" leaves it
    durable for the drain, "fold" merges its report into this run's receipt and
    acks it, "ack_moot" acks it because the information survives elsewhere.
    ``late`` is window C (at the drain and any commit after it): "reroute" moves
    it to the live ancestor, "keep" leaves it, "ack_moot" acks it.
    """

    settle: SettleOutcome
    late: LateOutcome


# Every durable notification kind -> its terminal route. There is no default: a
# kind outside this map cannot load, and a stray lookup raises KeyError (never
# ack-and-drop).
TERMINAL_DISPOSITION: Mapping[str, TerminalRoute] = MappingProxyType(
    {
        AGENT_COMPLETION_NOTIFICATION_KIND: TerminalRoute("fold", "reroute"),
        CHILD_QUESTION_NOTIFICATION_KIND: TerminalRoute("keep", "reroute"),
        CHILD_IDLE_NOTIFICATION_KIND: TerminalRoute("keep", "reroute"),
        "child_recovered": TerminalRoute("keep", "keep"),
        "child_suspended": TerminalRoute("keep", "keep"),
        CHILD_HOLD_NOTIFICATION_KIND: TerminalRoute("keep", "reroute"),
        CHILD_STALL_NOTIFICATION_KIND: TerminalRoute("keep", "reroute"),
        PROJECT_INBOX_NOTIFICATION_KIND: TerminalRoute("keep", "keep"),
        FLEET_NOTIFICATION_KIND: TerminalRoute("keep", "keep"),
        TASK_EXITED_NOTIFICATION_KIND: TerminalRoute("ack_moot", "ack_moot"),
        "watch_result": TerminalRoute("keep", "keep"),
        CHILD_QUESTION_WITHDRAWN_NOTIFICATION_KIND: TerminalRoute("ack_moot", "ack_moot"),
    }
)
if set(TERMINAL_DISPOSITION) != set(NOTIFICATION_KINDS):
    raise RuntimeError("classify every notification kind in TERMINAL_DISPOSITION")


@dataclass(frozen=True, slots=True)
class TerminalSettlement:
    """Outcome of settling one terminal pass.

    ``prompt_pending`` means a non-suppressed prompt waits: the caller delivers
    one model turn instead of finalizing. ``folded`` are acked agent_completion
    snapshots to merge into this run's receipt.
    """

    prompt_pending: bool
    folded: tuple[ConversationEntry, ...] = ()


@dataclass(frozen=True, slots=True)
class PromptInput:
    text: str
    origin: MessageOrigin
    deadline: float | None
    starts_new_episode: bool = False
    answer_question_id: str | None = None


@dataclass(frozen=True, slots=True)
class NotificationInput:
    kind: DeliveryKind
    data: Mapping[str, JSONValue]
    dedupe_key: str | None = None
    after_commit: Callable[[], bool] | None = None
    deadline: float | None = None
    tui_presented: bool = False


type DeliveryInput = PromptInput | NotificationInput


@dataclass(frozen=True, slots=True)
class ProducerResult:
    entries: tuple[ConversationEntry, ...]
    changed: bool
    affected: int = 0


@dataclass(frozen=True, slots=True)
class DeliveryPublications:
    notifications: tuple[ConversationEntry, ...] = ()
    delivered_prompt: ConversationEntry | None = None


@dataclass(frozen=True, slots=True)
class StagedDelivery:
    notification_message: Message | None
    notification_ids: tuple[str, ...]
    prompt_message: Message | None
    prompt_id: str | None
    more_prompts: bool
    more_notifications: bool
    publications: DeliveryPublications
    notification_source: tuple[str, int] | None = None


def _run_after_commit(item: NotificationInput, *, default: bool) -> bool:
    if item.after_commit is None:
        return default
    try:
        return item.after_commit() is True
    except Exception:
        _LOGGER.exception("step-delivery after-commit callback failed")
        return False


@dataclass(frozen=True, slots=True)
class AdmittedWatchInput:
    data: dict[str, Any]
    message: Message
    route: tuple[str, str]
    generation: int
    authorize: Callable[[], AbstractContextManager[None]]


def _commit_watch_input(store: ConversationStore, item: AdmittedWatchInput) -> ProducerResult:
    data = item.data
    with store._append_lock():
        if item.generation != store.conversation_generation:
            raise ConversationGenerationConflict(item.generation, store.conversation_generation)
        _require_watch_owner(store, data)
        if store.pending_prompt_queue._queue_closed_unlocked():
            raise TerminalTargetSealedError("watch owner is terminal")
        with item.authorize():
            if data["result_id"] in store._delivery_fold.watch_results:
                raise ValueError("watch input is already committed")
            entry = store._append_row_unlocked(
                "message", {"message": item.message.to_dict(), "watch_input": data, "watch_route": list(item.route)},
                row_id=data["result_id"],
            )
            notice = store._delivery_fold.active_notifications[entry.id]
            return ProducerResult((store._snapshot_entry(notice),), True, 1)


def _commit_delivery_input(
    store: ConversationStore, item: DeliveryInput | AdmittedWatchInput
) -> ProducerResult:
    if isinstance(item, AdmittedWatchInput):
        return _commit_watch_input(store, item)
    if isinstance(item, PromptInput):
        entry = store.pending_prompt_queue.append(
            item.text,
            origin=item.origin,
            deadline=item.deadline,
            starts_new_episode=item.starts_new_episode,
            answer_question_id=item.answer_question_id,
        )
        return ProducerResult((entry,), True, 1)

    data = dict(item.data)
    kind = item.kind
    if kind in _MUTATION_ONLY_KINDS:
        return _commit_notification_mutation(store, kind, data)
    durable_kind = {
        "task_exit": "task_exited",
        "inbox": "project_inbox",
        "child_completion": "agent_completion",
        "macro_completion": "agent_completion",
    }.get(kind, kind)
    data["kind"] = durable_kind
    data.setdefault("origin", MessageOrigin.NOTIFICATION.value)
    validate_notification_data(data)
    if kind == "watch_result" and data["result"].get("selector") != "child":
        raise ValueError("external watch results require admitted request input")
    result_entries: tuple[ConversationEntry, ...]
    default_changed: bool
    added = 0
    with store._append_lock(deadline=item.deadline):
        store.pending_prompt_queue._check_deadline(item.deadline)
        if kind == "watch_result":
            _require_watch_owner(store, data)
            if store.pending_prompt_queue._queue_closed_unlocked():
                raise TerminalTargetSealedError("watch owner is terminal")
        if (
            store.pending_prompt_queue.seal.drained
            and TERMINAL_DISPOSITION[durable_kind].late == "reroute"
        ):
            # The drain sealed this dead run's store; the producer re-resolves to
            # the live ancestor. Prompts are refused elsewhere; "keep" and
            # "ack_moot" kinds still commit here.
            raise TerminalTargetSealedError(str(data.get("child_instance_id")))
        if (
            kind == "child_idle"
            and data.get("child_instance_id") in store._delivery_fold.completions_by_child
        ):
            return ProducerResult((), False)
        if kind == FLEET_NOTIFICATION_KIND:
            from ...fleet.provenance import fleet_notification_fingerprint

            if (receipt := store._delivery_fold.fleet_notifications.get(data["event_id"])) is not None:
                if receipt.fingerprint != fleet_notification_fingerprint(data):
                    raise ValueError("fleet event has different durable notification data")
                return ProducerResult((), False)
        existing = _existing_notification(store, kind, data, item.dedupe_key)
        if existing is not None:
            if kind == "watch_result" and existing.data != data:
                raise ValueError("watch result conflicts with the accepted input")
            pending_mirror = existing.id in store._delivery_fold.active_notifications
            if (
                not is_waking_notification(existing.data)
                and is_waking_notification(data)
                and (pending_mirror or board_only(existing.data))
                and not (board_only(existing.data) and not board_only(data))
            ):
                # Upgrade the root's display-only mirror to the recipient's
                # receipt (the drain or a sealed retry moved the completion to
                # root). A pending mirror is acked in the same batch; a
                # board-only mirror was never pending and never becomes a wake.
                *_ack, entry = store._append_many_unlocked(
                    [
                        *([("notification_ack", {"notification_id": existing.id})] if pending_mirror else []),
                        ("notification", data),
                    ]
                )
                result_entries = (store._snapshot_entry(entry),)
                default_changed = True
                added = 1
            else:
                if item.tui_presented and not store.is_agent_notification_presented_to_tui(existing.id):
                    store._append_row_unlocked(
                        "notification_tui_presented", {"notification_id": existing.id}
                    )
                result_entries = (store._snapshot_entry(existing),)
                default_changed = False
        elif kind == "inbox" and (
            pending := next(
                (
                    entry
                    for entry in store._delivery_fold.active_notifications.values()
                    if entry.data.get("kind") == "project_inbox"
                    and entry.data.get("project_id") == data.get("project_id")
                ),
                None,
            )
        ) is not None:
            _ack, entry = store._append_many_unlocked(
                [
                    ("notification_ack", {"notification_id": pending.id}),
                    ("notification", data),
                ]
            )
            result_entries = (store._snapshot_entry(entry),)
            default_changed = True
            added = 1
        else:
            entry = store._append_row_unlocked("notification", data)
            if item.tui_presented:
                store._append_row_unlocked(
                    "notification_tui_presented", {"notification_id": entry.id}
                )
            result_entries = (store._snapshot_entry(entry),)
            default_changed = True
            added = 1
    changed = _run_after_commit(item, default=default_changed)
    return ProducerResult(result_entries, changed, added)


def _require_watch_owner(store: ConversationStore, data: Mapping[str, Any]) -> None:
    """Call under the execution-fenced append lock before reading duplicates."""
    if not feature_enabled(store.observed_storage_epoch, StorageFeature.CHILD_PARK):
        raise ValueError("watch acceptance requires a newer home epoch")
    owner = data["owner"]
    expected = SessionOwner(owner["session_id"], owner["incarnation_id"])
    home = store._storage_lease.home
    if expected != current_owner(home, expected.source_session_id):
        raise ValueError("watch owner generation changed")
    target = home / "sessions" / expected.source_session_id
    if owner["run_id"] is not None:
        from ._child_runs import child_run_segments, verify_child_run_directory

        for segment in child_run_segments(expected.source_session_id, owner["run_id"]):
            target = target / "agents" / str(segment)
        verify_child_run_directory(store.directory_fd, owner["run_id"])
    if target.absolute() != store.session_dir.absolute():
        raise ValueError("watch result is scoped to another destination")


def _existing_notification(
    store: ConversationStore,
    kind: DeliveryKind,
    data: Mapping[str, Any],
    dedupe_key: str | None,
) -> ConversationEntry | None:
    if kind in {"child_completion", "macro_completion"}:
        child_id = data.get("child_instance_id")
        if type(child_id) is str:
            return store._delivery_fold.completions_by_child.get(child_id)
    if dedupe_key is None:
        return None
    if kind == "watch_result":
        return store._delivery_fold.watch_results.get(dedupe_key)
    if kind == "task_exit":
        task_id = data.get("task_id")
        if type(task_id) is str:
            return store.task_exit_notification(task_id)
    if kind == "child_question":
        return store._delivery_fold.question_cards.get((data["child_instance_id"], dedupe_key))
    key_field = {
        "task_exit": "task_id",
        "inbox": "project_id",
    }.get(kind)
    if key_field is None:
        return None
    return next(
        (
            entry
            for entry in store._delivery_fold.active_notifications.values()
            if entry.data.get(key_field) == data.get(key_field)
            and (
                kind != "inbox"
                or entry.data.get("message_ids") == data.get("message_ids")
            )
        ),
        None,
    )


def _commit_notification_mutation(
    store: ConversationStore, kind: DeliveryKind, data: Mapping[str, Any]
) -> ProducerResult:
    with store.pending_prompt_queue._lock():
        if kind == "question_answer_ack":
            entries, rows = _question_answer_ack_rows(store, data)
        else:
            entries, rows = child_question_mutation_rows(store, kind, data)
        appended = store._append_many_unlocked(rows) if rows else []
        return ProducerResult(
            tuple(store._snapshot_entry(entry) for entry in appended),
            bool(rows),
            len(entries),
        )


def _question_answer_ack_rows(
    store: ConversationStore, data: Mapping[str, Any]
) -> tuple[list[ConversationEntry], list[tuple[str, dict[str, Any]]]]:
    entries = [
        entry
        for entry in store._delivery_fold.active_notifications.values()
        if entry.data.get("kind") == "child_question"
        and entry.data.get("child_instance_id") == data.get("child_instance_id")
        and entry.data.get("question_id") == data.get("question_id")
    ]
    rows = [("notification_ack", {"notification_id": entry.id}) for entry in entries]
    return entries, rows


def child_question_mutation_rows(
    store: ConversationStore, kind: DeliveryKind, data: Mapping[str, Any]
) -> tuple[list[ConversationEntry], list[tuple[str, dict[str, Any]]]]:
    child_id = data.get("child_instance_id")
    entries = [
        entry
        for entry in store._delivery_fold.active_notifications.values()
        if entry.data.get("kind") == "child_question"
        and entry.data.get("child_instance_id") == child_id
        and ("question_id" not in data or entry.data.get("question_id") == data["question_id"])
    ]
    rows: list[tuple[str, dict[str, Any]]] = []
    if kind == "child_question_close" and "question_id" in data and not entries:
        # An acknowledgement consumes model input, not the displayed card.
        historical_card = store._delivery_fold.question_cards.get((child_id, data["question_id"]))
        if historical_card is not None:
            entries.append(historical_card)
    for entry in entries:
        if entry.id in store._delivery_fold.active_notifications:
            rows.append(("notification_ack", {"notification_id": entry.id}))
        if kind == "child_question_close":
            rows.append(
                (
                    "notification",
                    {
                        "origin": "notification",
                        "kind": "child_question_withdrawn",
                        "child_instance_id": child_id,
                        "question_id": entry.data["question_id"],
                        "description": "child question withdrawn",
                        **{key: entry.data[key] for key in ("agent_description", "harness", DELIVERY_POLICY_BOUNDS) if key in entry.data},
                        # The producer's admitted category and this recipient's disposition.
                        **{key: data[key] for key in (CHILD_CATEGORY, CHILD_DISPOSITION) if key in data},
                        "status": "withdrawn",
                        "text": (
                            "question withdrawn: child "
                            f"{data.get('reason', 'canceled')}"
                        ),
                    },
                )
            )
    return entries, rows


def _select_prompt_delivery(
    store: ConversationStore, pending_prompts: Sequence[ConversationEntry]
) -> tuple[ConversationEntry | None, Message | None, bool]:
    prompt_entry = pending_prompts[0] if pending_prompts else None
    if prompt_entry is None:
        return None, None, False
    prompt_message = store._delivery_fold.prompt_messages.get(prompt_entry.id)
    if prompt_message is not None:
        return prompt_entry, prompt_message, True
    origin = MessageOrigin(
        str(prompt_entry.data.get("origin", MessageOrigin.AGENT_SEND.value))
    )
    trailing = store._delivery_fold.last_message
    if trailing is not None and _is_legacy_delivery_row(
        trailing, str(prompt_entry.data["text"]), origin
    ):
        return prompt_entry, trailing, True
    return (
        prompt_entry,
        Message(
            MessageRole.USER,
            [TextContent(str(prompt_entry.data["text"]))],
            metadata={
                "zeta.origin": origin.value,
                PENDING_PROMPT_ID_METADATA: prompt_entry.id,
            },
        ),
        False,
    )


def _persist_staged_messages(
    store: ConversationStore,
    selections: Sequence[tuple[Message | None, bool]],
) -> list[ConversationEntry]:
    rows = [
        ("message", {"message": message.to_dict()})
        for message, persisted in selections
        if message is not None and not persisted
    ]
    return store._append_many_unlocked(rows) if rows else []


def _stage_delivery_request(
    store: ConversationStore,
    notification_budget: int | None,
    token_counter: Callable[[Sequence[Message]], int] | None,
    notification_selector: NotificationSelector,
    ignore_prompts: bool = False,
    prefer_question_answer: bool = False,
    include_update_digest: bool = False,
) -> StagedDelivery:
    with store.pending_prompt_queue._lock():
        pending_prompts = [] if ignore_prompts else store.pending_prompt_queue._pending_unlocked()
        if prefer_question_answer and pending_prompts:
            questions = store._delivery_fold.child_questions
            for index, entry in enumerate(pending_prompts):
                question = questions.get(answer_question_id(entry.data["text"]))
                if question is not None and question.data["state"] == "answered":
                    pending_prompts.insert(0, pending_prompts.pop(index))
                    break
        priority = [
            entry for entry in store._delivery_fold.active_notifications.values()
            if is_waking_notification(entry.data)
            and not is_reserved_watch_notice(entry)
        ]
        prompt_entry, prompt_message, prompt_persisted = _select_prompt_delivery(
            store, pending_prompts
        )
        notification_entries, notification_message, notification_persisted = (
            notification_selector(
                store, priority, notification_budget, token_counter, include_update_digest,
            )
        )
        committed = _persist_staged_messages(
            store,
            (
                (notification_message, notification_persisted),
                (prompt_message, prompt_persisted),
            ),
        )
        source = None
        if notification_message is not None:
            if not notification_persisted:
                source = (committed[0].id, committed[0].seq)
            else:
                source = next((
                    batch.source for batch in store._delivery_fold.staged_notification_batches.newest_first
                    if batch.message is notification_message
                ), None)
        represented_ids = tuple(entry.id for entry in notification_entries)
        published = tuple(
            store._snapshot_entry(entry) for entry in notification_entries
            if is_waking_notification(entry.data)
        )
        return StagedDelivery(
            notification_message,
            represented_ids,
            prompt_message,
            prompt_entry.id if prompt_entry is not None else None,
            len(pending_prompts) > 1,
            len(priority) > len(published),
            DeliveryPublications(
                published,
                store._snapshot_entry(prompt_entry) if prompt_entry is not None else None,
            ),
            source,
        )


def _acknowledge_staged_delivery(
    store: ConversationStore,
    prompt_id: str | None,
    notification_ids: tuple[str, ...],
) -> DeliveryPublications:
    with store.pending_prompt_queue._lock():
        rows: list[tuple[str, dict[str, JSONValue]]] = []
        prompt_entry = store._delivery_fold.active_prompts.get(prompt_id or "")
        if prompt_entry is not None:
            rows.append(("pending_prompt_ack", {"prompt_id": prompt_id}))
        live_ids = [
            entry_id
            for entry_id in dict.fromkeys(notification_ids)
            if entry_id in store._delivery_fold.active_notifications
        ]
        notifications = tuple(
            store._snapshot_entry(store._delivery_fold.active_notifications[entry_id])
            for entry_id in live_ids
            if is_waking_notification(store._delivery_fold.active_notifications[entry_id].data)
        )
        delivered_prompt = (
            store._snapshot_entry(prompt_entry) if prompt_entry is not None else None
        )
        rows.extend(
            ("notification_ack", {"notification_id": entry_id})
            for entry_id in live_ids
        )
        if rows:
            store._append_many_unlocked(rows)
        return DeliveryPublications(notifications, delivered_prompt)


def _admit_terminal(
    store: ConversationStore, intent: TerminalIntent
) -> tuple[bool, bool]:
    with store.pending_prompt_queue._lock():
        prompts = store.pending_prompt_queue._pending_unlocked()
        notifications = [
            entry
            for entry in store._delivery_fold.active_notifications.values()
            if is_waking_notification(entry.data)
        ]
        pending = bool(prompts or notifications)
        if intent == "segment_end" and not pending:
            # A segment_end pass that finds nothing pending means the run ended
            # (run_consumer always breaks after it). Refuse any later prompt.
            store.pending_prompt_queue.seal.run_ended = True
        closed = False
        if (
            not pending
            and intent in {"segment_end", "foreground_end", "finish"}
            and not store.pending_prompt_queue._queue_closed_unlocked()
        ):
            store._append_row_unlocked("pending_queue_closed", {})
            closed = True
        return pending, closed


def _settle_terminal(
    store: ConversationStore, suppressed_ids: frozenset[str]
) -> TerminalSettlement:
    """Classify, ack and close every staged input of a terminal run atomically.

    One command under ``_append_lock`` removes the admit-vs-commit race: input
    commits either before this read (settled here) or after it (window C, a
    pre-existing gap). A non-suppressed prompt wins and is delivered a turn;
    otherwise every pending input is settled by ``TERMINAL_DISPOSITION`` and the
    prompt queue is closed, so the run finalizes.
    """

    with store.pending_prompt_queue._lock():
        prompts = store.pending_prompt_queue._pending_unlocked()
        if any(prompt.id not in suppressed_ids for prompt in prompts):
            return TerminalSettlement(True)
        # Suppressed input (exhausted-budget prompts and notifications) already
        # got a not-delivered notice and stays durable so the user still sees it;
        # it is never acked, folded, or delivered here.
        rows: list[tuple[str, dict[str, Any]]] = []
        folded: list[ConversationEntry] = []
        for entry in store._delivery_fold.active_notifications.values():
            if not is_waking_notification(entry.data) or entry.id in suppressed_ids:
                continue
            disposition = TERMINAL_DISPOSITION[
                entry.data.get("kind", AGENT_COMPLETION_NOTIFICATION_KIND)
            ].settle
            if disposition == "keep":
                continue
            if disposition == "fold":
                folded.append(store._snapshot_entry(entry))
            rows.append(("notification_ack", {"notification_id": entry.id}))
        if not store.pending_prompt_queue._queue_closed_unlocked():
            rows.append(("pending_queue_closed", {}))
        store.pending_prompt_queue.seal.run_ended = True
        if rows:
            store._append_many_unlocked(rows)
        return TerminalSettlement(False, tuple(folded))


def _drain_terminal(store: ConversationStore) -> tuple[ConversationEntry, ...]:
    """Seal a terminal run's store and return notifications that must reroute.

    Sets ``seal.drained`` under the append lock, so any later notification producer
    is refused (``TerminalTargetSealedError``) and re-resolves to the live
    ancestor. Pending notifications are routed by ``TERMINAL_DISPOSITION[...]``.
    ``late``: "ack_moot" kinds are acked here; "reroute" kinds are returned for
    the channel to re-publish and then ack; "keep" kinds are left durable.
    """

    with store.pending_prompt_queue._lock():
        store.pending_prompt_queue.seal.drained = True
        rerouted: list[ConversationEntry] = []
        ack_rows: list[tuple[str, dict[str, Any]]] = []
        for entry in store._delivery_fold.active_notifications.values():
            # An ordinary child update is never read in a child run (the digest
            # rides only user turns), so it moves on with the other notices.
            if not is_waking_notification(entry.data) and not is_ordinary_child_update(entry.data):
                continue
            late = TERMINAL_DISPOSITION[
                entry.data.get("kind", AGENT_COMPLETION_NOTIFICATION_KIND)
            ].late
            if late == "reroute":
                rerouted.append(store._snapshot_entry(entry))
            elif late == "ack_moot":
                ack_rows.append(("notification_ack", {"notification_id": entry.id}))
        if ack_rows:
            store._append_many_unlocked(ack_rows)
        return tuple(rerouted)


def validate_delivery_input(item: DeliveryInput) -> DeliverySource:
    if isinstance(item, PromptInput):
        if not item.text.strip():
            raise ValueError("prompt text must be a nonempty string")
        if not isinstance(item.origin, MessageOrigin):
            raise TypeError("prompt origin must be a MessageOrigin")
        if type(item.starts_new_episode) is not bool:
            raise TypeError("prompt starts_new_episode must be a bool")
        return "prompt"
    if not isinstance(item, NotificationInput):
        raise TypeError("delivery input must be PromptInput or NotificationInput")
    if item.kind not in {
        "task_exit",
        "watch_result",
        "inbox",
        "fleet_message",
        "child_idle",
        "child_hold",
        "child_stall",
        "child_question",
        "child_question_close",
        "child_question_reroute",
        "question_answer_ack",
        "child_completion",
        "macro_completion",
    }:
        raise ValueError("unknown delivery kind")
    if not item.data:
        raise ValueError("notification data must not be empty")
    if (
        item.kind in {"task_exit", "inbox", "child_question", "child_completion"}
        and not item.dedupe_key
    ):
        raise ValueError(f"{item.kind} requires a dedupe key")
    if item.kind == "watch_result" and (not item.dedupe_key or item.dedupe_key != item.data.get("result_id")):
        raise ValueError("watch result must have one stable result ID")
    if item.kind == FLEET_NOTIFICATION_KIND and (item.dedupe_key != item.data.get("event_id") or item.tui_presented):
        raise ValueError("fleet input requires the exact event ID and no presentation marker")
    if item.after_commit is not None and item.kind not in {
        "inbox",
        "child_completion",
        "macro_completion",
    }:
        raise ValueError("after_commit is not valid for this delivery kind")
    if item.tui_presented and item.kind != "task_exit":
        raise ValueError("tui_presented is only valid for task exits")
    return "notification"


def _is_legacy_delivery_row(message: Message, text: str, origin: MessageOrigin) -> bool:
    return (
        message.role is MessageRole.USER
        and message.metadata.get("zeta.origin") == origin.value
        and message.content == [TextContent(text)]
    )


class StepDeliveryStoreMixin:
    """Own the durable transactions used by one step-delivery flow."""

    def _warm_step_delivery_writer(self) -> None:
        return None

    def _commit_delivery_input(self, item: DeliveryInput | AdmittedWatchInput) -> ProducerResult:
        return _commit_delivery_input(self, item)

    def _stage_delivery_request(
        self,
        notification_budget: int | None,
        token_counter: Callable[[Sequence[Message]], int] | None,
        notification_selector: NotificationSelector,
        ignore_prompts: bool = False,
        prefer_question_answer: bool = False,
        include_update_digest: bool = False,
    ) -> StagedDelivery:
        return _stage_delivery_request(
            self,
            notification_budget,
            token_counter,
            notification_selector,
            ignore_prompts,
            prefer_question_answer,
            include_update_digest,
        )

    def _acknowledge_staged_delivery(
        self, prompt_id: str | None, notification_ids: tuple[str, ...]
    ) -> DeliveryPublications:
        return _acknowledge_staged_delivery(self, prompt_id, notification_ids)

    def _admit_step_delivery_terminal(
        self, intent: TerminalIntent
    ) -> tuple[bool, bool]:
        return _admit_terminal(self, intent)

    def _settle_step_delivery_terminal(
        self, suppressed_ids: frozenset[str]
    ) -> TerminalSettlement:
        return _settle_terminal(self, suppressed_ids)

    def _drain_step_delivery_terminal(self) -> tuple[ConversationEntry, ...]:
        return _drain_terminal(self)
