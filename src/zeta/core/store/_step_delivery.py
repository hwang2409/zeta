"""Durable step-delivery transactions owned by the conversation store."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from ...protocol.types import Message, MessageOrigin, MessageRole, TextContent
from ..checkpoints import ConversationEntry
from ..child_questions import answer_question_id
from ..delivery_tool_policy import DELIVERY_POLICY_BOUNDS
from ._pending_prompts import PENDING_PROMPT_ID_METADATA
from ._validation import (
    AGENT_COMPLETION_NOTIFICATION_KIND,
    CHILD_HOLD_NOTIFICATION_KIND,
    CHILD_IDLE_NOTIFICATION_KIND,
    CHILD_QUESTION_NOTIFICATION_KIND,
    CHILD_QUESTION_WITHDRAWN_NOTIFICATION_KIND,
    CHILD_STALL_NOTIFICATION_KIND,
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
    "inbox",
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
        TASK_EXITED_NOTIFICATION_KIND: TerminalRoute("ack_moot", "ack_moot"),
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
    finish_child: tuple[str, ConversationStore, tuple[ConversationStore, ...]] | None = None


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


def _commit_delivery_input(
    store: ConversationStore, item: DeliveryInput
) -> ProducerResult:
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
    result_entries: tuple[ConversationEntry, ...]
    default_changed: bool
    added = 0
    with store._append_lock(deadline=item.deadline):
        store.pending_prompt_queue._check_deadline(item.deadline)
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
        existing = _existing_notification(store, kind, data, item.dedupe_key)
        if existing is not None:
            if (
                existing.data.get("display_only") is True
                and data.get("display_only") is not True
            ):
                # Upgrade the root's display-only mirror to the model-visible
                # report (the drain or a sealed retry moved the completion to
                # root). Ack the mirror and append the real row in one batch.
                _ack, entry = store._append_many_unlocked(
                    [
                        ("notification_ack", {"notification_id": existing.id}),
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
    if item.finish_child is not None:
        key, root, stores = item.finish_child
        store.finish_agent_child(key, root=root, stores=stores)
    changed = _run_after_commit(item, default=default_changed or item.finish_child is not None)
    return ProducerResult(result_entries, changed, added)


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
            entries, rows = _child_question_mutation_rows(store, kind, data)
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


def _child_question_mutation_rows(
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
    occurrence_turn_id: str | None = None,
    retry_batch=None,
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
        fold = store._delivery_fold
        priority = [entry for entry in fold.active_notifications.values()
                    if entry.data.get("display_only") is not True]
        if retry_batch is not None:
            from ...authority import wire as w

            # Only the admitted durable tuple can be reused. After its ack a
            # later model step in this turn must not claim unrelated work.
            present = [key for key in retry_batch.ids if key in fold.wake_notifications]
            if present:
                w.require(tuple(present) == retry_batch.ids, "wake_source_unavailable")
            for key in present:
                owner = fold.wake_notifications[key]
                w.require(owner["origin_turn_id"] == retry_batch.origin
                          and owner["retry_state"] in {retry_batch.state, "runnable"}, "wake_source_unavailable")
            priority = [fold.active_notifications[key] for key in present]
            include_update_digest = False
            pending_prompts = []
        elif occurrence_turn_id is not None:
            priority = [entry for entry in priority if entry.id not in fold.wake_notifications
                        or fold.wake_notifications[entry.id]["origin_turn_id"] == occurrence_turn_id]
        prompt_entry, prompt_message, prompt_persisted = _select_prompt_delivery(store, pending_prompts)
        notification_entries, notification_message, notification_persisted = notification_selector(
            store, priority, notification_budget, token_counter, include_update_digest,
        )
        if retry_batch is not None:
            w.require({entry.id for entry in notification_entries} == set(present), "wake_source_unavailable")
        elif occurrence_turn_id is not None:
            from ...authority import wire as w

            w.require(all(entry.id not in fold.wake_notifications or
                          fold.wake_notifications[entry.id]["origin_turn_id"] == occurrence_turn_id
                          for entry in notification_entries), "wake_source_unavailable")
        reservation = None
        if retry_batch is None and occurrence_turn_id is not None and notification_message is not None:
            from ...mesh_status.occurrence import notification_reservations

            retry = notification_reservations(
                occurrence_turn_id, [entry.id for entry in notification_entries], store._delivery_fold,
            )
            if retry and notification_persisted:
                reservation = Message(MessageRole.SYSTEM, metadata={"zeta.step_delivery": {"wake_retry": retry}})
            elif retry:
                metadata = notification_message.metadata
                identity = metadata["zeta.step_delivery"]
                notification_message = replace(notification_message, metadata={
                    **metadata, "zeta.step_delivery": {**identity, "wake_retry": retry},
                })
        committed = _persist_staged_messages(
            store,
            (
                (notification_message, notification_persisted),
                (reservation, False),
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
            if entry.data.get("display_only") is not True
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
            if store._delivery_fold.active_notifications[entry_id].data.get("display_only") is not True
        )
        delivered_prompt = (
            store._snapshot_entry(prompt_entry) if prompt_entry is not None else None
        )
        from ...mesh_status.occurrence import settlement

        for entry_id in live_ids:
            rows.append(("notification_ack", {"notification_id": entry_id}))
            if (owner := store._delivery_fold.wake_notifications.get(entry_id)) is not None:
                rows.append(("wake_occurrence", settlement(owner["origin_turn_id"], "notification", entry_id, "completed")))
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
            if entry.data.get("display_only") is not True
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
            if entry.data.get("display_only") is True or entry.id in suppressed_ids:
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
            if entry.data.get("display_only") is True:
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
        "inbox",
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
    if item.after_commit is not None and item.kind not in {
        "inbox",
        "child_completion",
        "macro_completion",
    }:
        raise ValueError("after_commit is not valid for this delivery kind")
    if item.finish_child is not None and item.kind != "child_completion":
        raise ValueError("finish_child requires child_completion")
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

    def _commit_delivery_input(self, item: DeliveryInput) -> ProducerResult:
        return _commit_delivery_input(self, item)

    def _stage_delivery_request(
        self,
        notification_budget: int | None,
        token_counter: Callable[[Sequence[Message]], int] | None,
        notification_selector: NotificationSelector,
        ignore_prompts: bool = False,
        prefer_question_answer: bool = False,
        include_update_digest: bool = False,
        occurrence_turn_id: str | None = None,
        retry_batch=None,
    ) -> StagedDelivery:
        return _stage_delivery_request(
            self,
            notification_budget,
            token_counter,
            notification_selector,
            ignore_prompts,
            prefer_question_answer,
            include_update_digest, occurrence_turn_id, retry_batch,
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
