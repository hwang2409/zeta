"""One durable conversation channel between background workers and parents."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..accounts.pins import account_pin_key
from ..accounts.registry import AccountId
from ..accounts.session import SessionAccountContext
from ..accounts.status import AccountStatus, account_status_text
from ..core.agent_progress import (
    live_agent_lifecycle,
    live_subtree_progress,
    publish_child_ended,
)
from ..core.checkpoints import ConversationEntry
from ..core.child_notice import (
    CHILD_CATEGORY,
    ChildIdleCategory,
    admit_child_notice,
    board_only,
    completion_category,
)
from ..core.child_questions import reply_prefix
from ..core.delivery_tool_policy import public_notification_fields
from ..core.store import MAX_AGENT_NOTIFICATION_TEXT, ConversationStore
from ..core.store._async_writes import _FinishAgentChildCommand
from ..core.store._child_runs import child_run_segments
from ..core.store._delivery_fold import is_ordinary_child_update
from ..core.store._step_delivery import TerminalTargetSealedError
from ..core.store.completion_mirror import compact_mirror, receipt_session
from ..protocol.terminal_error import read_terminal_error
from ..protocol.types import StreamEvent, StreamEventType
from ..providers.rate_limit_hold import caller_outwaited
from ..runtime.offload import await_joined_offload

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from ..runtime.loop import AgentLoop
    from .background_owner import BackgroundAgentOwner
    from .child_run_owner import ChildRunTransitionOwner
    from .pending_delivery import DeliveryInput, ProducerResult, StepDeliveryFlow
    from .provider_failover import ChildFailover, SwitchOutcome
    from .recovery_lease import AgentLoopForRecovery


def _recipient_data(
    store: ConversationStore, data: Mapping[str, Any], *, root: bool,
) -> dict[str, Any]:
    return admit_child_notice(data, enabled=store.child_notice_disposition_enabled, root=root)


def root_mirror_data(
    root_store: ConversationStore,
    mirror: dict[str, Any],
    receipt: tuple[ConversationStore, ConversationEntry] | None,
) -> dict[str, Any]:
    """The root's display mirror: compact when its committed receipt can be named."""
    if receipt is None or not root_store.compact_completion_mirrors_enabled:
        return mirror
    store, entry = receipt
    session = receipt_session(root_store.session_dir.absolute(), store.session_dir.absolute())
    if session is None or entry.data.get("child_instance_id") != mirror["child_instance_id"]:
        return mirror
    return compact_mirror(mirror, session=session, receipt=entry)


def recover_completion_mirrors(
    root_store: ConversationStore,
    parent_store: ConversationStore,
    child_instance_id: str,
    fallback_data: dict[str, object] | None = None,
    *,
    finalize: Callable[[Mapping[str, object]], Mapping[str, object] | None] | None = None,
    show: Callable[[ConversationEntry], None] | None = None,
) -> ConversationEntry | None:
    """Finalize the lifecycle, then restore durable recipients and publish the end.

    ``finalize`` gets the receipt data before any receipt installs, so no reader
    sees an installed receipt next to a running lifecycle. ``show`` receives a
    root receipt this created that only a client frame shows.
    """

    root_notification = root_store.sync_agent_completion_notification(child_instance_id)
    direct = parent_store is root_store
    parent_notification = (
        root_notification if direct
        else parent_store.sync_agent_completion_notification(child_instance_id)
    )
    # A compact root mirror is never a source by itself: its report is the receipt's.
    if parent_notification is not None and not direct:
        data = parent_notification.data
    elif root_notification is not None:
        data = root_store.completion_mirror_source(root_notification.data)
    else:
        data = None
    data = data if data is not None else fallback_data
    if data is None:
        return None
    receipt = {key: value for key, value in data.items() if key != "display_only"}
    child_lifecycle = finalize(receipt) if finalize is not None else None
    root_created = parent_created = False
    if not direct and parent_notification is None:
        # The receipt goes first, so the root mirror can point at it.
        parent_notification, parent_created = parent_store.append_agent_notification_if_absent(
            _recipient_data(parent_store, receipt, root=False),
        )
    if root_notification is None:
        mirror = receipt if direct else root_mirror_data(
            root_store, {**receipt, "display_only": True}, (parent_store, parent_notification),
        )
        root_notification, root_created = root_store.append_agent_notification_if_absent(
            _recipient_data(root_store, mirror, root=True),
        )
    if (
        direct and root_notification.data.get("display_only") is True
        and CHILD_CATEGORY in root_notification.data
    ):
        from .pending_delivery import NotificationInput

        # This may be a mirror that won the race with recovery's first append.
        # Use its durable body, not the recovery fallback that lost the race.
        body = root_store.completion_mirror_source(root_notification.data) or receipt
        stored = {key: value for key, value in body.items() if key != "display_only"}
        result = root_store._commit_delivery_input(NotificationInput(
            "child_completion", _recipient_data(root_store, stored, root=True),
            dedupe_key=child_instance_id,
        ))
        root_notification = result.entries[0]
        root_created = bool(result.affected)
    if direct:
        parent_notification, parent_created = root_notification, root_created
    assert parent_notification is not None
    if parent_created:
        publish_child_ended(child_instance_id, parent_notification.seq, child_lifecycle)
    if root_created and show is not None and owes_client_frame(root_notification):
        show(root_notification)
    return root_notification


def owes_client_frame(entry: ConversationEntry) -> bool:
    """A new root row that no turn stages, so only the channel shows it to clients.

    A display-only row is shown by its producer (an idle notice) or by its
    recipient's receipt (a completion mirror), never here.
    """

    return board_only(entry.data) and entry.data.get("display_only") is not True


ChildNoteKind = Literal["note", "decision", "blocker"]
CHILD_NOTE_KINDS: tuple[ChildNoteKind, ...] = ("note", "decision", "blocker")


def child_note_prefix(child_instance_id: str, note_kind: ChildNoteKind) -> str:
    """Start of a note's ``child_idle`` text; the TUI reads it to label the card."""

    action = {
        "note": "notes (no reply needed; it keeps working)",
        "decision": "needs a decision (it keeps working)",
        "blocker": "reports a blocker (it keeps working)",
    }[note_kind]
    return f"child {child_instance_id} {action}: "


def child_stalled_prefix(child_instance_id: str) -> str:
    """Start of a stalled ``child_idle`` text; the TUI reads it to label the card."""

    return (
        f"child {child_instance_id} is idle and owns no running child, task, question, "
        "or pending delivery. it will not wake by itself. its last message: "
    )


@dataclass(slots=True)
class _DeliveryTarget:
    loop: asyncio.AbstractEventLoop
    flow: StepDeliveryFlow
    accepted: set[asyncio.Future[Any]] = field(default_factory=set)
    fence: Callable[[], AbstractAsyncContextManager[None]] | None = None
    withdrawn: bool = False


def has_follow_up_loop(*, accepts_follow_ups: bool, background: bool) -> bool:
    """Return whether a child has a live turn-boundary follow-up loop."""

    return accepts_follow_ups and background


def recover_orphaned_questions(
    loop: AgentLoopForRecovery, *, excluded_child_subtrees: set[str] | None = None
) -> None:
    """Withdraw persisted questions whose child did not survive restart."""

    store = loop.store
    owner = loop._background_owner
    excluded_child_subtrees = excluded_child_subtrees or set()
    child_ids = {
        child_id
        for entry in store.agent_notifications()
        if entry.data.get("kind") == "child_question"
        and type(child_id := entry.data.get("child_instance_id")) is str
        and not any(
            child_id == root or child_id.startswith(f"{root}:")
            for root in excluded_child_subtrees
        )
    }
    for child_id in child_ids:
        for withdrawn in store.close_child_questions(
            child_id, reason="canceled", root=store is owner.notification_store,
        ):
            if owes_client_frame(withdrawn):
                owner.show_recovered_receipt(withdrawn)


class HoldWake:
    """Wake the parent once per long provider hold of one background child.

    A long hold is a stall with a known end. Re-probes that re-enter the hold
    are the same hold; a response, turn end, or error ends it. Foreground children
    record their status but do not wake their blocked parent. With ``failover``,
    each subscription hold runs Deciding once, and again on each pool wake (an
    account became usable again); a continuing switch wakes no parent.
    """

    def __init__(
        self,
        channel: ConversationChannel | None = None,
        child_instance_id: str = "",
        child_session_path: str = "",
        description: str = "",
        accounts: Mapping[str, object] | SessionAccountContext | None = None,
        child_store: ConversationStore | None = None,
        failover: ChildFailover | None = None,
        *,
        model: str | None = None,
    ) -> None:
        self._channel = channel
        self._child = (child_instance_id, child_session_path, description)
        self._accounts = accounts or {}
        # The OpenAI pin key names the endpoint profile, so a hold needs the child's model.
        self._model = model
        self._woken = False
        self._store = child_store
        self._status: AccountStatus | None = None
        self._failover = failover
        self._attempted_this_hold = False
        self._switched_from: object = None

    async def start(self) -> None:
        await self._update_status(held=False)

    async def _update_status(self, *, held: bool, current_step: str | None = None) -> None:
        if self._store is None or not isinstance(self._accounts, SessionAccountContext):
            return
        statuses = await asyncio.to_thread(self._accounts.status_snapshot, held=held)
        if statuses:
            self._status = statuses[0]
        elif self._status is not None:
            self._status = {
                **self._status, "held": held, "usable_alternatives": 0,
                "cached_used_percent": None,
            }
        if self._status is not None or current_step is not None:
            self._store.update_agent_lifecycle(account_status=self._status, current_step=current_step)

    def held_account_text(self) -> str | None:
        if self._status is not None and self._status["held"]:
            return account_status_text(self._status)
        return None

    async def observe(self, event: StreamEvent) -> bool:
        """Return whether ``event`` is a provider hold; wake on the first long one."""

        if event.type in _HOLD_ENDS:
            self._woken = False
            self._attempted_this_hold = False
            self._switched_from = None
            if self._status is not None and self._status["held"]:
                self._status = {**self._status, "held": False}
                assert self._store is not None
                self._store.update_agent_lifecycle(
                    account_status=self._status, current_step="provider hold ended"
                )
        if (
            event.type is not StreamEventType.RETRY
            or event.data.get("kind") != "provider_rate_limit_hold"
        ):
            return False
        hold = event.data
        if hold.get("wake") == "pool":
            # an account became usable again: Deciding runs, never a bare retry of the held account
            self._attempted_this_hold = False
        if self._switched_from is not None and _held_on(hold) != self._switched_from:
            # a hold on the switch or move target is a new hold, not a repeat of the one that left
            self._woken = self._attempted_this_hold = False
            self._switched_from = None
        if self._status is None or not self._status["held"]:
            await self._update_status(held=True)
        switch = await self._try_switch(hold)
        if switch is not None and switch.continues:
            return False
        if self._channel is None or self._woken or not caller_outwaited(hold):
            return True
        self._woken = True
        await self._publish(hold, switch)
        return True

    async def _try_switch(self, hold: Mapping[str, Any]) -> SwitchOutcome | None:
        """Run Deciding once per subscription hold or pool wake; a commit ends the hold."""
        if self._failover is None or hold.get("limit") != "subscription" or self._attempted_this_hold:
            return None
        # inline on the only consumer task: the producer waits, so no event races the attempt
        self._attempted_this_hold = True
        named = hold.get("account")
        held = AccountId(*named.split(":", 1)) if isinstance(named, str) and ":" in named else None
        switch = await self._failover.attempt("usage_limit", held)
        if switch is not None and switch.continues:
            await self.switched(switch)
            # a stale repeat of the hold it left wakes nobody; a hold on the target is new
            self._woken, self._switched_from = True, _held_on(hold)
        return switch

    @property
    def failover(self) -> ChildFailover | None:
        return self._failover

    async def switched(self, switch: SwitchOutcome) -> None:
        """Follow the child to the account or model it continues on."""
        assert self._failover is not None
        self._accounts, self._status = self._failover.accounts, None
        self._model = switch.record.get("to_model") or self._model
        resumed = switch.record.get("state") == "resumed"
        await self._update_status(
            held=False, current_step=f"resumed on {switch.record.get('to_account')}" if resumed else None,
        )

    async def waiting(self, step: str) -> None:
        """A refused child with no target waits for the pool: held, so its quiet time is no stall."""
        await self._update_status(held=True, current_step=step)

    async def publish_waiting(
        self, switch: SwitchOutcome, *, provider: str, limit: str, until: float, reset_known: bool,
    ) -> None:
        """Wake the parent once for a refused child with no target and no provider hold."""
        if self._channel is None or self._woken:
            return
        self._woken = True
        now = time.time()
        await self._publish({
            "provider": provider,
            "account": switch.record.get("from_account"), "limit": limit, "until": until,
            "retry_after": max(until - now, 0.0), "reset_known": reset_known,
        }, switch)

    async def _publish(self, hold: Mapping[str, Any], switch: SwitchOutcome | None) -> None:
        if self._channel is None:
            return
        # a subscription hold names its account; a rate limit uses the child's pin
        accounts = (
            self._accounts.snapshot()
            if hasattr(self._accounts, "snapshot")
            else self._accounts
        )
        provider = str(hold["provider"])
        key = account_pin_key(provider, self._model) if provider != "openai" or self._model is not None else None
        pinned = accounts.get(key) if key is not None else None
        child_instance_id, child_session_path, description = self._child
        # no live parent flow (the tree is closing) must not end the held child
        with suppress(LookupError):
            await self._channel.publish_hold(
                child_instance_id=child_instance_id,
                child_session_path=child_session_path,
                description=description,
                hold=hold,
                account=hold.get("account") or (None if pinned is None else str(pinned)),
                status=self._status,
                provider_switch=switch,
            )


def _held_on(hold: Mapping[str, Any]) -> tuple[object, object]:
    """A hold's provider and account: a move keeps the provider, so both name the hold."""
    return hold.get("provider"), hold.get("account")


def _hold_text(
    child_instance_id: str, hold: Mapping[str, Any], account: str | None,
    status: AccountStatus | None, switch: SwitchOutcome | None, *, until: str, cause: str, observed_at: str,
) -> str:
    """The parent's one hold notice: why the child keeps waiting (a continuing switch sends none)."""
    # with no provider reset, `until` is only the next check, never a reset
    reset = "no reset time from the provider" if hold.get("reset_known") is False else f"resets {until}"
    if switch is not None:
        outcome = f"{switch.note} "
    elif account is not None:
        outcome = (
            "This child waits and retries on its pinned account. Switching the parent "
            "account affects new children, not this hold. "
        )
    else:
        outcome = "This child waits and retries. "
    exhausted = switch is not None and switch.record.get("reason") == "exhausted"
    return (
        f"child {child_instance_id} is held by a {cause} on "
        f"{account or hold['provider']} ({reset}; as of {observed_at}); "
        + (f"{account_status_text(status)}. " if status is not None else "")
        + outcome
        + ("" if exhausted else "A hold on one child does not mean the provider is exhausted.")
    ).strip()


# a hold's ``limit`` -> the notice's reason and words; login and model come only from a failover wait
_HOLD_CAUSES = {
    "subscription": ("subscription_limit", "subscription limit"),
    "login": ("login_required", "refused login"),
    "model": ("model_unavailable", "model refusal"),
}
_HOLD_ENDS = frozenset(
    {StreamEventType.MESSAGE_START, StreamEventType.TURN_END, StreamEventType.ERROR}
)
NO_HOLD_WAKE = HoldWake()

_MAX_STALL_CHECK_SECONDS = 60.0


def _progress_stamp(value: object) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed.timestamp() if parsed.tzinfo is not None else None


class StallWake:
    """One background child's stall notice: once per stall, re-armed by progress.

    A child is stalled while its live state is ``running``, it is not in a
    provider hold, and the newest ``last_progress_at`` of the child and every
    live descendant is older than the threshold. Reads only live lifecycles.
    """

    def __init__(
        self,
        channel: ConversationChannel,
        child_instance_id: str,
        session_dir: Path,
        description: str,
        threshold_seconds: float,
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
        observe_stall: Callable[[], None] | None = None,
    ) -> None:
        self._channel = channel
        self._child = child_instance_id
        self._session_dir = session_dir
        self._description = description
        self._threshold = threshold_seconds
        self._clock = clock
        self._sleep = sleep
        self._observe_stall = observe_stall
        self._notified: float | None = None
        # a provider hold is quiet time by design: its end restarts the stall clock
        self._held_seen: float | None = None

    async def run(self) -> None:
        while True:
            await self._sleep(await self.check())

    async def check(self) -> float:
        """Notify on a new stall; return the seconds until the next check."""

        lifecycle = live_agent_lifecycle(self._session_dir / "agent_lifecycle.json")
        if lifecycle is None or lifecycle.get("state") != "running":
            return _MAX_STALL_CHECK_SECONDS
        account = lifecycle.get("account_status")
        if isinstance(account, dict) and account.get("held") is True:
            self._held_seen = self._clock()
            return _MAX_STALL_CHECK_SECONDS
        descendants = live_subtree_progress(self._session_dir)
        stamps = [
            stamp
            for value in (lifecycle.get("last_progress_at"), *descendants)
            if (stamp := _progress_stamp(value)) is not None
        ]
        if self._held_seen is not None:
            stamps.append(self._held_seen)
        if not stamps:
            return _MAX_STALL_CHECK_SECONDS
        progress = max(stamps)
        stalled = self._clock() - progress
        if stalled < self._threshold:
            return min(_MAX_STALL_CHECK_SECONDS, self._threshold - stalled)
        if self._notified is not None and progress <= self._notified:
            return _MAX_STALL_CHECK_SECONDS
        self._notified = progress
        if self._observe_stall is not None:
            self._observe_stall()
        await self._publish(lifecycle, progress, stalled, has_descendants=bool(descendants))
        return _MAX_STALL_CHECK_SECONDS

    async def _publish(
        self, lifecycle: dict[str, Any], progress: float, stalled: float, *, has_descendants: bool
    ) -> None:
        step = lifecycle.get("current_step")
        step = step if isinstance(step, str) and step else None
        turns = lifecycle.get("turns_used")
        last = datetime.fromtimestamp(progress, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        details = [f"last progress {last}"]
        if step is not None:
            details.append(f"step: {step}")
        if type(turns) is int:
            details.append(f"turns {turns}")
        text = (
            f"child {self._child} has made no progress for {int(stalled // 60)} min "
            f"({'; '.join(details)}). It is still running and is not in a provider hold. "
            + ("Its subtree made no progress either. " if has_descendants else "")
            + "agent_status shows details; agent_send or agent_cancel act on it."
        )
        # no live parent flow (the tree is closing) must not end the child
        with suppress(LookupError):
            await self._channel.publish_stall(
                child_instance_id=self._child,
                child_session_path=str(self._session_dir),
                description=self._description,
                last_progress_at=last,
                stalled_seconds=int(stalled),
                current_step=step,
                text=text,
            )



class ConversationChannel:
    """Own follow-up eligibility, question routing, and child-loop wakes."""

    def __init__(
        self,
        owner: BackgroundAgentOwner,
        root_store: ConversationStore,
    ) -> None:
        self._owner = owner
        self._root_store = root_store
        self._wakes: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Event]] = {}
        self._delivery_targets: dict[str | None, _DeliveryTarget] = {}
        self._released_deliveries: dict[ConversationStore, set[asyncio.Future[Any]]] = {}
        self._legacy_question_targets: dict[tuple[str, str], ConversationStore] = {}
        self._legacy_pending_questions: dict[str, set[str]] = {}
        # child -> live target stores that may hold its open question card: the
        # only stores close_questions writes to (every other target is a no-op)
        self._question_stores: dict[str, set[ConversationStore]] = {}
        # child loops on other threads add and forget entries concurrently
        self._question_stores_lock = threading.Lock()
        self._root_wake: Callable[[], None] | None = None

    def set_root_wake(self, callback: Callable[[], None] | None) -> None:
        self._root_wake = callback

    def register_loop(self, instance_id: str) -> None:
        self._wakes[instance_id] = (asyncio.get_running_loop(), asyncio.Event())

    def release(self, instance_id: str) -> None:
        """Drop a child's wake and delivery target together.

        A sibling's ``close_questions`` can still be producing into the released
        target; ``released_deliveries`` hands that work to the store's close.
        """
        self._wakes.pop(instance_id, None)
        target = self._delivery_targets.pop(instance_id, None)
        if target is not None:
            self._forget_question_store(target.flow.store)
        if target is not None and target.accepted:
            self._released_deliveries[target.flow.store] = target.accepted

    def released_deliveries(self, store: ConversationStore) -> tuple[asyncio.Future[Any], ...]:
        """Take the deliveries still producing into ``store``'s released target."""
        return tuple(self._released_deliveries.pop(store, ()))

    def has_delivery_flow(self, instance_id: str | None) -> bool:
        return instance_id in self._delivery_targets

    def register_delivery_flow(
        self,
        instance_id: str | None,
        flow: StepDeliveryFlow,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
        fence: Callable[[], AbstractAsyncContextManager[None]] | None = None,
    ) -> None:
        if instance_id in self._delivery_targets:
            raise RuntimeError(f"delivery flow already registered: {instance_id!r}")
        self._delivery_targets[instance_id] = _DeliveryTarget(
            loop or asyncio.get_running_loop(), flow, fence=fence,
        )
        # cards already in the store (resume, recovery) were written before this target existed
        for entry in flow.store._delivery_fold.active_notifications.values():
            if entry.data.get("kind") == "child_question" and type(child_id := entry.data.get("child_instance_id")) is str:
                with self._question_stores_lock:
                    self._question_stores.setdefault(child_id, set()).add(flow.store)

    def _forget_question_store(self, store: ConversationStore) -> None:
        with self._question_stores_lock:
            for child_id, stores in tuple(self._question_stores.items()):
                stores.discard(store)
                if not stores:
                    self._question_stores.pop(child_id, None)

    def _evict_delivery_flow(self, instance_id: str | None, flow: StepDeliveryFlow) -> None:
        target = self._delivery_targets.get(instance_id)
        if target is not None and target.flow is flow:
            target.withdrawn = True
            self._delivery_targets.pop(instance_id, None)
            self._forget_question_store(flow.store)

    async def unregister_delivery_flow(
        self, instance_id: str | None, *, flow: StepDeliveryFlow | None = None,
    ) -> None:
        target = self._delivery_targets.get(instance_id)
        if target is None or (flow is not None and target.flow is not flow):
            return
        self._evict_delivery_flow(instance_id, target.flow)
        if target.accepted:
            await asyncio.gather(*tuple(target.accepted), return_exceptions=True)

    async def produce_to(
        self, target_instance_id: str | None, item: DeliveryInput, /, *, show: bool = True,
    ) -> ProducerResult:
        """Commit one input; ``show=False`` leaves its client frame to the caller."""
        target = self._delivery_targets.get(target_instance_id)
        if target is None:
            raise LookupError(f"no live delivery flow: {target_instance_id!r}")
        from .pending_delivery import NotificationInput

        if isinstance(item, NotificationInput) and CHILD_CATEGORY in item.data:
            item = replace(item, data=_recipient_data(
                target.flow.store, item.data, root=target_instance_id is None,
            ))
        result = await self._produce_to_target(target, item)
        if show:
            self._show_new_rows(result)
        return result

    def _show_new_rows(self, result: ProducerResult) -> None:
        if result.affected:
            for entry in result.entries:
                if owes_client_frame(entry):
                    self.publish_client_frame(entry)

    def publish_client_frame(self, entry: ConversationEntry) -> None:
        """The one client frame (TUI card, serve receipt) for a row no turn publishes."""

        from .turn_limit import project_notification_data

        # The same projection a staging turn and history replay apply (turn-limit handoff).
        self._owner.publish_event(StreamEvent(
            StreamEventType.AGENT_NOTIFICATION,
            data={"notification_id": entry.id, **project_notification_data(public_notification_fields(entry.data))},
            row_seq=entry.seq,
        ))

    async def _produce_to_target(
        self, target: _DeliveryTarget, item: DeliveryInput, /
    ) -> ProducerResult:
        if getattr(item, "kind", None) == "child_question":
            # recorded before the write, so a racing close never misses the card
            with self._question_stores_lock:
                self._question_stores.setdefault(
                    str(item.data["child_instance_id"]), set()
                ).add(target.flow.store)
        result = await self._on_target_loop(target, target.flow.produce(item))
        if result.changed:
            self._owner.causal_episodes.associate(entry.id for entry in result.entries)
        return result

    async def _on_target_loop[T](self, target: _DeliveryTarget, work: Coroutine[Any, Any, T], /) -> T:
        """Run ``work`` on the loop that owns ``target``'s store, under its fence if it has one."""
        fence = target.fence
        if fence is not None:
            async def fenced() -> T:
                if target.withdrawn:
                    work.close()
                    raise LookupError("source delivery flow withdrawn")
                async with fence():
                    return await work

            run: Coroutine[Any, Any, T] = fenced()
        else:
            run = work
        if target.loop is asyncio.get_running_loop():
            return await run
        future = asyncio.wrap_future(asyncio.run_coroutine_threadsafe(run, target.loop))
        if fence is not None:
            # Fenced delivery joins on the owner loop through lease release.
            return await future
        target.accepted.add(future)
        try:
            return await future
        finally:
            target.accepted.discard(future)

    async def produce_to_live_parent(
        self,
        child_instance_id: str,
        build: Callable[[ConversationStore], DeliveryInput],
        *,
        show: bool = True,
        before_reroute: Callable[[], Awaitable[None]] | None = None,
    ) -> tuple[ProducerResult, ConversationStore]:
        """Single owner for every child->parent publication.

        Every producer that sends a notice up the tree (idle, hold, question,
        completion, and the question-answer ack) goes through here, so one place
        re-resolves past a sealed store. A notice for a child whose parent has
        already settled meets the drained parent store and is refused;
        ``_live_parent`` steps over drained stores, so each retry moves strictly
        up, and root is never drained, so the bounded loop ends there at the
        latest. ``build`` receives the store the notice will land in, so the
        payload can reflect the ancestor actually chosen. ``before_reroute``
        runs after each refusal, before the next ancestor is tried.
        """

        from .pending_delivery import NotificationInput

        for _ in range(len(self._delivery_targets) + 1):
            store, parent_id = self._live_parent(child_instance_id)
            try:
                item = build(store)
                original_parent = self._owner.original_parent_instance_id(child_instance_id)
                if (
                    original_parent is not None and original_parent != parent_id
                    and isinstance(item, NotificationInput)
                    and item.kind in {"child_completion", "child_idle", "child_question", "child_hold", "child_stall"}
                ):
                    item = replace(item, data={**item.data, "orphaned_from": original_parent})
                return await self.produce_to(parent_id, item, show=show), store
            except TerminalTargetSealedError:
                if before_reroute is not None:
                    await before_reroute()
                continue
        raise TerminalTargetSealedError(child_instance_id)

    async def wait(self, instance_id: str) -> None:
        _loop, event = self._wakes[instance_id]
        await event.wait()
        event.clear()

    def clear_wake(self, instance_id: str) -> None:
        _loop, event = self._wakes[instance_id]
        event.clear()

    def wake(self, instance_id: str | None) -> None:
        if instance_id is None:
            if self._root_wake is not None:
                self._root_wake()
            return
        target = self._wakes.get(instance_id)
        if target is not None:
            loop, event = target
            loop.call_soon_threadsafe(event.set)

    def pending_legacy_for_view(self, store: ConversationStore) -> frozenset[tuple[str, str]]:
        return frozenset(key for key, target in self._legacy_question_targets.items() if target is store)

    def has_pending_question(self, child_instance_id: str) -> bool:
        owner = self._owner.run_transition(child_instance_id)
        if owner is not None and owner.durable_questions:
            return bool(owner.pending_questions())
        return bool(self._legacy_pending_questions.get(child_instance_id))

    def _run_owner(self, child_id: str) -> ChildRunTransitionOwner:
        owner = self._owner.run_transition(child_id)
        if owner is None:
            raise LookupError(f"no transition owner for {child_id!r}")
        return owner

    async def publish_idle(
        self,
        *,
        child_instance_id: str,
        child_session_path: str,
        description: str,
        text: str,
        prefix: str = "",
        category: ChildIdleCategory | None = None,
        priority: bool = True,
    ) -> ConversationEntry | None:
        """Persist one nonterminal idle notice through recipient flows.

        ``prefix`` is harness text kept whole; only ``text`` is cut to the bound.
        """

        from .pending_delivery import NotificationInput

        data = self._run_owner(child_instance_id).lifecycle_notice({
            "origin": "notification",
            "kind": "child_idle",
            "child_instance_id": child_instance_id,
            "child_session_path": child_session_path,
            "description": description,
            "status": "child_idle",
            **({CHILD_CATEGORY: category} if category is not None else {}),
            "text": prefix + text[len(prefix) - MAX_AGENT_NOTIFICATION_TEXT:],
            **({} if priority else {"display_only": True}),
        })
        result, _store = await self.produce_to_live_parent(
            child_instance_id, lambda _s: NotificationInput("child_idle", data)
        )
        entry = result.entries[0] if result.entries else None
        if entry is not None and result.affected and is_ordinary_child_update(entry.data):
            # A display-only notice is never staged; its producer shows it.
            self.publish_client_frame(entry)
        return entry

    async def publish_note(
        self,
        *,
        child_instance_id: str,
        child_session_path: str,
        note: str,
        note_kind: ChildNoteKind,
    ) -> None:
        """Send a no-reply child note as an idle notice; it never opens a question."""

        await self.publish_idle(
            child_instance_id=child_instance_id,
            child_session_path=child_session_path,
            description=self._owner.description(child_instance_id),
            text=note,
            prefix=child_note_prefix(child_instance_id, note_kind),
            category=note_kind,
            priority=note_kind != "note",
        )

    async def publish_hold(
        self,
        *,
        child_instance_id: str,
        child_session_path: str,
        description: str,
        hold: Mapping[str, Any],
        account: str | None,
        status: AccountStatus | None = None,
        provider_switch: SwitchOutcome | None = None,
    ) -> None:
        """Record the provider hold and whether it can resume without input."""

        from .pending_delivery import NotificationInput

        reason, cause = _HOLD_CAUSES.get(str(hold.get("limit")), ("rate_limit", "provider rate limit"))
        until = datetime.fromtimestamp(hold["until"], UTC).isoformat()
        observed_at = datetime.now(UTC).isoformat()
        text = _hold_text(
            child_instance_id, hold, account, status, provider_switch,
            until=until, cause=cause, observed_at=observed_at,
        )
        data = self._run_owner(child_instance_id).lifecycle_notice({
            "origin": "notification",
            "kind": "child_hold",
            "child_instance_id": child_instance_id,
            "child_session_path": child_session_path,
            "description": description,
            "status": "held",
            CHILD_CATEGORY: (
                # a plain rate limit, a known reset, or a continuing switch recovers without input;
                # a subscription, login, or model hold with no known reset needs the parent
                "recovering_hold"
                if (provider_switch is not None and provider_switch.continues)
                or reason == "rate_limit" or hold.get("reset_known") is True
                else "unrecovering_hold"
            ),
            "reason": reason,
            "until": until,
            "provider": str(hold["provider"]),
            "account": account,
            "retry_after": float(hold["retry_after"]),
            "text": text,
            **({"provider_switch": dict(provider_switch.record)} if provider_switch is not None else {}),
        })
        await self.produce_to_live_parent(
            child_instance_id, lambda _s: NotificationInput("child_hold", data)
        )

    async def publish_stall(
        self,
        *,
        child_instance_id: str,
        child_session_path: str,
        description: str,
        last_progress_at: str,
        stalled_seconds: int,
        current_step: str | None,
        text: str,
    ) -> None:
        """Wake the parent once per stall: a running child whose subtree made no progress."""

        from .pending_delivery import NotificationInput

        data = self._run_owner(child_instance_id).lifecycle_notice({
            "origin": "notification",
            "kind": "child_stall",
            "child_instance_id": child_instance_id,
            "child_session_path": child_session_path,
            "description": description,
            "status": "stalled",
            "last_progress_at": last_progress_at,
            "stalled_seconds": stalled_seconds,
            "current_step": current_step,
            "text": text[-MAX_AGENT_NOTIFICATION_TEXT:],
        })
        await self.produce_to_live_parent(
            child_instance_id, lambda _s: NotificationInput("child_stall", data)
        )

    async def publish_not_delivered(self, child_loop: AgentLoop, text: str) -> None:
        """Show input a stop held back on the root transcript; it wakes no agent."""

        from .pending_delivery import NotificationInput

        store = child_loop.store
        child_instance_id = child_loop.agent_instance_id or ""
        lifecycle = store.agent_lifecycle() or {}
        data = self._run_owner(child_instance_id).lifecycle_notice({
            "origin": "notification",
            "kind": "child_idle",
            "child_instance_id": child_instance_id,
            "child_session_path": str(store.session_dir),
            "description": str(lifecycle.get("description") or child_instance_id),
            "status": "child_idle",
            "text": text[-MAX_AGENT_NOTIFICATION_TEXT:],
            # display-only: a waking notice would re-trigger the stop it reports.
            "display_only": True,
        })
        result = await self.produce_to(None, NotificationInput("child_idle", data))
        for entry in result.entries:
            child_loop._publish_background_event(
                StreamEvent(
                    StreamEventType.AGENT_NOTIFICATION,
                    data={"notification_id": entry.id, **public_notification_fields(entry.data)},
                )
            )

    async def publish_completion(
        self,
        *,
        child_instance_id: str,
        marker_key: str,
        child_session_path: str,
        description: str,
        status: str,
        text: str,
        stats: dict[str, Any] | None,
        killed_task_ids: list[str] | None,
        killed_task_count: int | None,
        killed_task_ids_truncated: bool,
        report: dict[str, object] | None = None,
        announce: Callable[[ConversationEntry], None] | None = None,
    ) -> ConversationEntry:
        """Persist a child completion through each resident recipient flow.

        Only the immediate parent's newly installed receipt publishes ``child_ended``;
        the root display mirror never does. ``announce`` gets the returned row
        before a board-only receipt's client frame, so the terminal tool event
        that names it reaches clients first.
        """

        from .pending_delivery import NotificationInput

        parent_store, _parent_id = self._live_parent(child_instance_id)

        owner = self._run_owner(child_instance_id)
        lifecycle = owner.lifecycle() or {}
        data = owner.lifecycle_notice(ConversationStore._agent_notification_data(
            child_instance_id,
            child_session_path=child_session_path,
            description=description,
            status=status,
            text=text,
            stats=stats,
            killed_task_ids=killed_task_ids,
            killed_task_count=killed_task_count,
            killed_task_ids_truncated=killed_task_ids_truncated,
            report=report,
            terminal_error=(
                read_terminal_error(lifecycle.get("terminal_error"))
                if status == "error" else None
            ),
        ))

        data[CHILD_CATEGORY] = completion_category(data)

        def build(store: ConversationStore) -> NotificationInput:
            # the marker is what restart recovery walks: it may go in the same
            # commit only when no root mirror is still to be written after it
            nonlocal marker_left_open
            finish_now = root_mirror is not None or self._root_store is parent_store
            marker_left_open = not finish_now

            def finish_parent_marker() -> bool:
                if finish_now:
                    store._finish_agent_child_unlocked(marker_key)
                return True

            return NotificationInput(
                "child_completion",
                data,
                dedupe_key=child_instance_id,
                after_commit=finish_parent_marker,
            )

        # Mirror a display-only copy onto the root transcript when the effective
        # parent is not root, so a non-root recipient shows one card and the user
        # still sees the completion. The parent is delivered first: the mirror
        # waits on the root store, which every descendant completion shares. The
        # parent's child marker closes only after the mirror is durable, so a
        # crash in between leaves an open marker and restart recovery writes the
        # missing mirror. A refused (sealed) parent writes the mirror before the
        # retry, so a retry that lands at root upgrades it to the recipient's row.
        # That early mirror stays full: its receipt does not exist yet. A mirror
        # written after the receipt is compact and points at it.
        root_mirror: ConversationEntry | None = None

        async def mirror(receipt: tuple[ConversationStore, ConversationEntry] | None = None) -> None:
            nonlocal root_mirror
            if root_mirror is None and self._root_store is not parent_store:
                root_result = await self.produce_to(
                    None,
                    NotificationInput(
                        "child_completion",
                        root_mirror_data(self._root_store, {**data, "display_only": True}, receipt),
                        dedupe_key=child_instance_id,
                    ),
                )
                root_mirror = root_result.entries[0]

        marker_left_open = False
        result, final_store = await self.produce_to_live_parent(
            child_instance_id, build, show=False, before_reroute=mirror,
        )
        if marker_left_open:
            await mirror((final_store, result.entries[0]))
            await self._finish_marker_everywhere(marker_key)
        # child_ended fires once, for the receipt actually created in the store
        # that finally accepted the completion (the effective parent after any
        # re-resolution past a sealed store, which upgrades the root mirror),
        # never for a refused attempt and never for the root display-only mirror.
        notification = (
            result.entries[0] if self._root_store is final_store else root_mirror
        )
        assert notification is not None
        try:
            if result.affected:
                publish_child_ended(
                    child_instance_id, result.entries[0].seq, owner.lifecycle()
                )
        finally:
            # The row is durable: clients get its frames even if child_ended fails.
            self._owner.causal_episodes.associate_member(
                child_instance_id, (entry.id for entry in result.entries)
            )
            if announce is not None:
                announce(notification)
            self._show_new_rows(result)
        return notification

    async def _finish_marker_everywhere(self, marker_key: str) -> None:
        """Close a finished child's marker in every live store that holds it.

        A parent that ends during the mirror wait moves the open marker to an
        ancestor, possibly before this child's parent edge names that ancestor,
        so the edge cannot say where the marker is. A move registers the marker
        in the ancestor before it leaves the source (and closes it there when
        the source lost it meanwhile), so reading deeper stores first and
        repeating until one pass finds none leaves no copy behind.
        """
        for _ in range(len(self._delivery_targets) + 1):
            # sorted copies the items in one C call, so a concurrent register is safe
            deepest_first = sorted(
                self._delivery_targets.items(),
                key=lambda item: -1 if item[0] is None else item[0].count(":"),
                reverse=True,
            )
            holders = [
                target for _target_id, target in deepest_first
                if target.flow.store._child_markers.get(marker_key) is not None
            ]
            if not holders:
                return
            for target in holders:
                try:
                    await self._on_target_loop(
                        target,
                        target.flow.store._commit_storage_command(
                            _FinishAgentChildCommand(marker_key=marker_key)
                        ),
                    )
                except LookupError:
                    if not target.withdrawn:
                        raise  # a withdrawn source store left the snapshot; the next pass skips it

    async def publish_question(
        self,
        *,
        child_instance_id: str,
        question_id: str,
        question: str,
        options: list[str] | None,
        existing: dict | None = None,
    ) -> ConversationStore:
        from .pending_delivery import NotificationInput

        owner = self._run_owner(child_instance_id)
        prompt = f"child {child_instance_id} asks: "
        reply = (
            f"\nAnswer with agent_send to {child_instance_id}; start the message "
            f'with "{reply_prefix(question_id)}".'
        )
        base = owner.lifecycle_notice({
            "origin": "notification",
            "kind": "child_question",
            "child_instance_id": child_instance_id,
            "question_id": question_id,
            "question": question,
            "description": "child question",
            "agent_description": self._owner.description(child_instance_id),
            "status": "pending",
            "text": f"{prompt}{question}{reply}",
            **({"options": list(options)} if options is not None else {}),
        })

        def build(_store: ConversationStore) -> NotificationInput:
            return NotificationInput("child_question", base, dedupe_key=question_id)

        if owner.durable_questions and existing is not None:
            _result, parent_store = await self.produce_to_live_parent(child_instance_id, build)
            await self._record_question_target(owner, existing, parent_store)
        elif owner.durable_questions:
            fact = {
                "question_id": question_id, "question": question, "options": options or [],
                "state": "pending", "held_at_turn_limit": False, "ancestor_target_ids": [],
            }
            async with owner._lock:
                previous = next((q for q in owner.questions() if q["question_id"] == question_id), None)
                if previous is None:
                    await owner.write_questions(fact)
                elif previous["state"] != "pending":
                    return self._live_parent(child_instance_id)[0]
                else:
                    fact = previous
                    base.update(question=fact["question"], text=f"{prompt}{fact['question']}{reply}")
                    base.pop("options", None)
                    if fact["options"]:
                        base["options"] = list(fact["options"])
                _result, parent_store = await self.produce_to_live_parent(child_instance_id, build)
                await self._record_question_target(owner, fact, parent_store)
        else:
            _result, parent_store = await self.produce_to_live_parent(child_instance_id, build)
            self._legacy_pending_questions.setdefault(child_instance_id, set()).add(question_id)
            self._legacy_question_targets[child_instance_id, question_id] = parent_store
            self._owner.notification_lifecycle_changed()
        return parent_store

    async def drain_terminal(self, dead_parent: ConversationStore) -> int:
        """Seal a dead child's store and reroute its late descendant input.

        One store command seals the store and returns the pending notifications
        that must reroute, so nothing new can land in the dead store between the
        seal and the acks below. A still-running grandchild's question/idle/hold
        is re-published to the next live ancestor; a grandchild completion that
        landed after its parent settled is re-published to that ancestor
        (upgrading the root mirror) and acked. Each reroute moves to the next
        live ancestor; idle/hold and completions are acked in the dead store (a
        question is acked by its reroute).
        """

        from .pending_delivery import NotificationInput

        rerouted = await dead_parent.drain_step_delivery_terminal()
        moved = 0
        dead_parent_id = self._target_for_store(dead_parent)
        settled_ids: list[str] = []
        for entry in rerouted:
            kind = entry.data.get("kind")
            child_id = entry.data.get("child_instance_id")
            if type(child_id) is not str:
                continue
            if kind == "agent_completion":
                await self._reroute_completion(entry, child_id)
                settled_ids.append(entry.id)
                moved += 1
                continue
            if not self._owner.owns_running(child_id):
                continue
            if kind == "child_question":
                data = dict(entry.data)
                data.pop("routing_note", None)  # Do not copy the legacy annotation.
                def build(_store, data=data):
                    return NotificationInput("child_question", data, dedupe_key=str(data["question_id"]))

                owner = self._owner.run_transition(child_id)
                if owner is not None and owner.durable_questions:
                    async with owner._lock:
                        question = next((q for q in owner.questions() if q["question_id"] == data["question_id"]), None)
                        if question is not None and question["state"] == "pending":
                            _, target = await self.produce_to_live_parent(child_id, build)
                            await self._record_question_target(owner, question, target)
                        await owner.reconcile_questions()
                else:
                    await self.produce_to_live_parent(child_id, build)
                await self.produce_to(
                    dead_parent_id,
                    NotificationInput(
                        "question_answer_ack",
                        {
                            "child_instance_id": child_id,
                            "question_id": str(data["question_id"]),
                        },
                    ),
                )
            else:
                # Re-publish the notice, then ack it in the dead store.
                await self.produce_to_live_parent(
                    child_id,
                    lambda _store, k=kind, e=entry: NotificationInput(k, dict(e.data)),
                )
                settled_ids.append(entry.id)
            moved += 1
        if settled_ids:
            await dead_parent.acknowledge_staged_delivery(None, tuple(settled_ids))
        return moved

    async def _reroute_completion(
        self, entry: ConversationEntry, child_instance_id: str
    ) -> None:
        """Re-publish a grandchild completion to the dead parent's live ancestor.

        The completion landed in the dead store during window C. Re-publish it to
        the live ancestor and finish that ancestor's marker for the grandchild
        (its key is the grandchild's instance id in the transferred marker).
        """

        from .pending_delivery import NotificationInput

        data = dict(entry.data)

        def build(store: ConversationStore) -> NotificationInput:
            def finish_marker() -> bool:
                for key, marker in store.agent_children().items():
                    if marker.get("child_instance_id") == child_instance_id:
                        store._finish_agent_child_unlocked(key)
                        break
                return True

            return NotificationInput(
                "child_completion",
                data,
                dedupe_key=child_instance_id,
                after_commit=finish_marker,
            )

        await self.produce_to_live_parent(child_instance_id, build)

    async def _record_question_target(self, owner, question: dict, store: ConversationStore) -> None:
        target_id = self._target_for_store(store)
        targets = question["ancestor_target_ids"]
        if target_id not in targets:
            await owner.write_questions({**question, "ancestor_target_ids": [*targets, target_id]})

    async def reconcile_questions(self, child_id: str, questions: tuple[dict, ...]) -> None:
        from .pending_delivery import NotificationInput

        for q in questions:
            if q["state"] == "pending":
                if not q["ancestor_target_ids"]:
                    await self.publish_question(
                        child_instance_id=child_id, question_id=q["question_id"],
                        question=q["question"], options=q["options"] or None,
                        existing=q,
                    )
                continue
            item = NotificationInput(
                "question_answer_ack" if q["state"] == "answered" else "child_question_close",
                {"child_instance_id": child_id, "question_id": q["question_id"], **(
                    {"reason": "canceled", CHILD_CATEGORY: "question_withdrawn"} if q["state"] == "withdrawn" else {}
                )},
            )
            _, live_store = await self.produce_to_live_parent(child_id, lambda _store, item=item: item)
            live_id = self._target_for_store(live_store)
            for target_id in q["ancestor_target_ids"]:
                if target_id == live_id:
                    continue
                if target_id in self._delivery_targets:
                    await self.produce_to(target_id, item)
                else:
                    await await_joined_offload(self._settle_inactive_question, child_id, target_id, item)

    def _settle_inactive_question(self, child_id: str, target_id: str, item: DeliveryInput) -> None:
        from .pending_delivery import NotificationInput

        root = self._root_store
        segments = child_run_segments(root.session_id, target_id)
        child = child_run_segments(root.session_id, child_id)
        if len(segments) >= len(child) or child[:len(segments)] != segments:
            raise ValueError("question target is not an ancestor")
        path = root.session_dir
        for segment in segments:
            path = path / "agents" / str(segment)
        if not path.is_dir():
            return
        with ConversationStore(path.parent, session_id=path.name, _storage_lease=root._storage_lease) as store:
            if isinstance(item, NotificationInput) and CHILD_CATEGORY in item.data:
                item = replace(item, data=_recipient_data(store, item.data, root=False))
            store._commit_delivery_input(item)

    def question_answered(self, child_instance_id: str, question_id: str) -> None:
        questions = self._legacy_pending_questions.get(child_instance_id)
        if questions is None:
            return
        questions.discard(question_id)
        self._legacy_question_targets.pop((child_instance_id, question_id), None)
        self._owner.notification_lifecycle_changed()
        if not questions:
            self._legacy_pending_questions.pop(child_instance_id, None)

    async def close_questions(self, child_instance_id: str, *, reason: str) -> int:
        from .pending_delivery import NotificationInput

        for question_id in self._legacy_pending_questions.pop(child_instance_id, ()):
            self._legacy_question_targets.pop((child_instance_id, question_id), None)
        self._owner.notification_lifecycle_changed()
        data = {"child_instance_id": child_instance_id, "reason": reason, CHILD_CATEGORY: "question_withdrawn"}
        # only a store that holds this child's open card writes a row; a close
        # into any other store is a lock, reload, and empty commit
        with self._question_stores_lock:
            question_stores = self._question_stores.pop(child_instance_id, set())
        targets_by_store = {
            id(target.flow.store): (target_id, target)
            for target_id, target in tuple(self._delivery_targets.items())
            if target.flow.store in question_stores
        }
        targets = tuple(
            targets_by_store[id(store)]
            for store in self._owner.conversation_stores()
            if id(store) in targets_by_store
        )
        reservations = tuple(
            (target, asyncio.get_running_loop().create_future()) for _target_id, target in targets
        )
        for target, reservation in reservations:
            target.accepted.add(reservation)
        try:
            results = []
            for target_id, target in targets:
                result = await self._produce_to_target(target, NotificationInput(
                    "child_question_close",
                    _recipient_data(target.flow.store, data, root=target_id is None),
                ))
                self._show_new_rows(result)
                results.append(result)
        finally:
            for target, reservation in reservations:
                target.accepted.discard(reservation)
                if not reservation.done():
                    reservation.set_result(None)
        return sum(result.affected for result in results)

    def _target_for_store(self, store: ConversationStore) -> str | None:
        for target_id, target in self._delivery_targets.items():
            if target.flow.store is store:
                return target_id
        raise LookupError(f"no live delivery flow for store {store.session_id!r}")

    def _live_parent(
        self, child_instance_id: str
    ) -> tuple[ConversationStore, str | None]:
        store, parent_id = self._owner.parent_edge(child_instance_id, self._root_store)
        visited = {child_instance_id}
        while parent_id is not None and (
            parent_id not in self._wakes or store.pending_prompt_queue.seal.drained
        ):
            if parent_id in visited:
                return self._root_store, None
            visited.add(parent_id)
            store, parent_id = self._owner.parent_edge(parent_id, self._root_store)
        return store, parent_id
