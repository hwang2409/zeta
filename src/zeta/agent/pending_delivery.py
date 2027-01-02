"""Own pending-prompt sends, resume recovery, delivery, and acknowledgement."""

from __future__ import annotations

import asyncio
import copy
import logging
import re
import time
from collections.abc import (
    Awaitable,
    Callable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from ..core.checkpoints import ConversationEntry
from ..core.child_notice import board_only
from ..core.child_questions import answer_question_id
from ..core.child_runs import read_agent_status
from ..core.delivery_tool_policy import (
    DeliveryPolicyBinding,
    PolicyError,
    binding_owners,
    combine_policy_owners,
    read_policy_bounds,
)
from ..core.delivery_tool_policy._deferred import DeferredPolicies
from ..core.store import (
    ConversationStore,
    PendingPromptCommitTimeoutError,
    PendingPromptsClosedError,
)
from ..core.store._delivery_fold import is_waking_notification, staged_notification_ids
from ..core.store._pending_prompts import (
    PENDING_PROMPT_ID_METADATA,
    PendingPromptWriterReloadedError,
)
from ..core.store._step_delivery import (
    _MUTATION_ONLY_KINDS,
    DeliveryInput,
    DeliveryPublications,
    DeliverySource,
    NotificationInput,
    ProducerResult,
    PromptInput,
    StagedDelivery,
    TerminalIntent,
    TerminalSettlement,
    is_reserved_watch_notice,
    validate_delivery_input,
)
from ..core.store.notification_context import association_event
from ..protocol.types import (
    ErrorInfo,
    Message,
    MessageOrigin,
    StreamEvent,
    StreamEventType,
)
from ..submission.notification_retry import NotificationFailure, stops_automatic_retry
from ._delivery_notifications import (
    _notification_digest,
    _select_notification_delivery,
    without_delivered_ordinary_updates,
)
from .conversation_channel import ConversationChannel, has_follow_up_loop

if TYPE_CHECKING:
    from ..core.context import ContextAssembler
    from ..core.context_parts.admission import AdmittedSessionRequest
    from ..core.store._client_delivery import ClientSteeringClaim
    from ..tools.registry import ToolDefinition
    from ..watch.dispatch import WatchClaim, WatchDispatch
    from .background_owner import BackgroundAgentOwner

# Off-loop wait for the child store lock; one child fsync took 1.1 s on a loaded host.
AGENT_SEND_COMMIT_TIMEOUT_SECONDS = 10.0
SHUTDOWN_DELIVERY_TIMEOUT_SECONDS = 1.0
_PREVIEW_WHITESPACE = re.compile(r"\s+")
_LOGGER = logging.getLogger(__name__)


def delivery_preview(text: str) -> str:
    """Return the shared bounded one-line delivery preview."""

    normalized = _PREVIEW_WHITESPACE.sub(" ", text).strip()
    if len(normalized) <= 120:
        return normalized
    return normalized[:119] + "…"


RequestCause = Literal["after_tools", "terminal_fallback", "idle_start", "retry"]
NotificationMatch = Callable[[ConversationEntry], bool]
WaitOutcome = Literal["notification", "input", "timeout"]
WakeInputs = frozenset[tuple[str, str]]
# the consumer wake a running turn could not take: owed, or taken by a claim that may end unsent
OwedWake = Literal["none", "pending", "claimed"]


@dataclass(frozen=True, slots=True)
class _InboxWake:
    inputs: WakeInputs
    acknowledged_ids: frozenset[str]


@dataclass(frozen=True, slots=True)
class PreparedRequest:
    messages: tuple[Message, ...]
    notification_ids: tuple[str, ...] = ()
    prompt_id: str | None = None
    has_steering: bool = False
    overflow_message: str | None = None
    deferred_low_capacity: bool = False
    low_capacity_notice: str | None = None
    admitted_request: AdmittedSessionRequest | None = None
    watch: WatchClaim | None = None
    watch_stamp: tuple | None = None
    watch_generation: int | None = None
    # Live code-mode definitions at schema capture; later steps only narrow it.
    code_authority: Mapping[str, ToolDefinition] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def has_active_delivery(self) -> bool:
        return bool(self.prompt_id or self.notification_ids)



@dataclass(frozen=True, slots=True)
class DeliveryClaim:
    staged: StagedDelivery
    binding: DeliveryPolicyBinding | None


@dataclass(frozen=True, slots=True)
class TerminalResult:
    pending: bool
    closed_empty: bool


def delivery_disposition(
    flow: StepDeliveryFlow,
    prepared: PreparedRequest,
    *,
    notification_turn: bool,
    notice_sink: Callable[[str], None] | None,
) -> Literal["dispatch", "deferred"] | ErrorInfo:
    if prepared.low_capacity_notice is not None and notice_sink is not None:
        notice_sink(prepared.low_capacity_notice)
    if prepared.deferred_low_capacity and notification_turn:
        flow.release_active(stopped=True)
        return "deferred"
    if prepared.overflow_message is not None:
        flow.release_active(stopped=True)
        return ErrorInfo("context_length_exceeded", prepared.overflow_message)
    return "dispatch"


class StepDeliveryFlow:
    """Own production, request staging, and acknowledgement for one store."""

    def __init__(
        self,
        store: ConversationStore,
        *,
        wake_sink: Callable[[DeliverySource], None] | None = None,
        context_assembler: ContextAssembler | None = None,
        causal_episodes: Any | None = None,
        deferred_policies: DeferredPolicies | None = None,
    ) -> None:
        self.store = store
        self.watch_dispatch: WatchDispatch | None = None
        self._loop = asyncio.get_running_loop()
        self._wake_sink = wake_sink
        self._context_assembler = context_assembler
        self._causal_episodes = causal_episodes
        self._suppressed_ids: set[str] = set()
        self._edges: set[DeliverySource] = set()
        self._claim: DeliveryClaim | None = None
        self._owed_wake: OwedWake = "none"
        self._announced_context_rows: set[str] = set()
        # cards claimed for a request no provider accepted yet, and those a failed turn showed
        self._claimed_cards: dict[str, ConversationEntry] = {}
        self._unaccepted_shown: set[str] = set()
        # inputs of a wake whose automatic retry stopped; new input or a capacity change wakes again
        self._stopped_wake: WakeInputs | None = None
        self._policies = deferred_policies or DeferredPolicies(store)
        self._active_steering: ClientSteeringClaim | None = None
        self._prompt_priority: str | None = None
        self._low_capacity_notifications = False
        self._last_inbox_wake: _InboxWake | None = None
        self._low_capacity_notice_emitted = False
        self._initialize_lock = asyncio.Lock()
        self._input_admission_lock = asyncio.Lock()
        self._stalled_notice_published = False
        self._stalled_had_wake_source = False
        self._initialized = False
        self.question_settlement = False
        self._tool_reserve: tuple[list[Mapping[str, Any]], int] | None = None
        self._waiters: list[tuple[NotificationMatch, asyncio.Future[WaitOutcome]]] = []

    async def initialize(self) -> None:
        """Warm the isolated writer before this flow accepts timed input."""

        self._require_owner_loop()
        if self._initialized:
            return
        async with self._initialize_lock:
            if not self._initialized:
                await self.store.warm_step_delivery_writer()
                self._initialized = True

    async def reserved_tool_tokens(
        self, tool_schemas: Sequence[Mapping[str, Any]]
    ) -> int:
        """Return the context budget the request's tool schemas take."""

        assembler = self._context_assembler
        if assembler is None:
            return 0
        cached = self._tool_reserve
        if cached is not None and cached[0] == list(tool_schemas):
            return cached[1]
        tokens = await asyncio.to_thread(assembler.estimate_tool_schemas, tool_schemas)
        # a copy: registry schemas are edited in place, which would hide a change
        self._tool_reserve = (copy.deepcopy(list(tool_schemas)), tokens)
        return tokens

    async def produce(self, item: DeliveryInput, /) -> ProducerResult:
        source = validate_delivery_input(item)
        self._require_owner_loop()
        await self.initialize()
        async with self._input_admission_lock:
            commit_window = (
                max(0.0, item.deadline - time.monotonic())
                if isinstance(item, PromptInput) and item.deadline is not None
                else None
            )
            return_committed_on_cancel = (
                isinstance(item, PromptInput)
                and item.origin is MessageOrigin.AGENT_SEND
            )
            try:
                result = await self.store.commit_delivery_input(
                    item, return_committed_on_cancel=return_committed_on_cancel
                )
            except PendingPromptWriterReloadedError:
                if not isinstance(item, PromptInput) or item.deadline is None:
                    raise
                assert commit_window is not None
                retry = replace(item, deadline=time.monotonic() + commit_window)
                result = await self.store.commit_delivery_input(
                    retry, return_committed_on_cancel=return_committed_on_cancel
                )
            if (
                isinstance(item, NotificationInput) and item.kind == "child_completion"
                and result.affected and any(board_only(entry.data) for entry in result.entries)
            ):
                # Explicit waits observe receipts independently of frontend wake debt.
                self._wake_waiters("notification")
            if isinstance(item, PromptInput) and self.store.pending_prompt_queue.explicit_finish_report_snapshot() is not None:
                # The send committed before finish, but its continuation lost
                # the race. Its receipt is still valid; do not re-arm a wake.
                return result
            changed = (
                bool(result.affected) if isinstance(item, NotificationInput) and item.kind == "child_completion"
                else result.changed
            )
            if changed and not (
                isinstance(item, NotificationInput)
                and (
                    item.kind in _MUTATION_ONLY_KINDS
                    or not any(
                        is_waking_notification(entry.data) and not board_only(entry.data)
                        for entry in result.entries
                    )
                )
            ):
                # a claim that staged this input in between holds it: no edge,
                # but the consumer still wakes, since that claim may never send
                if not self._already_staged(result.entries):
                    self._edges.add(source)
                self._wake(source)
            return result

    async def publish_stalled(
        self,
        can_wake_again: Callable[[], bool],
        publish: Callable[[], Awaitable[ConversationEntry | None]],
    ) -> Literal["published", "suppressed", "already_published"]:
        """Publish once when no model-visible work can wake this idle flow."""

        self._require_owner_loop()
        await self.initialize()
        async with self._input_admission_lock:
            if can_wake_again():
                self._stalled_had_wake_source = True
                return "suppressed"
            if self._stalled_had_wake_source:
                self._stalled_notice_published = False
                self._stalled_had_wake_source = False
            if self._stalled_notice_published:
                return "already_published"
            commit = asyncio.create_task(publish())
            deferred_cancel = False
            while not commit.done():
                try:
                    await asyncio.shield(commit)
                except asyncio.CancelledError:
                    deferred_cancel = True
                    current = asyncio.current_task()
                    if current is not None:
                        current.uncancel()
            commit.result()
            self._stalled_notice_published = True
            if deferred_cancel:
                raise asyncio.CancelledError
            return "published"

    def reset_stalled_episode(self) -> None:
        """Start a new stalled episode after external input starts a turn."""

        self._stalled_notice_published = False
        self._stalled_had_wake_source = False

    def wake(self, source: DeliverySource) -> None:
        if source not in {"prompt", "notification"}:
            raise ValueError("unknown delivery source")
        self._on_owner_loop(self._arm_edge, source)

    def wake_watch_admission(self) -> None:
        # A candidate owns a separate edge even when ordinary capacity is zero.
        if self._wake_sink is not None:
            self._wake_sink("notification")

    def activate_watch(self, prepared: PreparedRequest) -> None:
        claim = prepared.watch
        assert claim is not None
        notice = self.store.delivery_fold.active_notifications[claim.row.watch_id]
        self._claim = DeliveryClaim(StagedDelivery(
            claim.message, (notice.id,), None, None, False, False, DeliveryPublications((notice,)),
            (notice.id, notice.seq),
        ), None)

    def undelivered_notifications(
        self, match: NotificationMatch
    ) -> tuple[ConversationEntry, ...]:
        """Return matching pending notifications and board-only completion receipts.

        A read only: nothing is acknowledged. Only admitted events go to the model.
        """

        fold = self.store.delivery_fold
        visible = (
            entry for entry in fold.active_notifications.values()
            if is_waking_notification(entry.data) and match(entry)
        )
        receipts = (
            entry for entry in fold.completions_by_child.values()
            if board_only(entry.data) and match(entry)
        )
        return tuple(sorted((*visible, *receipts), key=lambda entry: entry.seq))

    async def wait_for_notification(
        self, match: NotificationMatch, timeout: float
    ) -> WaitOutcome:
        """Wait until a notification ``match`` selects commits, new input arrives,
        or ``timeout`` passes. It acknowledges nothing; a cancel ends it at once.
        """

        self._require_owner_loop()
        if self.store.has_pending_client_steering or any(
            prompt_id != self.active_prompt_id
            for prompt_id in self.store.delivery_fold.active_prompts
        ):
            return "input"
        waiter = (match, self._loop.create_future())
        self._waiters.append(waiter)
        try:
            async with asyncio.timeout(timeout):
                return await waiter[1]
        except TimeoutError:
            return "timeout"
        finally:
            self._waiters.remove(waiter)

    def input_arrived(self) -> None:
        """End every notification wait: user input must not wait behind a script."""

        self._on_owner_loop(self._wake_waiters, "prompt")

    def _on_owner_loop(self, callback: Callable[[DeliverySource], None], source: DeliverySource) -> None:
        try:
            owner_loop = asyncio.get_running_loop() is self._loop
        except RuntimeError:
            owner_loop = False
        if owner_loop:
            callback(source)
        else:
            self._loop.call_soon_threadsafe(callback, source)

    def _wake_waiters(self, source: DeliverySource) -> None:
        for match, future in self._waiters:
            if future.done():
                continue
            if source == "prompt":
                future.set_result("input")
            elif self.undelivered_notifications(match):
                future.set_result("notification")

    async def prepare_request(
        self, cause: RequestCause, assembled: Sequence[Message],
        tool_schemas: Sequence[Mapping[str, Any]] = (), *,
        prefer_question_answer: bool = False,
        include_update_digest: bool = False,
    ) -> PreparedRequest:
        """Prepare a delivery-only request for a consumer without native tools."""
        claim = await self.claim_request(
            cause,
            prefer_question_answer=prefer_question_answer, include_update_digest=include_update_digest,
        )
        if claim.binding is not None:
            self.release_active()
            raise PolicyError
        request = await self.materialize_claim(claim, assembled, tool_schemas)
        while request.overflow_message is not None and (fallback := self.defer_claim(claim, None)) is not None:
            claim = fallback
            request = await self.materialize_claim(claim, assembled, tool_schemas)
        return request

    @property
    def _active(self) -> StagedDelivery | None:
        return self._claim.staged if self._claim is not None else None

    async def claim_request(
        self,
        cause: RequestCause,
        *,
        foreground: DeliveryPolicyBinding | None = None,
        prefer_question_answer: bool = False,
        include_update_digest: bool = False,
        fleet_only: bool = False,
    ) -> DeliveryClaim:
        """Persist exact membership and publish authority in root causal order."""
        self._require_owner_loop()
        if cause == "retry" and self._claim is not None:
            return self._claim
        try:
            await self.initialize()
            if not fleet_only and cause != "retry" and self._active_steering is None and self._prompt_priority is None:
                self._active_steering = self.store.claim_client_steering()
            self._edges.clear()
            assembler = self._context_assembler
            # Membership is durable before authority is resolved. A steer that
            # commits in between is published first, so resolution sees it.
            staged = await self.store.stage_delivery_request(
                None if assembler is None else assembler.delivery_notification_budget,
                None if assembler is None else assembler.estimate_messages,
                partial(_select_notification_delivery, fleet_only=True) if fleet_only else _select_notification_delivery,
                ignore_prompts=self.question_settlement or fleet_only,
                prefer_question_answer=prefer_question_answer,
                include_update_digest=include_update_digest and self._active_steering is None,
            )
            self._claim = DeliveryClaim(staged, None)
            pending = self.store.delivery_fold.active_notifications
            self._claimed_cards = {
                entry_id: entry for entry_id, entry in self._claimed_cards.items() if entry_id in pending
            }
            self._claimed_cards.update((entry.id, entry) for entry in staged.publications.notifications)
            if self._owed_wake == "pending":
                # this claim takes the owed wake; settle_owed_wake returns it if input stays pending
                self._owed_wake = "claimed"
            self._drop_edges_staged_by(staged)
            if staged.more_prompts:
                self._edges.add("prompt")
            if staged.more_notifications and self._has_waking_notifications(staged.notification_ids):
                self._edges.add("notification")
            bounds = {
                bound for entry in staged.publications.notifications
                for bound in read_policy_bounds(entry.data)
            }
            if any(bound.root_session_id != self._policies.root.session_id for bound in bounds):
                raise PolicyError
            async with self._policies.publication_lock:
                owners = await self._policies.resolve_locked(bounds)
                if owners.keys() != {bound.causal_policy_id for bound in bounds}:
                    raise PolicyError
                inherited = binding_owners(foreground)
                binding = foreground if all(owner in inherited for owner in owners.values()) else (
                    combine_policy_owners((*inherited, *owners.values()))
                )
                self._claim = DeliveryClaim(staged, binding)
                return self._claim
        except BaseException:
            self.release_active()
            # The writer may have finished staging before cancellation reached
            # its result handoff. Neither staging nor release acknowledges input.
            self.initialize_resident_edges()
            raise

    def announce_notification_context(self, claim: DeliveryClaim) -> StreamEvent | None:
        staged = claim.staged
        if staged.notification_source is None or staged.notification_message is None:
            return None
        row_id, seq = staged.notification_source
        if row_id in self._announced_context_rows:
            return None
        data = association_event(staged.notification_message)
        if data is None:
            return None
        self._announced_context_rows.add(row_id)
        return StreamEvent(StreamEventType.NOTIFICATION_CONTEXT_ASSOCIATED, data=data, row_seq=seq)

    async def reserved_claim_tokens(self, claim: DeliveryClaim, schemas: Sequence[Mapping[str, Any]]) -> int:
        assembler = self._context_assembler
        if assembler is None:
            return 0
        suffix = self._compose(claim.staged, (), self._active_steering).messages
        return await self.reserved_tool_tokens(schemas) + await asyncio.to_thread(assembler.estimate_messages, suffix)

    async def assembly_overflow(self, claim: DeliveryClaim, error: str) -> PreparedRequest:
        assembler = self._context_assembler
        assert assembler is not None
        steering = self._active_steering
        if steering is not None:
            suffix = steering.messages
        elif claim.staged.prompt_message is not None:
            suffix = (claim.staged.prompt_message,)
        else:
            return PreparedRequest((), overflow_message=error)
        tokens = await asyncio.to_thread(assembler.estimate_messages, suffix)
        if tokens > assembler.estimator_token_budget:
            return self._request_overflow(claim.staged, steering, tokens, assembler.estimator_token_budget)
        return PreparedRequest((), overflow_message=error)

    def defer_claim(self, claim: DeliveryClaim, foreground: DeliveryPolicyBinding | None) -> DeliveryClaim | None:
        """Defer an irreducible suffix without acknowledging its dropped inputs."""
        assert claim is self._claim
        staged = claim.staged
        steering = self._active_steering is not None
        if not staged.notification_ids and not (steering and staged.prompt_id):
            # Final overflow: nothing staged reached the provider, so none of it
            # stays in the active suffix that a later step could acknowledge.
            self._claim = DeliveryClaim(self._request_active(staged, notification=False, prompt=False), claim.binding)
            return None
        if steering and staged.prompt_id is not None:
            self._prompt_priority = staged.prompt_id
            self._edges.add("prompt")
        if staged.publications.notifications:
            self._edges.add("notification")
        # A notification-only wake without a dispatchable suffix is deferred,
        # not sent as an unrelated request under the foreground policy.
        self._claim = DeliveryClaim(self._request_active(staged, notification=False, prompt=not steering), foreground)
        return self._claim

    async def materialize_claim(
        self, claim: DeliveryClaim, assembled: Sequence[Message],
        tool_schemas: Sequence[Mapping[str, Any]] = (),
    ) -> PreparedRequest:
        assert claim is self._claim
        staged = claim.staged
        steering = self._active_steering
        request = self._compose(staged, assembled, steering)
        assembler = self._context_assembler
        if assembler is None:
            return request
        from ..core.context import BudgetExceeded

        try:
            admitted = await assembler.admit_request(request.messages, tool_schemas)
        except BudgetExceeded:
            if staged.notification_ids:
                # Notifications that do not fit take the low-capacity deferral;
                # the caller's context stays as supplied.
                request_tokens = await asyncio.to_thread(assembler.estimate_request, request.messages, tool_schemas)
                return self._request_overflow(staged, steering, request_tokens, assembler.estimator_token_budget)
            # The fixed suffix does not fit beside the schemas. Rebuild the
            # context once for the same frozen claim; never restage.
            reserve = await self.reserved_claim_tokens(claim, tool_schemas)
            try:
                context = await assembler.assemble(force=True, emergency=True, reserved_estimator_tokens=reserve)
            except BudgetExceeded:
                context = await assembler.assemble(force=True, emergency=True)
            request = self._compose(staged, context, steering)
            try:
                admitted = await assembler.admit_request(request.messages, tool_schemas)
            except BudgetExceeded:
                request_tokens = await asyncio.to_thread(assembler.estimate_request, request.messages, tool_schemas)
                return self._request_overflow(staged, steering, request_tokens, assembler.estimator_token_budget)
        return replace(self._mark_capacity(request, staged), admitted_request=admitted)

    def _request_overflow(
        self,
        staged: StagedDelivery,
        steering: ClientSteeringClaim | None,
        request_tokens: int,
        budget: int,
    ) -> PreparedRequest:
        if staged.prompt_id is not None:
            self._prompt_priority = staged.prompt_id
            self._edges.add("prompt")
        overflow = (
            "the pending message was not sent: it does not fit in this model's context "
            f"window ({request_tokens} of {budget} tokens). compact the context or switch to a larger model."
            if steering is None else
            "your message was not sent: it is larger than this model's context "
            f"window ({request_tokens} of {budget} tokens). shorten it and resend it, or switch to a larger model."
        )
        return PreparedRequest((), overflow_message=overflow)

    @staticmethod
    def _without_staged(
        assembled: Sequence[Message], staged: StagedDelivery
    ) -> list[Message]:
        notification_ids = frozenset(staged.notification_ids)
        return [
            projected
            for message in assembled
            if (
                staged.prompt_id is None
                or message.metadata.get(PENDING_PROMPT_ID_METADATA) != staged.prompt_id
            )
            and not notification_ids.intersection(staged_notification_ids(message.metadata))
            and not (
                staged.prompt_message is not None
                and staged.prompt_message.metadata.get(PENDING_PROMPT_ID_METADATA)
                is None
                and message == staged.prompt_message
            )
            and (projected := without_delivered_ordinary_updates(message)) is not None
        ]

    def _mark_capacity(self, request: PreparedRequest, selected: StagedDelivery) -> PreparedRequest:
        deferred = (
            selected.more_notifications and selected.notification_message is None
        )
        notice = None
        if deferred:
            self._low_capacity_notifications = True
            if not self._low_capacity_notice_emitted:
                count = sum(
                    is_waking_notification(entry.data)
                    for entry in self.store.delivery_fold.active_notifications.values()
                )
                record_path = str(self.store.path)
                if len(record_path) > 240:
                    record_path = "…" + record_path[-239:]
                notice = (
                    f"{count} background updates waiting; context too small to show "
                    f"them; full records: {record_path}"
                )
                self._low_capacity_notice_emitted = True
        else:
            self._low_capacity_notifications = False
            self._low_capacity_notice_emitted = False
        return replace(
            request,
            deferred_low_capacity=deferred,
            low_capacity_notice=notice,
        )

    def _compose(
        self,
        staged: StagedDelivery,
        assembled: Sequence[Message],
        steering: ClientSteeringClaim | None,
        *,
        include_notification: bool = True,
        include_prompt: bool = True,
    ) -> PreparedRequest:
        context = self._without_staged(assembled, staged)
        if include_notification and staged.notification_message is not None:
            context.append(staged.notification_message)
        if include_prompt and staged.prompt_message is not None:
            context.append(staged.prompt_message)
        if steering is not None:
            context.extend(steering.messages)
        return PreparedRequest(
            tuple(context),
            staged.notification_ids if include_notification else (),
            staged.prompt_id if include_prompt else None,
            has_steering=steering is not None,
        )

    @staticmethod
    def _request_active(
        staged: StagedDelivery,
        *,
        notification: bool,
        prompt: bool = True,
    ) -> StagedDelivery:
        return StagedDelivery(
            staged.notification_message if notification else None,
            staged.notification_ids if notification else (),
            staged.prompt_message if prompt else None,
            staged.prompt_id if prompt else None,
            staged.more_prompts or bool(staged.prompt_id and not prompt),
            staged.more_notifications or bool(staged.publications.notifications and not notification),
            DeliveryPublications(
                staged.publications.notifications if notification else (),
                staged.publications.delivered_prompt if prompt else None,
            ),
            staged.notification_source if notification else None,
        )

    @property
    def has_model_visible_delivery(self) -> bool:
        return bool(self.pending_ids())

    @property
    def active_publications(self) -> DeliveryPublications:
        active = self._active
        return active.publications if active is not None else DeliveryPublications()

    def accepted_publications(self) -> DeliveryPublications:
        """The cards of the request a provider accepted, less those a failed turn already showed."""
        publications = self.active_publications
        accepted = {entry.id for entry in publications.notifications}
        for entry_id in accepted:
            self._claimed_cards.pop(entry_id, None)
        shown = accepted & self._unaccepted_shown
        self._unaccepted_shown -= shown
        return replace(
            publications,
            notifications=tuple(entry for entry in publications.notifications if entry.id not in shown),
        )

    def unaccepted_publications(self, *, woken: bool) -> DeliveryPublications:
        """Cards of a failed turn that no provider accepted: what it claimed, and on a wake what
        woke it. Each shows once while it stays pending."""
        pending = self.store.delivery_fold.active_notifications
        self._unaccepted_shown.intersection_update(pending)
        candidates = dict(self._claimed_cards)
        self._claimed_cards.clear()
        if woken:
            candidates.update(
                (entry.id, entry) for entry in self.store.agent_notifications()
                if entry.id not in self._suppressed_ids and is_waking_notification(entry.data)
            )
        cards = tuple(sorted(
            (entry for entry_id, entry in candidates.items()
             if entry_id in pending and entry_id not in self._unaccepted_shown),
            key=lambda entry: entry.seq,
        ))
        self._unaccepted_shown.update(entry.id for entry in cards)
        return DeliveryPublications(notifications=cards)

    async def acknowledge_active(self) -> DeliveryPublications:
        """Durably acknowledge the fixed suffix selected for provider evidence."""

        self._require_owner_loop()
        await self.initialize()
        active = self._active
        if active is None:
            return DeliveryPublications()
        publications = await self.store.acknowledge_staged_delivery(
            active.prompt_id, active.notification_ids
        )
        active_ids = active.notification_ids + (
            () if active.prompt_id is None else (active.prompt_id,)
        )
        self._suppressed_ids.difference_update(active_ids)
        if self._causal_episodes is not None:
            self._causal_episodes.release_staged(active_ids)
        if active.prompt_id is not None and active.prompt_id == self._prompt_priority:
            self._prompt_priority = None
        self._claim = None
        self._release_steering()
        return publications

    def pending_ids(self) -> tuple[str, ...]:
        """Return live durable ids that can cause a post-cap provider turn."""

        ids = tuple(self.store.delivery_fold.active_prompts)
        ids += tuple(
            entry_id
            for entry_id, entry in self.store.delivery_fold.active_notifications.items()
            if is_waking_notification(entry.data)
        )
        return tuple(item_id for item_id in ids if item_id not in self._suppressed_ids)

    def suppress_pending(self, staged_ids: tuple[str, ...]) -> None:
        """Keep exhausted input durable without repeatedly waking the model."""

        self._suppressed_ids.update(staged_ids)
        if not self.pending_ids():
            self._edges.clear()

    async def publish_active_steering(self) -> None:
        """Publish once at provider start, even when the request is retried."""

        claim = self._active_steering
        if claim is not None:
            try:
                await self.store.deliver_client_steering(claim)
            finally:
                if self.store.client_steering_claim is not claim:
                    self._active_steering = None

    def _release_steering(self) -> None:
        claim = self._active_steering
        if claim is not None and self.store.client_steering_claim is claim:
            self.store.release_client_steering_claim(claim)
        self._active_steering = None

    def release_active(self, *, stopped: bool = False) -> None:
        """Re-arm a staged request that ended before provider acknowledgement.

        ``stopped``: the turn ends on this claim on purpose (overflow, a
        low-capacity hold, no progress, a refused dispatch), so the wake the
        claim took is dropped: a wake would meet the same condition with
        nothing new. Its input waits for new input.
        """

        self._require_owner_loop()
        if stopped and self._owed_wake == "claimed":
            self._owed_wake = "none"
        self._release_steering()
        staged = self._active
        if staged is None:
            return
        if staged.prompt_id is not None:
            self._edges.add("prompt")
        if any(not is_reserved_watch_notice(entry) for entry in staged.publications.notifications):
            self._edges.add("notification")
        if self._prompt_priority is not None:
            self._edges.add("prompt")
        self._claim = None

    async def settle_terminal(self) -> TerminalSettlement:
        """Settle a terminal run: deliver a prompt, or close admission and fold.

        One atomic store command classifies, acks and closes every staged input,
        so there is no admit-vs-commit window to re-check. The edges are updated
        to match: a pending prompt keeps the delivery branch; otherwise the run
        finalizes.
        """

        self._require_owner_loop()
        await self.initialize()
        settled = await self.store.settle_step_delivery_terminal(
            frozenset(self._suppressed_ids)
        )
        if settled.prompt_pending:
            self._edges.add("prompt")
        else:
            self._edges.clear()
        return settled

    def finish_admitted(self) -> None:
        """Retire wakes after explicit finish durably closed admission."""
        self._require_owner_loop()
        self._edges.clear()
        self._owed_wake = "none"

    async def admit_terminal(self, intent: TerminalIntent) -> TerminalResult:
        """Atomically decide whether terminal processing has durable input."""

        self._require_owner_loop()
        await self.initialize()
        if intent not in {
            "segment_end",
            "finish_gate_wait",
            "finish_gate_timeout",
            "foreground_end",
            "idle_wake",
            "finish",
            "nudge",
        }:
            raise ValueError("unknown terminal intent")
        pending, closed = await self.store.admit_step_delivery_terminal(intent)
        prompt_pending = bool(self.store.delivery_fold.active_prompts)
        if self._low_capacity_notifications and not prompt_pending:
            pending = False
        if pending and (ids := self.pending_ids()):
            fold = self.store.delivery_fold
            # An idle wake seeds level state like initialize_resident_edges: a reserved watch
            # input wakes only through its watch dispatch, whose turn never clears these edges.
            if intent != "idle_wake" or any(
                item in fold.active_prompts or not is_reserved_watch_notice(fold.active_notifications[item])
                for item in ids
            ):
                self._edges.update(("prompt", "notification"))
        elif pending:
            pending = False
        return TerminalResult(pending, closed)

    def pending_preview(self) -> str:
        """Name each durable input that blocks a terminal call, without its text.

        The input itself is delivered on the next turn; repeating its text here
        would put it into the model context twice.
        """

        fold = self.store.delivery_fold
        prompts = len(fold.active_prompts)
        lines = [f"{prompts} follow-up message(s)"] if prompts else []
        for entry in fold.active_notifications.values():
            if not is_waking_notification(entry.data):
                continue
            digest = _notification_digest(entry)
            label = " ".join(
                str(digest[key])
                for key in ("kind", "child_instance_id", "status")
                if digest[key]
            )
            lines.append(label)
        shown = "\n".join("- " + line for line in lines[:5])
        if len(lines) > 5:
            shown += f"\n- … (+{len(lines) - 5} more)"
        return shown

    def owe_wake(self) -> None:
        """Record a consumer wake that the running turn cannot take now."""

        self._owed_wake = "pending"

    def settle_owed_wake(self) -> bool:
        """End the turn's owed wake; True means wake the consumer once now.

        Call after ``release_active``. An owed wake, or one a claim took, is
        paid while an edge is still pending: a claim released unsent, a failed
        or cancelled request, or notifications deferred around a sent prompt.
        An acked claim leaves no edge, so it wakes nothing. A turn woken by
        this wake starts with none owed, so a repeat failure cannot loop.
        """

        owed, self._owed_wake = self._owed_wake, "none"
        return owed != "none" and self.has_pending_edge

    @property
    def has_waking_notifications(self) -> bool:
        return self._has_waking_notifications()

    def _has_waking_notifications(self, excluding: tuple[str, ...] = ()) -> bool:
        return any(
            entry.id not in excluding
            and entry.id not in self._suppressed_ids
            and is_waking_notification(entry.data)
            and not is_reserved_watch_notice(entry)
            for entry in self.store.delivery_fold.active_notifications.values()
        )

    def initialize_resident_edges(self) -> None:
        """Seed level state from the already-loaded resident store."""

        if self.store.pending_prompt_queue._pending_unlocked():
            self._edges.add("prompt")
        if self.has_waking_notifications:
            self._edges.add("notification")

    def wake_inputs(self) -> WakeInputs:
        """Snapshot the live model inputs; inbox rescan rows retain the same message IDs."""
        fold = self.store.delivery_fold
        inputs = {
            ("prompt", item_id) for item_id in fold.active_prompts
            if item_id not in self._suppressed_ids
        }
        if not self._low_capacity_notifications:
            for item_id, entry in fold.active_notifications.items():
                if item_id in self._suppressed_ids or not is_waking_notification(entry.data):
                    continue
                messages = entry.data.get("message_ids") if entry.data.get("kind") == "project_inbox" else None
                if messages:
                    inputs.update(("inbox", mid) for mid in messages)
                else:
                    inputs.add(("notification", item_id))
        return frozenset(inputs)

    def admits_wake(self, *, history_retry: bool) -> bool:
        if not self.has_pending_edge:
            return False
        previous = self._last_inbox_wake
        if history_retry or previous is None:
            return True
        pending = self.wake_inputs()
        pending_inbox = {mid for kind, mid in pending if kind == "inbox"}
        if not pending_inbox or pending - previous.inputs:
            return True
        # A task-only staged request can leave an inbox successor it never
        # presented. In contrast, losing companions after an inbox ACK does
        # not reauthorize the same inbox IDs.
        if pending != previous.inputs and pending_inbox.isdisjoint(previous.acknowledged_ids):
            return True
        # Only the durable fold proves inbox progress, including for serve,
        # which commits TURN_END after the stream has closed.
        completed = self.store.delivery_fold.completed_inbox_message_ids
        return any(kind == "inbox" and mid in completed for kind, mid in previous.inputs)

    def settle_wake(
        self, attempted: WakeInputs, *, acknowledged_inbox_ids: set[str], account_held: bool,
    ) -> None:
        """Remember attempted work; the next admission checks durable progress."""
        # Inbox work can join mid-turn. Include its IDs, but do not count
        # acknowledgement as completion. Pure non-inbox wakes keep prior policy.
        attempted |= frozenset(("inbox", mid) for mid in acknowledged_inbox_ids)
        self._last_inbox_wake = (
            _InboxWake(attempted, frozenset(acknowledged_inbox_ids))
            if not account_held and any(kind == "inbox" for kind, _ in attempted)
            else None
        )

    def settle_stopped_wake(self, failure: NotificationFailure | None, *, gated: bool) -> None:
        """After a wake, remember its pending inputs when its failure stops automatic retry, or forget them."""
        stopped = failure is not None and stops_automatic_retry(failure, gated=gated)
        self._stopped_wake = self.wake_inputs() if stopped else None

    @property
    def wake_stopped(self) -> bool:
        """The pending inputs are all from a stopped wake: only new input or a capacity change wakes them."""
        stopped = self._stopped_wake
        return stopped is not None and self.wake_inputs() <= stopped

    def capacity_changed(self) -> None:
        """Recheck deferred notifications after a model or account change."""

        self._require_owner_loop()
        self._last_inbox_wake = None
        self._stopped_wake = None
        self._low_capacity_notifications = False
        self._low_capacity_notice_emitted = False
        if self.has_waking_notifications:
            self._arm_edge("notification")

    @property
    def has_prompt_edge(self) -> bool:
        return "prompt" in self._edges

    @property
    def owner_loop(self) -> asyncio.AbstractEventLoop:
        """The event loop this flow was created on; its timers run there."""
        return self._loop

    @property
    def has_pending_edge(self) -> bool:
        if self.watch_dispatch is not None and self.watch_dispatch.ready is not None:
            return True
        edge = "prompt" in self._edges or (
            "notification" in self._edges
            and not self._low_capacity_notifications
            and self.has_waking_notifications
        )
        # suppressed input stays durable but must not re-arm a wake on its own
        return edge and (not self._suppressed_ids or bool(self.pending_ids()))

    def wake_turn_cause(self) -> list[dict[str, Any]]:
        """Snapshot the coalesced wake at admission, before turn setup can yield."""
        cause: list[dict[str, Any]] = []
        if self.watch_dispatch is not None and self.watch_dispatch.ready is not None:
            cause.append({"kind": "watch_admission", "watch_id": self.watch_dispatch.ready})
        if self.has_prompt_edge and self.store.delivery_fold.active_prompts:
            cause.append({
                "kind": "pending_prompt",
                "prompt_id": next(iter(self.store.delivery_fold.active_prompts)),
            })
        if "notification" in self._edges and not self._low_capacity_notifications:
            for entry in self.store.agent_notifications():
                if not is_waking_notification(entry.data) or is_reserved_watch_notice(entry):
                    continue
                kind = entry.data.get("kind", "agent_completion")
                item = {"kind": kind, "notification_id": entry.id}
                if kind == "project_inbox":
                    messages = entry.data.get("message_senders")
                    item["messages"] = messages
                cause.append(item)
        return cause

    @property
    def active_notification_ids(self) -> frozenset[str]:
        return frozenset(self._active.notification_ids) if self._active else frozenset()

    @property
    def active_prompt_id(self) -> str | None:
        return self._active.prompt_id if self._active else None

    @property
    def prompt_priority(self) -> str | None:
        return self._prompt_priority

    def _require_owner_loop(self) -> None:
        if asyncio.get_running_loop() is not self._loop:
            raise RuntimeError("step delivery flow used from a non-owning event loop")

    def _already_staged(self, entries: Sequence[ConversationEntry]) -> bool:
        """Whether a concurrent claim staged or acked every committed input.

        A producer arms its edge only after its commit returns, so a claim
        that staged the same input in between must not leave a wake behind.
        """

        if not entries:
            return False
        fold = self.store.delivery_fold
        staged_notifications = {
            notification_id
            for batch in fold.staged_notification_batches.newest_first
            for notification_id in batch.notification_ids
        }
        return all(
            entry.id not in fold.active_prompts or entry.id in fold.prompt_messages
            if entry.type == "pending_prompt"
            else entry.type == "notification" and (
                entry.id not in fold.active_notifications
                or entry.id in staged_notifications
            )
            for entry in entries
        )

    def _drop_edges_staged_by(self, staged: StagedDelivery) -> None:
        """Drop an edge armed while staging for input this claim now holds."""

        fold = self.store.delivery_fold
        if not any(prompt_id != staged.prompt_id for prompt_id in fold.active_prompts):
            self._edges.discard("prompt")
        if not self._has_waking_notifications(staged.notification_ids):
            self._edges.discard("notification")

    def _arm_edge(self, source: DeliverySource) -> None:
        self._edges.add(source)
        self._wake(source)

    def _wake(self, source: DeliverySource) -> None:
        self._wake_waiters(source)
        if self._wake_sink is not None and not (
            source == "notification" and self._low_capacity_notifications
        ):
            self._wake_sink(source)


async def _no_live_run(parent_store: ConversationStore, child_instance_id: str) -> str:
    """Name why a child takes no follow-up, from its durable status, and what to do."""

    prefix = f"no live run/child {child_instance_id!r}"
    try:
        rows = await asyncio.to_thread(
            read_agent_status, parent_store, requested_handle=child_instance_id
        )
    except ValueError:
        return (
            f"{prefix}; this agent never started a child with that handle; "
            "list your children with `agent_status`"
        )
    except TypeError:
        rows = []
    row = rows[0] if len(rows) == 1 else {}
    state, finished_at = row.get("state"), row.get("finished_at")
    if finished_at is None:
        return f"{prefix}; it was canceled, finished, or never started"
    if state == "canceled":
        return (
            f"{prefix}; it was canceled at {finished_at} (transcript: "
            f"`agent_output {child_instance_id}`); canceled children do not take "
            "follow-ups; spawn a new child and pass what it needs"
        )
    return (
        f"{prefix}; it finished at {finished_at} with status {state} (report: "
        f"`agent_output {child_instance_id}`); finished children do not take "
        "follow-ups; spawn a new child and pass the report"
    )


# Sync placeholder: `send_to_run` swaps it for the awaited `_no_live_run` text.
_NO_LIVE_RUN = "no live run"


def send_rejection(
    parent_store: ConversationStore,
    child_instance_id: str,
    markers: dict[str, dict[str, Any]],
    *,
    owner: BackgroundAgentOwner,
) -> str | None:
    """Return why `send_to_run` refuses this child now, or None when it accepts.

    `markers` is `parent_store.agent_children()`, read once per listing.
    """

    if not owner.controls_child(parent_store, child_instance_id):
        return _NO_LIVE_RUN
    marker = markers.get(child_instance_id)
    if marker is None:
        return _NO_LIVE_RUN
    transition = owner.run_transition(child_instance_id)
    if not (transition is not None and transition.provider_suspended) and not has_follow_up_loop(
        accepts_follow_ups=marker.get("accepts_follow_ups") is True,
        background=marker.get("background") is True,
    ):
        agent_type = marker.get("agent_type") or "general"
        reason = (
            "it is a foreground child"
            if marker.get("background") is not True
            else "its profile does not accept follow-ups"
        )
        return (
            f"agent_send rejected for {agent_type} child {child_instance_id!r}: "
            f"{reason}"
        )
    return None


@dataclass(frozen=True, slots=True)
class FollowUpQueued:
    """Receipt for one follow-up: the id of its durable pending-prompt row."""

    prompt_id: str


async def send_to_run(
    parent_store: ConversationStore,
    child_instance_id: object,
    message: object,
    *,
    owner: BackgroundAgentOwner,
    channel: ConversationChannel,
    origin: MessageOrigin = MessageOrigin.AGENT_SEND,
) -> FollowUpQueued | str:
    """Queue one follow-up through the child's resident delivery flow.

    Returns the queued receipt, or the reason the child refused it.
    """

    if type(child_instance_id) is not str or not child_instance_id.strip():
        return "child_instance_id must be a nonempty string"
    if type(message) is not str or not message.strip():
        return "message must be a nonempty string"
    rejection = send_rejection(
        parent_store, child_instance_id, parent_store.agent_children(), owner=owner
    )
    if rejection is _NO_LIVE_RUN:
        return await _no_live_run(parent_store, child_instance_id)
    if rejection is not None:
        return rejection
    transition = owner.run_transition(child_instance_id)
    question_id = answer_question_id(message)
    queued: list[ConversationEntry] = []

    async def enqueue() -> None:
        result = await channel.produce_to(
            child_instance_id,
            PromptInput(
                message,
                origin,
                time.monotonic() + AGENT_SEND_COMMIT_TIMEOUT_SECONDS,
                starts_new_episode=True,
                answer_question_id=question_id,
            ),
        )
        queued.append(result.entries[0])

    durable = transition is not None and transition.durable_questions and bool(transition.questions())
    try:
        if transition is not None and (durable or transition.provider_suspended):
            await transition.send(enqueue)
        else:
            await enqueue()
    except PendingPromptCommitTimeoutError:
        return "pending prompt commit timed out before the queue could be changed"
    except ValueError as exc:
        if str(exc) != "session store is closed":
            raise
        return await _no_live_run(parent_store, child_instance_id)
    except (LookupError, PendingPromptsClosedError):
        return await _no_live_run(parent_store, child_instance_id)
    if not durable and question_id is not None:
        channel.question_answered(child_instance_id, question_id)
        await channel.produce_to_live_parent(
            child_instance_id,
            lambda _store: NotificationInput(
                "question_answer_ack",
                {
                    "child_instance_id": child_instance_id,
                    "question_id": question_id,
                },
            ),
        )
    return FollowUpQueued(queued[0].id)
