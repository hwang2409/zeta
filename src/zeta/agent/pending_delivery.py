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
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from ..core.checkpoints import ConversationEntry
from ..core.child_questions import answer_question_id
from ..core.child_runs import read_agent_status
from ..core.store import (
    ConversationStore,
    PendingPromptCommitTimeoutError,
    PendingPromptsClosedError,
)
from ..core.store._delivery_fold import staged_notification_ids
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
    validate_delivery_input,
)
from ..protocol.types import ErrorInfo, Message, MessageOrigin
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

    @property
    def has_active_delivery(self) -> bool:
        return bool(self.prompt_id or self.notification_ids)

    @property
    def contains_turn_context(self) -> bool:
        return any(message.metadata.get("turn_context") for message in self.messages)


@dataclass(frozen=True, slots=True)
class TerminalResult:
    pending: bool
    closed_empty: bool


def complete_notification_context_staging(
    prepared: PreparedRequest,
    system_message: Message | None,
    notification_turn: bool,
    on_persisted: Callable[[], None] | None,
) -> tuple[Message | None, Callable[[], None] | None]:
    if not notification_turn or not prepared.contains_turn_context:
        return system_message, on_persisted
    if on_persisted is not None:
        on_persisted()
    return None, None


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
        flow.release_active()
        return "deferred"
    if prepared.overflow_message is not None:
        flow.release_active()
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
    ) -> None:
        self.store = store
        self._loop = asyncio.get_running_loop()
        self._wake_sink = wake_sink
        self._context_assembler = context_assembler
        self._causal_episodes = causal_episodes
        self._suppressed_ids: set[str] = set()
        self._edges: set[DeliverySource] = set()
        self._active: StagedDelivery | None = None
        self._active_steering: ClientSteeringClaim | None = None
        self._prompt_priority: str | None = None
        self._low_capacity_notifications = False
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
            if result.changed and not (
                isinstance(item, NotificationInput)
                and (
                    item.kind in _MUTATION_ONLY_KINDS
                    or item.data.get("display_only") is True
                )
            ):
                self._arm_edge(source)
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

    def undelivered_notifications(
        self, match: NotificationMatch
    ) -> tuple[ConversationEntry, ...]:
        """Return committed model-visible notifications ``match`` selects, oldest first.

        A read only: nothing is acknowledged, so the model still gets each body
        exactly once through normal delivery.
        """

        return tuple(sorted(
            (
                entry
                for entry in self.store.delivery_fold.active_notifications.values()
                if entry.data.get("display_only") is not True and match(entry)
            ),
            key=lambda entry: entry.seq,
        ))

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
        self,
        cause: RequestCause,
        assembled: Sequence[Message],
        tool_schemas: Sequence[Mapping[str, Any]] = (),
        *,
        notification_context: Message | None = None,
        prefer_question_answer: bool = False,
        include_update_digest: bool = False,
    ) -> PreparedRequest:
        """Stage one fixed suffix within the calibrated whole-request budget."""

        self._require_owner_loop()
        if (
            cause != "retry"
            and self._active_steering is None
            and self._prompt_priority is None
        ):
            self._active_steering = self.store.claim_client_steering()
        steering = self._active_steering
        await self.initialize()
        assembler = self._context_assembler
        include_update_digest = include_update_digest and steering is None
        frozen = self._active if cause == "retry" else None
        if frozen is not None:
            staged = frozen
        else:
            staged = await self._stage_new_request(
                cause, assembler, notification_context, prefer_question_answer, include_update_digest,
            )
        if assembler is None:
            return self._compose(staged, assembled, steering)
        tool_tokens = await self.reserved_tool_tokens(tool_schemas)
        prepared = await self._prepare_budgeted(
            staged,
            assembled,
            steering,
            tool_tokens,
            notification_context,
            prefer_question_answer,
            include_update_digest,
            frozen=frozen is not None,
        )
        if prepared.overflow_message is None:
            from ..core.context import BudgetExceeded

            try:
                admitted = await assembler.admit_request(
                    prepared.messages, tool_schemas
                )
            except BudgetExceeded:
                request_tokens = await asyncio.to_thread(
                    assembler.estimate_request, prepared.messages, tool_schemas
                )
                return self._request_overflow(
                    staged, steering, request_tokens, assembler.estimator_token_budget
                )
            prepared = replace(prepared, admitted_request=admitted)
        return prepared

    async def _stage_new_request(
        self,
        cause: RequestCause,
        assembler: ContextAssembler | None,
        notification_context: Message | None,
        prefer_question_answer: bool,
        include_update_digest: bool,
    ) -> StagedDelivery:
        if cause not in {"after_tools", "terminal_fallback", "idle_start", "retry"}:
            raise ValueError("unknown request cause")
        self._edges.clear()
        if assembler is None:
            staged = await self.store.stage_delivery_request(
                None, None, _select_notification_delivery, notification_context,
                ignore_prompts=self.question_settlement,
                prefer_question_answer=prefer_question_answer,
                include_update_digest=include_update_digest,
            )
        else:
            staged = await self.store.stage_delivery_request(
                0, assembler.estimate_messages, _select_notification_delivery, None,
                ignore_prompts=self.question_settlement,
                prefer_question_answer=prefer_question_answer,
            )
        self._active = staged
        if staged.more_prompts:
            self._edges.add("prompt")
        if staged.more_notifications:
            self._edges.add("notification")
        return staged

    async def _prepare_budgeted(
        self,
        staged: StagedDelivery,
        assembled: Sequence[Message],
        steering: ClientSteeringClaim | None,
        tool_tokens: int,
        notification_context: Message | None,
        prefer_question_answer: bool,
        include_update_digest: bool,
        *,
        frozen: bool,
    ) -> PreparedRequest:
        assembler = self._context_assembler
        assert assembler is not None
        budget = max(0, assembler.estimator_token_budget - tool_tokens)
        context = self._without_staged(assembled, staged)
        context_tokens, prompt_tokens, steering_tokens = await asyncio.gather(
            asyncio.to_thread(assembler.estimate_messages, context),
            asyncio.to_thread(
                assembler.estimate_messages,
                () if staged.prompt_message is None else (staged.prompt_message,),
            ),
            asyncio.to_thread(
                assembler.estimate_messages,
                () if steering is None else steering.messages,
            ),
        )
        if context_tokens + prompt_tokens + steering_tokens <= budget:
            return await self._add_notification(
                staged,
                context,
                steering,
                budget,
                context_tokens + prompt_tokens + steering_tokens,
                notification_context,
                prefer_question_answer,
                include_update_digest,
                frozen=frozen,
            )
        context = await self._reserved_context(
            tool_tokens + prompt_tokens + steering_tokens
        )
        context = self._without_staged(context, staged)
        context_tokens = await asyncio.to_thread(assembler.estimate_messages, context)
        if context_tokens + prompt_tokens + steering_tokens <= budget:
            return await self._add_notification(
                staged,
                context,
                steering,
                budget,
                context_tokens + prompt_tokens + steering_tokens,
                notification_context,
                prefer_question_answer,
                include_update_digest,
                frozen=frozen,
            )
        return self._defer_fixed_suffix(
            staged,
            context,
            steering,
            context_tokens,
            prompt_tokens,
            steering_tokens,
            budget,
        )

    async def _reserved_context(self, reserved_tokens: int) -> list[Message]:
        from ..core.context import BudgetExceeded

        assembler = self._context_assembler
        assert assembler is not None
        try:
            return await assembler.assemble(
                force=True,
                emergency=True,
                reserved_estimator_tokens=reserved_tokens,
            )
        except BudgetExceeded:
            return await assembler.assemble(force=True, emergency=True)

    def _defer_fixed_suffix(
        self,
        staged: StagedDelivery,
        context: Sequence[Message],
        steering: ClientSteeringClaim | None,
        context_tokens: int,
        prompt_tokens: int,
        steering_tokens: int,
        budget: int,
    ) -> PreparedRequest:
        assembler = self._context_assembler
        assert assembler is not None
        if staged.prompt_id is not None:
            self._prompt_priority = staged.prompt_id
            self._edges.add("prompt")
        steering_only = self._compose(
            staged,
            context,
            steering,
            include_notification=False,
            include_prompt=False,
        )
        if steering is not None and context_tokens + steering_tokens <= budget:
            self._active = self._request_active(
                staged, notification=False, prompt=False
            )
            return steering_only
        self._active = self._request_active(staged, notification=False, prompt=False)
        if steering is None:
            overflow = (
                "the pending message was not sent: it does not fit in this model's "
                "context window "
                f"({prompt_tokens} of {assembler.estimator_token_budget} tokens). "
                "compact the "
                "context or switch to a larger model."
            )
        else:
            overflow = (
                "your message was not sent: it is larger than this model's context "
                "window "
                f"({steering_tokens} of {assembler.estimator_token_budget} tokens). "
                "shorten it and resend "
                "it, or switch to a larger model."
            )
        return PreparedRequest((), overflow_message=overflow)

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
        self._active = self._request_active(staged, notification=False, prompt=False)
        subject = "your message" if steering is not None else "the pending message"
        action = (
            "shorten it and resend it, or switch to a larger model"
            if steering is not None
            else "compact the context or switch to a larger model"
        )
        return PreparedRequest(
            (),
            overflow_message=(
                f"{subject} was not sent: it is larger than this model's context "
                f"window ({request_tokens} of {budget} tokens). {action}."
            ),
        )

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

    async def _add_notification(
        self,
        staged: StagedDelivery,
        context: Sequence[Message],
        steering: ClientSteeringClaim | None,
        budget: int,
        without_tokens: int,
        notification_context: Message | None,
        prefer_question_answer: bool,
        include_update_digest: bool,
        *,
        frozen: bool,
    ) -> PreparedRequest:
        assembler = self._context_assembler
        assert assembler is not None
        if frozen:
            # Retrying a request is not a new delivery claim, even if its
            # original notification selection was empty.
            return self._compose(staged, context, steering)
        context_tokens = (
            await asyncio.to_thread(
                assembler.estimate_messages, (notification_context,)
            )
            if notification_context is not None
            else 0
        )
        capacity = min(
            assembler.delivery_notification_budget,
            max(0, budget - without_tokens - context_tokens),
        )
        selected = staged
        ordinary_staged = len(staged.notification_ids) > len(staged.publications.notifications)
        if (capacity > 0 or include_update_digest) and not ordinary_staged:
            selected = await self.store.stage_delivery_request(
                capacity,
                assembler.estimate_messages,
                _select_notification_delivery,
                notification_context,
                ignore_prompts=self.question_settlement,
                prefer_question_answer=prefer_question_answer,
                include_update_digest=include_update_digest,
            )
        request = self._compose(selected, context, steering)
        deferred = (
            selected.more_notifications and selected.notification_message is None
        )
        notice = None
        if deferred:
            self._low_capacity_notifications = True
            if not self._low_capacity_notice_emitted:
                count = sum(
                    entry.data.get("display_only") is not True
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
        if not selected.more_notifications:
            self._edges.discard("notification")
        if not selected.more_prompts and selected.prompt_id is not None:
            self._edges.discard("prompt")
        self._active = selected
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
        )

    @property
    def has_model_visible_delivery(self) -> bool:
        return bool(self.pending_ids())

    @property
    def active_publications(self) -> DeliveryPublications:
        active = self._active
        return active.publications if active is not None else DeliveryPublications()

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
        self._active = None
        self._release_steering()
        return publications

    def pending_ids(self) -> tuple[str, ...]:
        """Return live durable ids that can cause a post-cap provider turn."""

        ids = tuple(self.store.delivery_fold.active_prompts)
        ids += tuple(
            entry_id
            for entry_id, entry in self.store.delivery_fold.active_notifications.items()
            if entry.data.get("display_only") is not True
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

    def release_active(self) -> None:
        """Re-arm a staged request that ended before provider acknowledgement."""

        self._require_owner_loop()
        self._release_steering()
        staged = self._active
        if staged is None:
            return
        if staged.prompt_id is not None:
            self._edges.add("prompt")
        if staged.notification_ids:
            self._edges.add("notification")
        if self._prompt_priority is not None:
            self._edges.add("prompt")
        self._active = None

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
        if pending and self.pending_ids():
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
            if entry.data.get("display_only") is True:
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

    def initialize_resident_edges(self) -> None:
        """Seed level state from the already-loaded resident store."""

        if self.store.pending_prompt_queue._pending_unlocked():
            self._edges.add("prompt")
        if any(
            entry.data.get("display_only") is not True
            for entry in self.store.delivery_fold.active_notifications.values()
        ):
            self._edges.add("notification")

    def capacity_changed(self) -> None:
        """Recheck deferred notifications after a model or account change."""

        self._require_owner_loop()
        self._low_capacity_notifications = False
        self._low_capacity_notice_emitted = False
        if any(
            entry.data.get("display_only") is not True
            for entry in self.store.delivery_fold.active_notifications.values()
        ):
            self._arm_edge("notification")

    @property
    def has_prompt_edge(self) -> bool:
        return "prompt" in self._edges

    @property
    def has_pending_edge(self) -> bool:
        return "prompt" in self._edges or (
            "notification" in self._edges and not self._low_capacity_notifications
        )

    def wake_turn_cause(self) -> list[dict[str, Any]]:
        """Snapshot the coalesced wake at admission, before turn setup can yield."""
        cause: list[dict[str, Any]] = []
        if self.has_prompt_edge and self.store.delivery_fold.active_prompts:
            cause.append({
                "kind": "pending_prompt",
                "prompt_id": next(iter(self.store.delivery_fold.active_prompts)),
            })
        if "notification" in self._edges and not self._low_capacity_notifications:
            for entry in self.store.agent_notifications():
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

    def _arm_edge(self, source: DeliverySource) -> None:
        self._edges.add(source)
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
