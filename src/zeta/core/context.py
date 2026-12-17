"""Context assembly and durable conversation compaction."""

from __future__ import annotations
import asyncio
import logging
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NoReturn
from .context_parts.budget import ContextRequestBudget
from .context_parts.markers import ContextMarkerMixin
from .context_parts.preparation import ContextPreparation
from .context_parts.types import (
    AssembledContext,
    _AssemblyPreparation,
    _ContextItem,
    _EvictionPlan,
)
from .context_parts.tool_results import truncate_tool_results, with_interrupted_results
from .context_usage import SessionUsage
from ..context_accounting import (
    MessageTokenCounts,
    cooperative_call as _cooperative_call,
    message_token_count as _message_token_count,
)
from .session_tree_budget import BudgetPurpose
from .context_parts.admission import (
    AdmittedSessionRequest,
    RequestBudgetExceeded,
    SessionRequestAdmission,
    ollama_model_window_guidance,
)
from .store import ConversationEntry, ConversationStore
from .store._client_delivery import without_client_delivery_marker
from .store._delivery_fold import staged_notification_ids
from .store._rows import NotificationEvidence
from ..context_eviction import (
    EVICTION_KIND,
    HYSTERESIS_RATIO,
    TARGET_RATIO,
    evict_messages,
    eviction_view,
    invalid_eviction_markers,
    valid_eviction_view,
)
from ..context_eviction import _fact_floor
from ..context_eviction.notification_lanes import (
    PendingQuestionSnapshot, RawNotificationSource, current_unresolved_tokens,
    is_notification_receipt, notification_lane_candidate, parse_bundle, plan_bounded_reuse,
)
from ..compaction import (
    CompactionPolicy,
    compaction_fact_children,
    SUMMARY_SOURCE_TOKEN_LIMIT,
    SummaryCompletionError as _SummaryCompletionError,
    SummaryInputTooLarge as _SummaryInputTooLarge,
)
from ..protocol.usage import TOKEN_USAGE_KEYS
from ..telemetry import SpanHandle, Telemetry
from ..telemetry.fact_versions import decision
from ..telemetry.facts import Decision, DecisionFact, Kind, LinkFact, Operation, OperationOutcome, PhaseFact, Result
from ..telemetry.operation import OperationHandle
from ..telemetry.recorder import ObservationRecorder
from ..protocol.types import (
    ASSISTANT_RESPONSE_COMPLETED,
    ASSISTANT_RESPONSE_STATE,
    CompletionBackend,
    FAILED_TURN_MARKER,
    Message,
    MessageRole,
    StreamEvent,
    TextContent,
    ToolUseContent,
)

SummaryCompletionError = _SummaryCompletionError
SummaryInputTooLarge = _SummaryInputTooLarge

logger = logging.getLogger(__name__)

DEFAULT_SAFETY_MARGIN = 0.1
EMERGENCY_TARGET_RATIO = 0.5


BudgetExceeded = RequestBudgetExceeded


class StaleBranchError(RuntimeError):
    """The active branch changed while a summary was in flight."""


@dataclass(frozen=True, slots=True)
class CompactionPressure:
    fixed_floor_tokens: int
    pressured_context_tokens: int


class NoCompactionPressure(ValueError):
    """A projected context has no compactible pressure."""


def _text_from_message(message: Message) -> str:
    parts: list[str] = []
    for block in message.content:
        if isinstance(block, TextContent):
            parts.append(block.text)
    return "".join(parts)


class ContextAssembler(ContextMarkerMixin):
    """Build provider messages from the active branch and compact old entries."""

    def __init__(
        self,
        store: ConversationStore,
        *,
        token_budget: int = 200_000,
        retained_tail: int = 8,
        system_prompt: str | Message = "",
        backend: CompletionBackend | None = None,
        compaction_policy: CompactionPolicy | None = None,
        token_counter: Callable[[Message], int] | None = None,
        on_completion_success: Callable[[], Awaitable[None] | None] | None = None,
        usage_sink: Callable[[Mapping[str, Any]], None] | None = None,
        telemetry_sink: Callable[[Mapping[str, Any]], None] | None = None,
        on_token_growth: Callable[[int], None] | None = None,
        on_before_eviction: Callable[[int, int], None] | None = None,
        safety_margin: float = DEFAULT_SAFETY_MARGIN,
    ) -> None:
        if token_budget <= 0:
            raise ValueError("token budget must be positive")
        if retained_tail < 1:
            raise ValueError("retained tail must be at least one")
        if not 0 <= safety_margin < 1:
            raise ValueError("safety margin must be between zero and one")
        self.store = store
        self.notification_lifecycle: Callable[[bool], PendingQuestionSnapshot] = (
            lambda _: PendingQuestionSnapshot(0, 0, frozenset())
        )
        self.token_budget = token_budget
        self.retained_tail = retained_tail
        self.safety_margin = safety_margin
        self.backend = backend
        self.compaction_policy = compaction_policy or CompactionPolicy(backend)
        self.token_counter = token_counter or _message_token_count
        self.on_completion_success = on_completion_success
        self.usage_sink = usage_sink
        self.telemetry_sink = telemetry_sink
        self.on_token_growth = on_token_growth
        self.on_before_eviction = on_before_eviction
        self.last_compaction_telemetry: dict[str, Any] = {}
        # the owning AgentLoop installs its process telemetry; disabled is a no-op
        self.telemetry = Telemetry.disabled()
        self._descendant_usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        }
        self._descendant_usage_by_model: dict[str, dict[str, int]] = {}
        self.system_prompt = (
            system_prompt
            if isinstance(system_prompt, Message)
            else Message(MessageRole.SYSTEM, [TextContent(system_prompt)])
        )
        self._prompt_generation = 0
        self.last_context: AssembledContext | None = None
        self.last_usage: dict[str, Any] = {}
        self._token_counts = MessageTokenCounts()
        calibration_records = self.store.context_calibration_records()
        self._request_budget = ContextRequestBudget(
            calibration_records,
            provider_limit=self.token_budget,
            safety_margin=self.safety_margin,
            normal_target_ratio=TARGET_RATIO,
            emergency_target_ratio=EMERGENCY_TARGET_RATIO,
            token_counter=lambda message, counter=self.token_counter: (
                self._token_counts.count(message, counter)
            ),
        )
        self._request_admission = SessionRequestAdmission(
            estimate=self.estimate_request,
            budget=lambda: self.estimator_token_budget,
            begin_attempt=lambda messages, estimate: self.begin_provider_attempt(
                messages, estimated_tokens=estimate
            ),
            backend=backend,
            inference_span=self._summary_inference_span,
        )
        self._capture_recorder: ObservationRecorder | None = None
        self.compaction_policy.backend = (
            self._request_admission if backend is not None else None
        )
        self._session_usage = SessionUsage(
            sink=self.usage_sink, on_growth=self.on_token_growth
        )
        self._preparation_owner = ContextPreparation(
            self.store,
            self._prepare_assembly,
            lambda: self.estimator_token_budget,
            self._prompt_state,
        )
        self._display_tokens = self._stored_display_tokens()

    @property
    def capture_recorder(self) -> ObservationRecorder | None:
        return self._capture_recorder

    @capture_recorder.setter
    def capture_recorder(self, recorder: ObservationRecorder | None) -> None:
        self._capture_recorder = recorder
        self._request_admission.capture_recorder = recorder
        self.compaction_policy.capture_recorder = recorder

    def _stored_display_tokens(self) -> int | None:
        """Return the context size a resume shows before any assembly.

        A model-summary marker stores no token accounting, so when it hides the
        stored request estimate, count the context it leaves: that is the
        assembled count the live session showed after the summary.
        """
        estimate = self.store.current_request_estimate()
        refs = self.store.context_refs()
        if estimate is not None or all(ref.type != "compaction" for ref in refs):
            return estimate
        branch = [self.store.entry(ref) for ref in refs]
        items = self._visible_items(
            branch, active_source_seqs=self.store.context_source_seqs(),
            pinned_source_seqs={row.id: self.store.pinned_source_seq(row) for row in branch if row.type == "compaction"},
        )
        system_prompt = self._system_prompt_message()
        return self._count(
            [
                *([] if system_prompt is None else [system_prompt]),
                *(item.message for item in items),
            ]
        )

    def update_system_prompt(self, system_prompt: Message) -> None:
        self.system_prompt = system_prompt
        self._prompt_generation += 1

    def _prompt_state(self) -> tuple[int, Message]:
        return self._prompt_generation, self.system_prompt

    @property
    def display_context_tokens(self) -> int | None:
        """Return the context size the user sees; no budget decision reads it.

        It is the whole-request estimate (tool schemas included) of the last
        session request, minus what each newer compaction (for example a
        /compact) saved. The store computes it, live and after resume. Before
        a request exists it is the last assembly's count.
        """
        if self._display_tokens is not None:
            return self._display_tokens
        if self.last_context is not None:
            return self.last_context.token_count
        return None
    def reset_display_to_active_branch(self) -> None:
        """Show the new branch's stored request estimate after a fork or switch.

        The abandoned branch's request and assembly no longer describe this
        context, so the display falls back to what a resume would show.
        """
        self._display_tokens = self.store.current_request_estimate()
        self.last_context = None
    @property
    def calibration_ratio(self) -> float:
        return self._request_budget.ratio
    @property
    def trigger_token_budget(self) -> int:
        return self._request_budget.trigger
    @property
    def estimator_token_budget(self) -> int:
        """Return the calibrated whole-request budget in estimator units."""
        return self._request_budget.estimator_budget(self.token_budget)
    def update_token_budget(self, token_budget: int) -> None:
        """Apply one current-model budget to all derived context limits."""
        if token_budget <= 0:
            raise ValueError("token budget must be positive")
        self.token_budget = token_budget
        self._request_budget.update_provider_limit(token_budget)
        self._preparation_owner.discard()

    def update_backend(self, backend: CompletionBackend) -> None:
        """Replace the session backend without bypassing request admission."""

        self.backend = backend
        self._request_admission.update_backend(backend)
        self.compaction_policy.backend = self._request_admission
        self._preparation_owner.invalidate()

    def estimate_messages(self, messages: Sequence[Message]) -> int:
        """Count messages with the production context estimator."""

        return self._request_budget.count_messages(messages)

    def estimate_request(
        self, messages: Sequence[Message], tool_schemas: Sequence[Mapping[str, Any]]
    ) -> int:
        """Count the complete provider request from its final wire inputs."""

        return self._request_budget.estimate_request(messages, tool_schemas)

    async def admit_request(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[Mapping[str, Any]],
    ) -> AdmittedSessionRequest:
        """Build the one immutable request value allowed to reach the backend."""

        try:
            return await self._request_admission.admit(messages, tool_schemas)
        except RequestBudgetExceeded as exc:
            model_limit = ollama_model_window_guidance(self.backend, self.token_budget)
            if model_limit is not None:
                raise BudgetExceeded(f"{exc}; {model_limit}") from exc
            raise BudgetExceeded(str(exc)) from exc

    @property
    def request_admission(self) -> SessionRequestAdmission:
        return self._request_admission

    async def dispatch_admitted_request(
        self, backend: CompletionBackend, request: AdmittedSessionRequest, *,
        control: Any, purpose: BudgetPurpose = "foreground",
    ) -> Any:
        """Dispatch a request previously admitted for the current session."""

        completion = await self._request_admission.dispatch(
            backend, request.messages, request.tool_schemas, control=control,
            purpose=purpose, estimated_tokens=request.estimated_tokens,
        )
        # only session requests set the display; a summary request does not
        self._display_tokens = request.estimated_tokens
        return completion

    @property
    def provider_attempt_estimate(self) -> int | None:
        return self._request_budget.provider_attempt_estimate

    def estimate_tool_schemas(self, tool_schemas: Sequence[Mapping[str, Any]]) -> int:
        """Count the schema part of the provider request."""

        return self._request_budget.estimate_tool_schemas(tool_schemas)

    @property
    def delivery_notification_budget(self) -> int:
        return self._request_budget.notification_budget(self.token_budget)

    @property
    def tokens_used_this_session(self) -> int:
        return self._session_usage.total

    @property
    def cache_read_input_tokens_this_session(self) -> int:
        return self._session_usage.cache_read

    @property
    def cache_creation_input_tokens_this_session(self) -> int:
        return self._session_usage.cache_creation

    @property
    def uncached_input_tokens_this_session(self) -> int:
        return self._session_usage.uncached_input

    @property
    def output_tokens_this_session(self) -> int:
        return self._session_usage.output

    @property
    def descendant_usage(self) -> dict[str, int]:
        return dict(self._descendant_usage)

    @property
    def descendant_usage_by_model(self) -> dict[str, dict[str, int]]:
        return {
            model: dict(counts)
            for model, counts in self._descendant_usage_by_model.items()
        }

    def record_descendant_usage(self, usage: Mapping[str, Any]) -> None:
        model = usage.get("_zeta_model")
        if type(model) is not str or not model:
            model = "unknown"
        model_usage = self._descendant_usage_by_model.setdefault(
            model, dict.fromkeys(self._descendant_usage, 0)
        )
        for key in TOKEN_USAGE_KEYS:
            value = usage.get(key)
            if type(value) is int and value >= 0:
                self._descendant_usage[key] += value
                model_usage[key] += value
        if self.usage_sink is not None:
            self.usage_sink(usage)

    def _record_compaction_telemetry(self, telemetry: Mapping[str, Any]) -> None:
        self.last_compaction_telemetry = dict(telemetry)
        if self.telemetry_sink is not None:
            self.telemetry_sink(telemetry)

    def record_context_overflow(self, provider_prompt_tokens: int | None) -> None:
        self._request_budget.record_overflow(provider_prompt_tokens)

    def completion_metadata(self) -> dict[str, Any]:
        return self._request_budget.completion_metadata(self.last_usage)

    def begin_provider_attempt(
        self,
        messages: Sequence[Message],
        *,
        estimated_tokens: int | None = None,
    ) -> None:
        self.last_usage = {}
        self._request_budget.begin_attempt(messages, estimated_tokens)

    def record_usage(self, usage: Mapping[str, Any]) -> None:
        self.last_usage = dict(usage)
        self._request_budget.record_usage(
            usage,
            None if self.last_context is None else self.last_context.token_count,
        )
        self._record_session_usage(usage)

    def _record_session_usage(self, usage: Mapping[str, Any]) -> None:
        self._session_usage.record(usage)

    def observe_event(self, event: StreamEvent) -> None:
        usage = event.data.get("usage")
        if isinstance(usage, Mapping):
            self.record_usage(usage)

    async def assemble(
        self,
        *,
        backend: CompletionBackend | None = None,
        force: bool = False,
        emergency: bool = False,
        reserved_estimator_tokens: int = 0,
        system_append: str = "",
    ) -> list[Message]:
        context = await self.assemble_context(
            backend=backend,
            force=force,
            emergency=emergency,
            reserved_estimator_tokens=reserved_estimator_tokens,
            system_append=system_append,
        )
        return list(context.messages)

    def discard_prepared_context(self) -> None:
        """Drop an unconsumed preparation, including its message graph."""
        self._preparation_owner.discard()


    async def measure_compaction_pressure(self, pressure_messages: Sequence[Message]) -> CompactionPressure:
        """Measure a hypothetical append without preparing or changing context."""
        pressure = tuple({"message": message.to_dict()} for message in pressure_messages)
        if not pressure:
            raise ValueError("pressure messages are required")

        def account(branch, source_seqs, pinned, prompt):
            projected = list(branch)
            for data in pressure:
                previous = projected[-1] if projected else None
                seq = previous.seq + 1 if previous else 1
                projected.append(ConversationEntry(
                    seq, f"projected-pressure-{seq}", previous.id if previous else None,
                    previous.lane if previous else "main", "message", data,
                ))
            items = self._visible_items(projected, active_source_seqs=source_seqs, pinned_source_seqs=pinned)
            system = self._system_prompt_message(system_prompt=prompt)
            system_messages = [] if system is None else [system]
            minimum = self._minimum_tail_boundary(items)
            while minimum > 0 and not self._is_valid_tail_boundary(items, minimum):
                minimum -= 1
            floor = self._count(self._committed_messages(items, minimum, system_messages, self._latest_user_index(items)))
            full = self._count([*system_messages, *(item.message for item in items)])
            return CompactionPressure(floor, full)

        while True:
            head = self.store.active_branch_head_id()
            generation, prompt = self._prompt_state()
            refs = self.store.branch_refs()
            branch = await asyncio.to_thread(lambda refs=refs: tuple(self.store.stream_rows(refs)))
            if self.store.active_branch_head_id() != head:
                continue
            source_seqs = frozenset(self.store.context_source_seqs())
            pinned = {
                row.id: self.store.pinned_source_seq(row) for row in branch
                if row.type == "compaction" and row.data.get("pinned_message") is not None
            }
            measured = await asyncio.to_thread(_cooperative_call, account, branch, source_seqs, pinned, prompt)
            if self.store.active_branch_head_id() != head or self._prompt_state()[0] != generation:
                continue
            if not 0 <= measured.fixed_floor_tokens < measured.pressured_context_tokens:
                raise NoCompactionPressure("projected context has no compactible pressure")
            return measured

    async def prepare_context(
        self,
        *,
        force: bool = False,
        reserved_estimator_tokens: int = 0,
        system_append: str = "",
    ) -> bool:
        if reserved_estimator_tokens < 0:
            raise ValueError("reserved estimator tokens must be non-negative")
        return await self._preparation_owner.prepare(
            force=force,
            reserved_estimator_tokens=reserved_estimator_tokens,
            system_append=system_append,
        )

    async def assemble_context(
        self,
        *,
        backend: CompletionBackend | None = None,
        force: bool = False,
        bypass_eviction_hysteresis: bool = False,
        emergency: bool = False,
        reserved_estimator_tokens: int = 0,
        system_append: str = "",
    ) -> AssembledContext:
        """Assemble context, optionally forcing work for a retry or manual compact.

        Forced retries reuse a fitting eviction view inside hysteresis. Manual
        ``/compact`` also sets ``bypass_eviction_hysteresis`` to request a fresh
        deterministic eviction pass without switching to model summarization.
        """

        assembly_budget = self._preparation_owner.budget(reserved_estimator_tokens)
        branch, preparation = await self._preparation_owner.prepare_and_take(
            force=force,
            reserved_estimator_tokens=reserved_estimator_tokens,
            system_append=system_append,
        )
        prepared_context = preparation.context
        bundles = preparation.notification_bundles
        represented = bundles[0] if len(bundles) == 1 else None
        has_tokens = represented is not None and bool(represented.unresolved)
        lifecycle = self.notification_lifecycle(has_tokens)
        if bundles and not lifecycle.recovery_ready:
            raise RuntimeError("notification recovery is not ready for context assembly")
        tokens = (
            current_unresolved_tokens(*self.store.unresolved_notification_evidence(lifecycle.pending_ids))
            if has_tokens else frozenset()
        )
        stamp = self.store.notification_generation(), lifecycle.recovery_generation, lifecycle.lifecycle_generation
        fresh = bool(bundles) and represented is None
        if has_tokens:
            fresh = not await asyncio.to_thread(plan_bounded_reuse, represented, tokens)
        if not self._notification_stamp_matches(stamp):
            return await self.assemble_context(
                backend=backend, force=force, bypass_eviction_hysteresis=bypass_eviction_hysteresis,
                emergency=emergency, reserved_estimator_tokens=reserved_estimator_tokens,
                system_append=system_append,
            )
        if not preparation.should_compact and not fresh:
            self.last_context = prepared_context
            return prepared_context
        # the one compaction span for automatic, forced retry, and manual /compact
        # work; a branch-change retry inside _evict_context nests its own attempt
        with self.telemetry.context_span(
            emergency=emergency, tokens_before=prepared_context.token_count
        ) as span:
            op = (self.capture_recorder.begin_operation(Operation(Kind.COMPACTION))
                  if self.capture_recorder is not None else None)
            started = op.offset_ns() if op is not None else 0
            result = Result.SUCCESS
            count = None
            try:
                context = await self._compact(
                    branch,
                    preparation,
                    assembly_budget,
                    backend=backend,
                    force=force,
                    bypass_eviction_hysteresis=bypass_eviction_hysteresis or fresh,
                    emergency=emergency,
                    reserved_estimator_tokens=reserved_estimator_tokens,
                    system_append=system_append,
                    operation=op,
                )
                count = context.token_count
            except asyncio.CancelledError:
                result = Result.CANCELLED
                raise
            except BudgetExceeded:
                result = Result.REFUSED
                raise
            except BaseException:
                result = Result.FAILED
                raise
            finally:
                if op is not None:
                    op.phase(PhaseFact('execute', started, op.offset_ns()))
                    op.finish(OperationOutcome(Kind.COMPACTION, result, count))
            # telemetry only records values the code already has: no store reads here
            span.set_compaction(tokens_after=context.token_count)
        return context

    def _summary_inference_span(self, backend: CompletionBackend) -> SpanHandle:
        return self.telemetry.inference_span(
            getattr(backend, "model", ""),
            provider=getattr(backend, "provider", ""),
            stream=True,
            conversation_id=self.store.session_id,
        )

    async def _compact(
        self,
        branch: Sequence[ConversationEntry],
        preparation: _AssemblyPreparation,
        assembly_budget: int,
        *,
        backend: CompletionBackend | None,
        force: bool,
        bypass_eviction_hysteresis: bool,
        emergency: bool,
        reserved_estimator_tokens: int,
        system_append: str,
        operation: OperationHandle | None = None,
    ) -> AssembledContext:
        branch_id = self._branch_id(branch)
        items = preparation.items
        result_seqs = preparation.result_seqs
        boundary = preparation.boundary
        system_messages = preparation.system_messages
        latest_user = preparation.latest_user
        committed_messages = preparation.committed_messages
        committed_tokens = preparation.committed_tokens
        all_messages = preparation.all_messages
        adaptive_tail = preparation.adaptive_tail
        pinned_user = preparation.pinned_user
        prefix_has_uncompacted_items = preparation.prefix_has_uncompacted_items
        if (
            adaptive_tail
            and not bypass_eviction_hysteresis
            and not prefix_has_uncompacted_items
            and any(item.fixed for item in items[:boundary])
        ):
            fitted_tail = self._fit_tool_results(
                committed_messages, assembly_budget, result_seqs, before_tokens=committed_tokens
            )
            if fitted_tail is not None:
                return fitted_tail
        # Every evicted user is either pinned at its source position or sent to the summary.
        candidates = [
            item
            for index, item in enumerate(items[:boundary])
            if pinned_user is None or index != latest_user
        ]
        evicted = await self._evict_context(
            backend=backend,
            force=force,
            branch=branch,
            branch_id=branch_id,
            items=items,
            active_source_seqs=preparation.active_source_seqs,
            pinned_source_seqs=preparation.pinned_source_seqs,
            latest_user=latest_user,
            system_messages=system_messages,
            bypass_hysteresis=bypass_eviction_hysteresis or emergency,
            target_ratio=EMERGENCY_TARGET_RATIO if emergency else TARGET_RATIO,
            assembly_budget=assembly_budget,
            reserved_estimator_tokens=reserved_estimator_tokens,
            system_append=system_append,
            operation=operation,
        )
        if evicted is not None:
            return evicted
        if emergency:
            # overflow recovery stays deterministic: no summary, only truncation
            fitted_all = self._fit_tool_results(
                all_messages, assembly_budget, result_seqs, before_tokens=preparation.context.token_count
            )
            if fitted_all is None:
                self._raise_over_budget(
                    committed_tokens,
                    assembly_budget,
                    f"context ({preparation.context.token_count} tokens) exceeds "
                    f"the token budget ({assembly_budget}) after tool-result truncation",
                )
            return fitted_all
        if not candidates and adaptive_tail:
            fitted_tail = self._fit_tool_results(
                committed_messages, assembly_budget, result_seqs, before_tokens=committed_tokens
            )
            if fitted_tail is not None:
                return fitted_tail
        if not candidates and not (force and pinned_user is not None):
            if force:
                return self._save(all_messages, False)
            self._raise_over_budget(
                committed_tokens,
                assembly_budget,
                "context exceeds budget and has no compactible range",
            )
        # Manual compaction remains explicit even when pinning leaves no
        # eligible source. Summarizing an empty range preserves completion
        # errors and usage without duplicating the pinned user in prompt/replay.
        source_entries = {
            item.entry.id: item.entry
            for item in (*candidates, pinned_user)
            if item is not None and item.entry is not None
        }
        source_ranges = [
            (
                entry.data["source_seq_start"],
                entry.data["source_seq_end"],
            )
            if entry.type == "compaction"
            else (entry.seq, entry.seq)
            for entry in source_entries.values()
        ]
        source_start = min(start for start, _ in source_ranges)
        source_end = max(end for _, end in source_ranges)
        if operation is not None:
            operation.link(LinkFact('source', f'seq-{source_start}-{source_end}'))
        replaces = [
            entry.id for entry in source_entries.values() if entry.type == "compaction"
        ]
        def compacted_messages(summary: str) -> list[Message]:
            return [
                *system_messages,
                *self._marker_messages(source_start, source_end, summary),
                *([] if pinned_user is None else [pinned_user.message]),
                *(item.message for item in items[boundary:]),
            ]

        def fitted(summary: str) -> AssembledContext:
            messages = compacted_messages(summary)
            proposed = self._context(messages, True)
            if proposed.token_count > assembly_budget:
                truncated = truncate_tool_results(
                    messages, assembly_budget, result_seqs, self.token_counter
                )
                if truncated is not None:
                    proposed = self._context(truncated, True)
            if proposed.token_count > assembly_budget:
                self._raise_over_budget(
                    committed_tokens,
                    assembly_budget,
                    f"compacted context ({proposed.token_count} tokens) exceeds "
                    f"the token budget ({assembly_budget})",
                )
            return proposed

        # summary requests do not carry the system prompt, so admission cannot
        # catch a fixed prompt that no summary fits beside: stop before paying
        fitted("")
        # Bound fallback characters with the same accounting as the final fit check.
        # summary requests carry no tool schemas: size chunks without the reserve
        summary_budget = self._preparation_owner.budget(0)
        max_source_tokens = min(SUMMARY_SOURCE_TOKEN_LIMIT, max(1, summary_budget // 2, summary_budget - 8_000))
        low, high = 0, max_source_tokens * 4
        while low < high:
            midpoint = (low + high + 1) // 2
            if self._count(compacted_messages("x" * midpoint)) <= assembly_budget:
                low = midpoint
            else:
                high = midpoint - 1
        summary_backend = backend or self.backend
        admitted_backend = None
        if summary_backend is not None:
            self._request_admission.update_backend(summary_backend)
            admitted_backend = self._request_admission
        with compaction_fact_children(operation.operation_id if operation is not None else None):
            summary = await self.compaction_policy.summarize_chunked(
                [item.message for item in candidates],
                backend=admitted_backend,
                max_fallback_chars=low,
                # A budgeted session can own only one physical attempt at a time.
                map_concurrency=1 if self._request_admission.tree_budget is not None else 3,
                # Product backends can expose smaller windows than model cards.
                # Bound each request and summarize larger ranges in chunks.
                # Keep the budget-relative bound for small configured budgets.
                max_source_tokens=max_source_tokens,
                on_success=self.on_completion_success,
                on_usage=self._record_session_usage,
                on_telemetry=self._record_compaction_telemetry,
            )
        if self.store.active_branch_head_id() != branch_id:
            raise StaleBranchError("active branch changed during compaction")

        # When adaptive shrinking crosses the latest user message, the durable
        # marker replays it immediately after the summary. This deliberately
        # moves it ahead of the minimal valid tool tail while preserving the
        # user request verbatim and keeping every tool call/result pair intact.
        proposed = fitted(summary)

        try:
            marker = self.store.append_compaction_marker(
                summary,
                source_start,
                source_end,
                replaces=replaces,
                pinned_message=(None if pinned_user is None else pinned_user.message),
                expected_parent_id=branch_id,
            )
        except ValueError as exc:
            raise StaleBranchError("active branch changed during compaction") from exc
        if operation is not None:
            operation.link(LinkFact('target', marker.id))
            operation.decision(DecisionFact(Decision.CACHE_BREAK, committed_tokens, proposed.token_count))
        self._request_budget.reset_provider_total()
        self.last_context = proposed
        # a committed compaction replaces the last request's context on display
        self._display_tokens = self.store.current_request_estimate()
        return proposed

    def _prepare_assembly(
        self,
        branch: Sequence[ConversationEntry],
        *,
        active_source_seqs: frozenset[int],
        pinned_source_seqs: Mapping[str, int | None],
        force: bool,
        assembly_budget: int,
        system_append: str = "",
        system_prompt: Message | None = None,
    ) -> _AssemblyPreparation:
        """Build the immutable inputs for compaction without store access."""

        recorder = self.capture_recorder
        excluded: Counter[Decision] | None = Counter() if recorder is not None else None
        items = self._visible_items(
            branch, active_source_seqs=active_source_seqs, pinned_source_seqs=pinned_source_seqs,
            excluded=excluded,
        )
        self._track_token_counts(items)
        result_seqs = {
            id(item.message): item.entry.seq
            for item in items
            if item.entry is not None and item.message.tool_result is not None
        }
        boundary = self._tail_boundary(items)
        system_prompt = self._system_prompt_message(system_append, system_prompt)
        system_messages = [] if system_prompt is None else [system_prompt]
        latest_user = self._latest_user_index(items)
        committed_messages = self._committed_messages(
            items, boundary, system_messages, latest_user
        )
        committed_tokens = self._count(committed_messages)
        all_messages = [*system_messages, *(item.message for item in items)]
        context = self._context(all_messages, False)
        total_tokens = self._request_budget.calibrated_tokens(context.token_count)
        # a context over the assembly budget (admission less the reserve) needs work
        # even below the trigger, or the request would be assembled again
        should_compact = (
            force
            or context.token_count > assembly_budget
            or self.compaction_policy.should_compact(
                total_tokens, self.trigger_token_budget
            )
        )
        adaptive_tail = committed_tokens > assembly_budget
        if adaptive_tail:
            boundary = self._shrink_tail_boundary(
                items,
                boundary,
                system_messages,
                assembly_budget,
                latest_user,
            )
            committed_messages = self._committed_messages(
                items, boundary, system_messages, latest_user
            )
            committed_tokens = self._count(committed_messages)
        pinned_user = (
            items[latest_user]
            if latest_user is not None
            and latest_user < boundary
            and not any(
                self._is_completed_assistant(item)
                for item in items[latest_user + 1 : boundary]
            )
            else None
        )
        prefix_has_uncompacted_items = any(
            not item.fixed and index != latest_user
            for index, item in enumerate(items[:boundary])
        )
        if recorder is not None:
            op = recorder.begin_operation(Operation(Kind.CONTEXT))
            op.decision(DecisionFact(Decision.INCLUDED, len(branch), len(items)))
            for trigger, count in (excluded or {}).items():
                op.decision(DecisionFact(trigger, after=count))
            op.decision(DecisionFact(Decision.COMPACTION_REQUIRED if should_compact else Decision.COMPACTION_SKIPPED,
                                     total_tokens, assembly_budget))
            if adaptive_tail:
                op.decision(DecisionFact(Decision.TAIL_TRUNCATED, after=committed_tokens))
            op.finish(OperationOutcome(Kind.CONTEXT, Result.SUCCESS))
        return _AssemblyPreparation(
            items,
            result_seqs,
            boundary,
            system_messages,
            latest_user,
            committed_messages,
            committed_tokens,
            all_messages,
            context,
            should_compact,
            adaptive_tail,
            pinned_user,
            prefix_has_uncompacted_items,
            active_source_seqs,
            pinned_source_seqs,
            tuple(parse_bundle(item.message) for item in items if is_notification_receipt(item.message)),
        )

    def _notification_stamp_matches(self, stamp) -> bool:
        current = self.notification_lifecycle(False)
        return stamp == (self.store.notification_generation(), current.recovery_generation, current.lifecycle_generation)

    async def _evict_context(
        self,
        *,
        backend: CompletionBackend | None,
        force: bool,
        system_append: str,
        operation: OperationHandle | None = None,
        **kwargs: Any,
    ) -> AssembledContext | None:
        """Plan eviction off-loop, then commit only a still-current plan."""
        snapshot = {
            **kwargs,
            "branch": tuple(kwargs["branch"]),
            "items": tuple(kwargs["items"]),
            "system_messages": tuple(kwargs["system_messages"]),
        }
        lifecycle = self.notification_lifecycle(False)
        stamp = self.store.notification_generation(), lifecycle.recovery_generation, lifecycle.lifecycle_generation
        plan_args = {key: value for key, value in snapshot.items() if key != "branch_id"}
        plan = await asyncio.to_thread(_cooperative_call, self._plan_eviction, **plan_args)
        if plan.outcome == "fresh-notifications" and self._notification_stamp_matches(stamp):
            history = await self._preparation_owner.notification_history(self.store.notification_branch_snapshot())
            if self._notification_stamp_matches(stamp):
                _, _, _, has_question_sources = history
                lifecycle = self.notification_lifecycle(has_question_sources)
                plan = await asyncio.to_thread(
                    _cooperative_call, self._plan_eviction, **plan_args,
                    notification_history=history, pending_question_ids=lifecycle.pending_ids,
                )
        await asyncio.sleep(0)
        stale = not self._notification_stamp_matches(stamp)
        if not stale and plan.outcome == "marker":
            if self.on_before_eviction is not None:
                self.on_before_eviction(plan.source_start, plan.source_end)
            if self._notification_stamp_matches(stamp):
                try:
                    marker_id = self.store.commit_compaction_marker(
                        "[deterministic semantic eviction view]", plan.source_start, plan.source_end,
                        replaces=list(plan.replaces), pinned_message=plan.pinned_message,
                        expected_parent_id=snapshot["branch_id"], kind=EVICTION_KIND,
                        view=list(plan.view), telemetry=dict(plan.telemetry or {}), fact_floor=plan.fact_floor,
                    )
                except ValueError:
                    stale = True
                else:
                    if operation is not None:
                        operation.link(LinkFact('source', f'seq-{plan.source_start}-{plan.source_end}'))
                        operation.link(LinkFact('target', marker_id))
                        operation.decision(DecisionFact(Decision.EVICTION_MARKER, after=plan.context.token_count))
                        operation.decision(DecisionFact(Decision.CACHE_BREAK, after=plan.context.token_count))
                        if plan.telemetry and (floor_tokens := plan.telemetry.get('fact_floor_tokens')) is not None:
                            operation.decision(DecisionFact(Decision.FACT_FLOOR, after=floor_tokens))
                    self._record_compaction_telemetry(plan.telemetry or {})
                    self._request_budget.reset_provider_total()
                    self._display_tokens = self.store.current_request_estimate()
            else:
                stale = True
        if stale:
            return await self.assemble_context(
                backend=backend, force=force,
                bypass_eviction_hysteresis=kwargs["bypass_hysteresis"],
                emergency=kwargs["target_ratio"] == EMERGENCY_TARGET_RATIO,
                reserved_estimator_tokens=kwargs["reserved_estimator_tokens"], system_append=system_append,
            )
        if operation is not None and plan.outcome in {"reuse", "none-fallback"}:
            operation.decision(DecisionFact(Decision.EVICTION_REUSED if plan.context is not None else Decision.EVICTION_FALLBACK,
                                             after=plan.context.token_count if plan.context is not None else None))
        if plan.outcome in {"marker", "reuse"}:
            self.last_context = plan.context
            return plan.context
        return None
    def _plan_eviction(
        self,
        *,
        branch: Sequence[ConversationEntry],
        items: Sequence[_ContextItem],
        active_source_seqs: frozenset[int],
        pinned_source_seqs: Mapping[str, int | None],
        latest_user: int | None,
        system_messages: Sequence[Message],
        bypass_hysteresis: bool,
        target_ratio: float,
        assembly_budget: int,
        reserved_estimator_tokens: int,
        notification_history: tuple[
            tuple[RawNotificationSource, ...],
            tuple[NotificationEvidence, ...],
            frozenset[tuple[str, str]],
            bool,
        ] | None = None,
        pending_question_ids: frozenset[tuple[str, str]] = frozenset(),
    ) -> _EvictionPlan:
        """Pure eviction planning. This method does not read or mutate the store."""
        active_markers = self._active_markers(branch)
        eviction_markers = [
            m for m in active_markers if m.data.get("kind") == EVICTION_KIND
        ]
        invalid_markers, invalid_floor_markers = invalid_eviction_markers(
            eviction_markers, active_source_seqs
        )
        if invalid_markers:
            bypass_hysteresis = True
        previous_ends = [m.data["source_seq_end"] for m in eviction_markers]
        if previous_ends:
            previous_end = max(previous_ends)
            growth = sum(
                self.token_counter(Message.from_dict(e.data["message"]))
                for e in branch
                if e.type == "message" and e.seq > previous_end
            )
            if not bypass_hysteresis and growth < max(
                1, int(assembly_budget * HYSTERESIS_RATIO)
            ):
                reuse = self._plan_reuse_eviction(
                    branch, active_source_seqs, pinned_source_seqs, system_messages, assembly_budget
                )
                if reuse.outcome == "reuse":
                    return reuse
        candidates = [item for index, item in enumerate(items) if index != latest_user]
        latest_user_item = items[latest_user] if latest_user is not None else None
        source_entries = {
            item.entry.id: item.entry
            for item in (*candidates, latest_user_item)
            if item is not None and item.entry is not None
        }
        if not source_entries:
            return (
                self._plan_reuse_eviction(
                    branch, active_source_seqs, pinned_source_seqs, system_messages, assembly_budget
                )
                if eviction_markers
                else _EvictionPlan("none-fallback")
            )
        if notification_history is None:
            return _EvictionPlan("fresh-notifications")
        source_ranges = [
            self._source_range(entry) for entry in source_entries.values()
        ]
        source_start, source_end = (
            min(a for a, _ in source_ranges),
            max(b for _, b in source_ranges),
        )
        replaces = tuple(
            dict.fromkeys(
                [
                    *(e.id for e in source_entries.values() if e.type == "compaction"),
                    *(marker.id for marker in invalid_markers),
                ]
            )
        )
        previous_floor = _fact_floor.previous_fact_floor(
            eviction_markers, invalid_markers
        )
        record_rows = self._eviction_records(candidates)
        source_messages = {
            entry.seq: Message.from_dict(entry.data["message"])
            for entry in branch
            if entry.type == "message"
        }
        floor_rebuild = _fact_floor.floor_rebuild_records(
            invalid_floor_markers, source_messages
        )
        records, floor_plan = _fact_floor.prepare_records(
            record_rows, previous_floor, floor_rebuild_records=floor_rebuild
        )
        latest_assistant_seq = self._latest_persisted_assistant_entry_seq(items)
        unconsumed = {
            i.source_seq
            for i in items
            if i.entry is not None
            and i.entry.type == "message"
            and (latest_assistant_seq is None or i.entry.seq > latest_assistant_seq)
            and (
                i.message.tool_result is not None
                or i.message.metadata.get("zeta_event") == "agent_notifications"
            )
        }
        sources, latest, inbox_done, _ = notification_history
        lanes = notification_lane_candidate(
            records, sources=sources, latest=latest, pending_question_ids=pending_question_ids, inbox_done=inbox_done,
            allows=lambda seq: seq not in unconsumed and source_start <= seq <= source_end,
        )
        records = lanes.records
        for seq, message in records:
            if is_notification_receipt(message):
                source_messages.pop(seq, None)
        fixed = [
            *system_messages,
            *([] if latest_user_item is None else [latest_user_item.message]),
        ]
        result = evict_messages(
            records,
            fixed_tokens=self._count(fixed),
            target_tokens=floor_plan.target(
                min(
                    assembly_budget,
                    self._request_budget.target_budget(
                        emergency=target_ratio == EMERGENCY_TARGET_RATIO
                    ),
                )
            ),
            token_counter=self.token_counter,
            unconsumed_source_seqs=unconsumed,
            source_messages=source_messages,
        )
        if not result.items_evicted and not invalid_floor_markers and not lanes.packed:
            return (
                self._plan_reuse_eviction(
                    branch, active_source_seqs, pinned_source_seqs, system_messages, assembly_budget
                )
                if eviction_markers
                else _EvictionPlan("none-fallback")
            )
        view = eviction_view(records, result)
        pinned_message = None
        pinned_seq = None
        pin_projection = None
        if latest_user_item is not None:
            pinned_seq = latest_user_item.source_seq
            pin_metadata = dict(latest_user_item.message.metadata)
            pin_metadata.pop("source_seq", None)
            pin_projection = replace(latest_user_item.message, metadata=pin_metadata)
            pinned_message = replace(
                pin_projection, metadata={**pin_metadata, "source_seq": pinned_seq}
            )
        view_messages = self._eviction_view_messages(
            view,
            pin_projection,
            ([] if floor_plan.message is None else [floor_plan.message]),
            pinned_seq=pinned_seq,
        )
        result_seqs = {
            id(m): int(m.metadata["source_seq"])
            for m in view_messages
            if m.tool_result is not None
        }
        # Interrupted results have no source row. Recreate them in the provider
        # projection with the same repair used when replaying the marker.
        repaired = with_interrupted_results(
            [_ContextItem(None, message) for message in view_messages], branch
        )
        proposed = floor_plan.proposed_messages(
            system_messages, [item.message for item in repaired]
        )
        truncated = truncate_tool_results(
            proposed, assembly_budget, result_seqs, self.token_counter
        )
        if truncated is None:
            return _EvictionPlan("none-fallback")
        context = self._context(truncated, True)
        telemetry = floor_plan.telemetry(
            result, context.token_count, self.token_counter
        )
        return _EvictionPlan(
            "marker",
            context,
            source_start,
            source_end,
            replaces,
            pinned_message,
            tuple(view),
            telemetry,
            floor_plan.floor,
        )

    def _plan_reuse_eviction(
        self,
        branch: Sequence[ConversationEntry],
        active_source_seqs: frozenset[int],
        pinned_source_seqs: Mapping[str, int | None],
        system_messages: Sequence[Message],
        assembly_budget: int,
    ) -> _EvictionPlan:
        visible = self._visible_items(branch, active_source_seqs=active_source_seqs, pinned_source_seqs=pinned_source_seqs)
        messages = [*system_messages, *(item.message for item in visible)]
        result_seqs = {
            id(m): int(m.metadata["source_seq"])
            for m in messages
            if m.tool_result is not None and type(m.metadata.get("source_seq")) is int
        }
        truncated = truncate_tool_results(
            messages, assembly_budget, result_seqs, self.token_counter
        )
        return (
            _EvictionPlan(
                "reuse",
                self._context(truncated, False) if truncated is not None else None,
            )
            if truncated is not None
            else _EvictionPlan("none-fallback")
        )

    @staticmethod
    def _active_markers(
        entries: Sequence[ConversationEntry],
    ) -> list[ConversationEntry]:
        markers = [entry for entry in entries if entry.type == "compaction"]
        superseded = {
            marker_id
            for marker in markers
            for marker_id in marker.data.get("replaces", [])
        }
        return [marker for marker in markers if marker.id not in superseded]

    def _committed_messages(
        self,
        items: Sequence[_ContextItem],
        boundary: int,
        system_messages: Sequence[Message],
        latest_user: int | None,
    ) -> list[Message]:
        committed = [item.message for item in items if item.fixed]
        committed.extend(
            item.message
            for index, item in enumerate(items)
            if not item.fixed and (index >= boundary or index == latest_user)
        )
        return [*system_messages, *committed]

    def _shrink_tail_boundary(
        self,
        items: Sequence[_ContextItem],
        boundary: int,
        system_messages: Sequence[Message],
        target: int,
        latest_user: int | None,
    ) -> int:
        minimum = self._minimum_tail_boundary(items)
        for candidate in range(boundary + 1, minimum + 1):
            if not self._is_valid_tail_boundary(items, candidate):
                continue
            messages = self._committed_messages(
                items, candidate, system_messages, latest_user
            )
            if self._count(messages) <= target:
                return candidate
        return minimum

    @staticmethod
    def _minimum_tail_boundary(items: Sequence[_ContextItem]) -> int:
        if not items:
            return 0
        last = len(items) - 1
        message = items[last].message
        if message.role is not MessageRole.TOOL_RESULT or message.tool_result is None:
            return last
        call_id = message.tool_result.tool_call_id
        call_index = ContextAssembler._find_tool_call(items, call_id, len(items))
        return last if call_index is None else call_index

    @staticmethod
    def _is_valid_tail_boundary(items: Sequence[_ContextItem], boundary: int) -> bool:
        call_indexes: dict[str, int] = {}
        for index, item in enumerate(items):
            for block in item.message.content:
                if isinstance(block, ToolUseContent):
                    call_indexes[block.tool_call.id] = index
        return all(
            item.message.tool_result is None
            or call_indexes.get(item.message.tool_result.tool_call_id, -1) >= boundary
            for item in items[boundary:]
        )

    @staticmethod
    def _is_completed_assistant(item: _ContextItem) -> bool:
        return (
            item.entry is not None
            and item.entry.type == "message"
            and item.message.role is MessageRole.ASSISTANT
            and (
                item.message.metadata.get(ASSISTANT_RESPONSE_STATE)
                == ASSISTANT_RESPONSE_COMPLETED
                or (
                    ASSISTANT_RESPONSE_STATE not in item.message.metadata
                    and not item.message.metadata.get(FAILED_TURN_MARKER)
                )
            )
        )

    @staticmethod
    def _latest_persisted_assistant_entry_seq(
        items: Sequence[_ContextItem],
    ) -> int | None:
        """Return the last successful response that proves model consumption.

        Legacy assistant messages without ``response_state`` count as completed
        unless they carry the existing failed-turn marker.
        """

        return next(
            (
                item.entry.seq
                for item in reversed(items)
                if item.entry is not None
                and item.entry.type == "message"
                and item.message.role is MessageRole.ASSISTANT
                and (
                    item.message.metadata.get(ASSISTANT_RESPONSE_STATE)
                    == ASSISTANT_RESPONSE_COMPLETED
                    or (
                        ASSISTANT_RESPONSE_STATE not in item.message.metadata
                        and not item.message.metadata.get(FAILED_TURN_MARKER)
                    )
                )
            ),
            None,
        )

    @staticmethod
    def _latest_user_index(items: Sequence[_ContextItem]) -> int | None:
        return next(
            (
                index
                for index in range(len(items) - 1, -1, -1)
                if items[index].message.role is MessageRole.USER
            ),
            None,
        )

    def _fit_tool_results(
        self, messages: list[Message], budget: int, result_seqs: Mapping[int, int], *, before_tokens: int
    ) -> AssembledContext | None:
        """Save ``messages`` with tool results truncated to fit, or None if they cannot."""
        truncated = truncate_tool_results(
            messages, budget, result_seqs, self.token_counter
        )
        if truncated is None:
            return None
        context = self._save(truncated, False)
        if self.capture_recorder is not None and truncated != messages:
            decision(self.capture_recorder, Kind.CONTEXT, Decision.TOOL_RESULT_TRUNCATED,
                     before=before_tokens, after=context.token_count)
        return context

    def _raise_over_budget(
        self, committed_tokens: int, budget: int, overflow: str
    ) -> NoReturn:
        """Raise for a request over ``budget``, blaming the committed tail when it alone overflows."""
        if committed_tokens <= budget:
            raise BudgetExceeded(overflow)
        model_limit = ollama_model_window_guidance(self.backend, self.token_budget)
        if model_limit is not None:
            raise BudgetExceeded(
                "system prompt and retained tail "
                f"({committed_tokens} tokens) exceed the model limit; {model_limit}"
            )
        raise BudgetExceeded(
            "system prompt and retained tail "
            f"({committed_tokens} tokens) exceed the token budget "
            f"({budget}); raise it with --token-budget"
        )

    def _context(self, messages: list[Message], compacted: bool) -> AssembledContext:
        return AssembledContext(
            messages=messages,
            token_count=self._count(messages),
            compacted=compacted,
        )

    def _save(self, messages: list[Message], compacted: bool) -> AssembledContext:
        context = self._context(messages, compacted)
        self.last_context = context
        return context

    def _count(self, messages: Sequence[Message]) -> int:
        counter = self.token_counter
        return sum(self._token_counts.count(message, counter) for message in messages)

    def _track_token_counts(self, items: Sequence[_ContextItem]) -> None:
        self._token_counts.track(
            (item.count_source, item.message)
            for item in items
            if item.count_source is not None
        )

    def _system_prompt_message(
        self, system_append: str = "", system_prompt: Message | None = None
    ) -> Message | None:
        prompt = self.system_prompt if system_prompt is None else system_prompt
        if not _text_from_message(prompt).strip():
            return None
        if not system_append:
            return prompt
        base = _text_from_message(prompt)
        return Message(MessageRole.SYSTEM, [TextContent(f"{base}\n\n{system_append}")])

    def _total_tokens(self, messages: Sequence[Message]) -> int:
        return self._request_budget.calibrated_tokens(self._count(messages))

    def _is_pending_delivery_metadata(self, metadata: Mapping[str, Any]) -> bool:
        prompt_id = metadata.get("zeta.pending_prompt_id")
        if (
            type(prompt_id) is str
            and prompt_id in self.store.delivery_fold.active_prompts
        ):
            return True
        return any(
            notification_id in self.store.delivery_fold.active_notifications
            for notification_id in staged_notification_ids(metadata)
        )

    def _visible_items(
        self,
        entries: Sequence[ConversationEntry],
        *,
        active_source_seqs: Collection[int],
        pinned_source_seqs: Mapping[str, int | None] | None = None,
        excluded: Counter[Decision] | None = None,
    ) -> list[_ContextItem]:
        all_markers = [entry for entry in entries if entry.type == "compaction"]
        superseded_ids: set[str] = set()
        for marker in all_markers:
            superseded_ids.update(marker.data.get("replaces", []))
        markers = [entry for entry in all_markers if entry.id not in superseded_ids]
        valid_markers = [
            entry
            for entry in markers
            if entry.data.get("kind") != EVICTION_KIND
            or valid_eviction_view(entry, active_source_seqs)
        ]
        if excluded is not None:
            if len(all_markers) != len(markers):
                excluded[Decision.EXCLUDED_SUPERSEDED] = len(all_markers) - len(markers)
            if len(markers) != len(valid_markers):
                excluded[Decision.EXCLUDED_BRANCH] = len(markers) - len(valid_markers)
        compacted_ranges = [
            (entry.data["source_seq_start"], entry.data["source_seq_end"])
            for entry in valid_markers
        ]
        pending_markers = sorted(
            valid_markers, key=lambda marker: marker.data["source_seq_start"]
        )
        items: list[_ContextItem] = []
        emitted_marker_ids: set[str] = set()
        failed_tool_call_ids: set[str] = set()
        pinned_source_seqs = pinned_source_seqs or {}
        for entry in entries:
            while (
                pending_markers
                and pending_markers[0].data["source_seq_start"] <= entry.seq
            ):
                marker = pending_markers.pop(0)
                items.extend(
                    self._marker_items(
                        marker,
                        active_source_seqs,
                        entries,
                        legacy_pinned_seq=pinned_source_seqs.get(marker.id),
                    )
                )
                emitted_marker_ids.add(marker.id)
            if entry.type == "compaction":
                continue
            if entry.type != "message":
                if excluded is not None:
                    excluded[Decision.EXCLUDED_ROLE] += 1
                continue
            raw_message = entry.data["message"]
            raw_metadata = raw_message.get("metadata", {})
            covered = any(
                start <= entry.seq <= end for start, end in compacted_ranges
            )
            if (
                covered
                and type(raw_metadata) is dict
                and not raw_metadata.get(FAILED_TURN_MARKER)
                and not self._is_pending_delivery_metadata(raw_metadata)
            ):
                if excluded is not None:
                    excluded[Decision.EXCLUDED_SUPERSEDED] += 1
                continue
            message = Message.from_dict(raw_message)
            if self._is_pending_delivery_metadata(message.metadata):
                if excluded is not None:
                    excluded[Decision.EXCLUDED_ROLE] += 1
                    excluded[Decision.NOTIFICATION_PENDING] += len(staged_notification_ids(message.metadata))
                continue
            if message.metadata.get(FAILED_TURN_MARKER):
                failed_tool_call_ids.update(
                    block.tool_call.id
                    for block in message.content
                    if isinstance(block, ToolUseContent)
                )
                continue
            if covered:
                if excluded is not None:
                    excluded[Decision.EXCLUDED_SUPERSEDED] += 1
                continue
            if (
                message.role is MessageRole.TOOL_RESULT
                and message.tool_result is not None
                and message.tool_result.tool_call_id in failed_tool_call_ids
            ):
                continue
            if excluded is not None and (notifications := staged_notification_ids(message.metadata)):
                excluded[Decision.NOTIFICATION_INCLUDED] += len(notifications)
            items.append(
                _ContextItem(
                    entry, without_client_delivery_marker(message), count_source=entry
                )
            )
        for marker in valid_markers:
            if marker.id not in emitted_marker_ids:
                items.extend(
                    self._marker_items(
                        marker,
                        active_source_seqs,
                        entries,
                        legacy_pinned_seq=pinned_source_seqs.get(marker.id),
                    )
                )
        return with_interrupted_results(items, entries)
    @staticmethod
    def _branch_id(entries: Sequence[ConversationEntry]) -> str | None:
        return entries[-1].id if entries else None

    def _tail_boundary(self, items: Sequence[_ContextItem]) -> int:
        tail_start = max(0, len(items) - self.retained_tail)
        while tail_start > 0 and not self._is_valid_tail_boundary(items, tail_start):
            tail_start = min(
                (
                    call_index
                    for item in items[tail_start:]
                    if (result := item.message.tool_result) is not None
                    and (call_index := self._find_tool_call(
                        items, result.tool_call_id, tail_start
                    )) is not None
                ),
                default=0,
            )
        return tail_start

    @staticmethod
    def _find_tool_call(
        items: Sequence[_ContextItem], call_id: str, before: int
    ) -> int | None:
        for index in range(before - 1, -1, -1):
            message = items[index].message
            if any(
                isinstance(block, ToolUseContent) and block.tool_call.id == call_id
                for block in message.content
            ):
                return index
        return None
