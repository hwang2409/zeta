"""Admission and dispatch for provider requests owned by one session."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from ...accounts.model_admission import serving_refusal
from ...models.catalog import (
    ModelUnavailableError,
    OpenAIModelMetadata,
    OpenAIModelName,
)
from ...protocol.types import (
    CompletionBackend,
    ErrorInfo,
    Message,
    StreamEvent,
    StreamEventType,
)
from ...telemetry.fact_versions import decision
from ...telemetry.facts import (
    Decision,
    Kind,
    LinkFact,
    Operation,
    OperationOutcome,
    PhaseFact,
    Result,
)
from ...telemetry.final_body import current_logical_call, logical_call_scope
from ...telemetry.owner import SessionOwner
from ..session_tree_budget import BudgetPurpose, BudgetSource, SessionTreeBudget

if TYPE_CHECKING:
    from ...telemetry import SpanHandle
    from ...telemetry.recorder import ObservationRecorder


class RequestBudgetExceeded(RuntimeError):
    """The exact provider request exceeds the current session budget."""


def model_window_guidance(
    backend: CompletionBackend | None, token_budget: int
) -> str | None:
    """Explain a model window that prevents a larger request budget."""

    provider = getattr(backend, "provider", None)
    window = getattr(backend, "model_context_window", None)
    model = getattr(backend, "model", None)
    if type(window) is not int or window != token_budget or not isinstance(model, str):
        return None
    if provider == "ollama":
        return (
            f"Ollama model {model!r} has a context window ({window} tokens); "
            "increase num_ctx for this model in Ollama (up to its architecture "
            "limit), or use a model with a larger context window"
        )
    if provider == "openai":
        capabilities = getattr(backend, "capabilities", None)
        if (
            not isinstance(capabilities, OpenAIModelMetadata)
            or capabilities.context_window is not None
        ):
            return None
        try:
            name = OpenAIModelName.parse(model)
        except ValueError:
            return None
        return (
            f"OpenAI model {model!r} has an unknown context window "
            f"(using {window:,} tokens); set "
            f'[openai.endpoints.{name.profile}.models."{name.remote_id}"] '
            "context_window = <tokens> in settings.toml, "
            "or use a model with a known context window"
        )
    return None


@dataclass(frozen=True, slots=True)
class AdmittedSessionRequest:
    """One immutable, counted provider request ready for dispatch."""

    messages: tuple[Message, ...]
    tool_schemas: tuple[Mapping[str, Any], ...]
    token_budget: int
    estimated_tokens: int


class SessionRequestAdmission:
    """Build and dispatch exact requests through one session admission seam."""

    def __init__(
        self,
        *,
        estimate: Callable[[Sequence[Message], Sequence[Mapping[str, Any]]], int],
        budget: Callable[[], int],
        begin_attempt: Callable[[Sequence[Message], int], None],
        backend: CompletionBackend,
        inference_span: Callable[[CompletionBackend], SpanHandle],
        capture_recorder: ObservationRecorder | None = None,
        provider_budget: Callable[[], int] | None = None,
    ) -> None:
        self._estimate = estimate
        self._inference_span = inference_span
        self._budget = budget
        self._provider_budget = provider_budget
        self._begin_attempt = begin_attempt
        self._backend = backend
        self.capture_recorder = capture_recorder
        self.tree_budget: SessionTreeBudget | None = None
        self.source_session_id = ""

    async def admit(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[Mapping[str, Any]],
    ) -> AdmittedSessionRequest:
        """Count an exact request off-loop and reject it before dispatch."""

        final_messages = tuple(messages)
        final_tools = tuple(tool_schemas)
        token_budget = self._budget()
        estimated_tokens = await asyncio.to_thread(
            self._estimate, final_messages, final_tools
        )
        refused = estimated_tokens > token_budget
        decision(self.capture_recorder, Kind.CONTEXT,
                 Decision.BUDGET_REFUSED if refused else Decision.ACCEPTED,
                 result=Result.REFUSED if refused else Result.SUCCESS,
                 before=estimated_tokens, after=token_budget)
        if refused:
            message = (
                "provider request exceeds the current context window "
                f"({estimated_tokens} of {token_budget} tokens)"
            )
            guidance = model_window_guidance(
                self._backend,
                token_budget
                if self._provider_budget is None
                else self._provider_budget(),
            )
            if guidance is not None:
                message = f"{message}; {guidance}"
            raise RequestBudgetExceeded(message)
        return AdmittedSessionRequest(
            final_messages,
            final_tools,
            token_budget,
            estimated_tokens,
        )

    async def dispatch(
        self,
        backend: CompletionBackend,
        messages: Sequence[Message],
        tool_schemas: Sequence[Mapping[str, Any]],
        *,
        control: Any,
        purpose: BudgetPurpose,
        estimated_tokens: int | None = None,
        commit_input: Callable[[], Awaitable[None]] | None = None,
    ) -> Any:
        """Dispatch only an admitted request and record its exact estimate.

        Refuses first, before any tree-budget turn or provider call, when the
        serving account's fresh complete listing omits the backend's model: a
        listing that changed mid-turn, memory, and compaction all pass here.
        """
        if (refusal := serving_refusal(backend)) is not None:
            raise ModelUnavailableError(refusal)
        turn = None
        if self.tree_budget is not None:
            turn = await self.tree_budget.admit_turn(BudgetSource(self.source_session_id, purpose))
            control = replace(control, session_tree_turn=turn)
        if estimated_tokens is None:
            # Memory reconciliation already owns its project capture scope.
            try:
                return backend.complete(messages, tool_schemas, control=control)
            except BaseException:
                if turn is not None:
                    with suppress(Exception):
                        await turn.retire()
                raise

        recorder = self.capture_recorder
        socket_path = None
        if (
            recorder is None
            and (active := current_logical_call()) is not None
            and isinstance(active.recorder.owner, SessionOwner)
        ):
            recorder = active.recorder
            socket_path = active.socket_path
        with logical_call_scope(
            recorder=recorder,
            logical_owner_class="compaction" if purpose == "compaction" else "session",
            socket_path=socket_path,
        ) as call:
            operation = recorder.begin_operation(Operation(Kind.CONTEXT), socket_path=socket_path) if recorder else None
            if operation is not None:
                if call is not None:
                    operation.link(LinkFact('call', call.group_id))
                start = operation.offset_ns()
            outcome = Result.SUCCESS
            try:
                if commit_input is not None:
                    await commit_input()
                self._begin_attempt(messages, estimated_tokens)
                return backend.complete(messages, tool_schemas, control=control)
            except BaseException as exc:
                outcome = Result.CANCELLED if isinstance(exc, asyncio.CancelledError) else Result.FAILED
                if turn is not None:
                    with suppress(Exception):
                        await turn.retire()
                raise
            finally:
                if operation is not None:
                    operation.phase(PhaseFact('dispatch', start, operation.offset_ns()))
                    operation.finish(OperationOutcome(Kind.CONTEXT, outcome, estimated_tokens))

    def update_backend(self, backend: CompletionBackend) -> None:
        """Replace the backend used by admitted compaction requests."""

        self._backend = backend

    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[Mapping[str, Any]],
        *,
        control: Any,
    ) -> AsyncIterator[StreamEvent]:
        """Admit and dispatch one compaction request through this object."""

        # the agent loop's one-owner inference span, shared so a summary call is
        # a child of the compaction span that is current here
        from ...runtime.loop._completion import InferenceObservation

        request = await self.admit(messages, tool_schemas)
        with InferenceObservation() as inference:
            inference.start(self._inference_span(self._backend))
            completion = await self.dispatch(
                self._backend, request.messages, request.tool_schemas, control=control,
                purpose="compaction", estimated_tokens=request.estimated_tokens,
            )
            try:
                async for event in completion:
                    inference.observe(event)
                    if event.type is StreamEventType.ERROR:
                        inference.error = event.error or ErrorInfo("backend_error", "")
                    try:
                        yield event
                    except GeneratorExit:
                        # the summarizer stops reading at an ERROR it raises; that
                        # error, not the close, is the span's failure
                        if inference.error is None:
                            raise
                        return
            finally:
                close = getattr(completion, "aclose", None)
                if close is not None:
                    await close()
