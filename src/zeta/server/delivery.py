"""Negotiated idempotent delivery for serve send and steer requests."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import secrets
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from ..accounts.model_admission import serving_refusal
from ..core.delivery_tool_policy import (
    CausalToolPolicyOwner,
    PolicyError,
    PolicyRequest,
    PolicyRevision,
)
from ..core.store._client_delivery import (
    DeliveryDropReason,
    tag_client_delivery,
    valid_client_delivery_id,
)
from ..input_redaction import redact_oauth_callbacks
from ..model_input import ModelInputEnvelope
from ..protocol import host_context
from ..protocol.types import (
    MESSAGE_ORIGIN_METADATA,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEventType,
    TextContent,
    user_message_for_turn,
    with_message_origin,
)
from . import event_contract, model_selection
from .handlers import validation
from .protocol import ErrorDescriptor, EventDescriptor, ProtocolError
from .session_replay import image_echo_handles
from .session_replay.rows import RowFacts

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..core.store import ConversationStore
    from ..core.store._client_delivery import DeliveryMethod, DeliveryStatus
    from ..protocol.types import StreamEvent
    from .control import ServeControl
    from .runtime import SessionState
    from .session_controllers import SessionUse


def _redact_text(params: dict[str, Any]) -> dict[str, Any]:
    text = params.get("text")
    return {**params, "text": redact_oauth_callbacks(text)} if isinstance(text, str) else params


class TurnOutcome(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    FOREGROUND_CANCELED = "foreground-canceled"
    SESSION_CANCELED = "session-canceled"
    DISCONNECTED = "disconnected"


class DeliveryRequests:
    """Own feature gating, persistence, deduplication, and status queries."""

    def __init__(self, control: ServeControl) -> None:
        self._control = control
        # orders every busy check and turn start (send, steer acceptance, and
        # the end-of-turn decision in continue_after_turn) so only one wins.
        self._turn_guard = asyncio.Lock()
        self._published_policy: tuple[int, CausalToolPolicyOwner] | None = None

    def active_policy(self) -> PolicyRevision | None:
        binding = self._active_binding()
        return binding.current if binding is not None else None

    def _active_binding(self) -> CausalToolPolicyOwner | None:
        published = self._published_policy
        if (
            published is not None
            and published[0] == self._control._turn_generation
            and published[1].current.root_session_id == self._control.runtime.session_id
        ):
            return published[1]
        return None

    def _publish_policy(self, store: ConversationStore, delivery_id: str, revision: PolicyRevision) -> None:
        control = self._control
        control.server.publish_session_event(
            control.event_source(control.runtime.session_id),
            EventDescriptor.DELIVERY_TOOL_POLICY_CHANGED,
            replay_row=RowFacts(seq=store.client_delivery_acceptance_seq(delivery_id)),
            data=revision.summary(),
        )

    # Each request runs as one completion that owns the request's session use:
    # the commit, its echo, and its turn start finish even after the request is
    # cancelled, and the record cannot close before they do.
    async def send(
        self, use: SessionUse, params: dict[str, Any], features: frozenset[str]
    ) -> dict[str, object]:
        return await use.run(self._guarded(self._send, _redact_text(params), features))

    async def send_images(
        self, use: SessionUse, params: dict[str, Any], features: frozenset[str]
    ) -> dict[str, object]:
        return await use.run(self._guarded(self._send_images, _redact_text(params), features))

    async def steer(
        self, use: SessionUse, params: dict[str, Any], features: frozenset[str]
    ) -> dict[str, object]:
        return await use.run(self._steer(_redact_text(params), features))

    async def _guarded(
        self,
        work: Callable[[dict[str, Any], frozenset[str]], Coroutine[Any, Any, dict[str, object]]],
        params: dict[str, Any],
        features: frozenset[str],
    ) -> dict[str, object]:
        async with self._turn_guard:
            return await work(params, features)

    @asynccontextmanager
    async def idle_state_change(
        self,
        *,
        busy_error: Callable[[], ProtocolError],
    ) -> AsyncIterator[None]:
        """Serialize one idle state change against send, steer, chained turns, and wakes."""
        control = self._control
        async with self._turn_guard:
            with control.hold_wake_start():
                if control.state_change_busy() or (
                    control._turn_handoff_task is not None
                    and not control._turn_handoff_task.done()
                ):
                    raise busy_error()
                if (loop := control.runtime.loop) is not None:
                    await loop.idle_compaction.preempt()
                yield

    async def _refuse_unavailable_model(self, features: frozenset[str]) -> None:
        """Before any user message, delivery row, ack, or turn: refuse a model the serving account cannot use.

        A replayed duplicate is answered before this check, so an accepted delivery
        keeps its result; a refusal found later ends that turn the normal way.
        """
        loop = self._control.runtime.loop
        if loop is not None and (refusal := serving_refusal(loop.backend)) is not None:
            raise model_selection.unavailable_error(
                refusal, typed="model_availability_v1" in features,
                legacy=ProtocolError(ErrorDescriptor.STATE_UNAVAILABLE, refusal.message()),
            )

    async def _send(
        self, params: dict[str, Any], features: frozenset[str]
    ) -> dict[str, object]:
        request = _policy_request(params, features)
        control = self._control
        runtime = control.runtime
        loop = runtime.loop
        if loop is None or runtime.opened is None:
            raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "no active session")
        delivery_id = self._delivery_id(params, features)
        context = _host_context(params, features)
        digest = _policy_digest("send", params, request, ("text", "input_id", "host_context"))
        duplicate = await self._duplicate(
            delivery_id, method="send", policy_digest=digest,
            policy_requested=request is not None, features=features,
        )
        if duplicate is not None:
            return duplicate
        control.reject_client_turn_if_detached()
        control._reject_if_unhealthy()
        if control.turn_busy():
            raise ProtocolError(
                ErrorDescriptor.OPERATION_BUSY, "a turn is already running"
            )
        await self._refuse_unavailable_model(features)
        value = control._model_inputs.resolve(
            runtime.session_id,
            params,
            enabled="model_input_ids" in features,
        )
        message = value.message
        if context is not None:
            message = host_context.attach(
                user_message_for_turn(value.text, origin=value.origin, message=message),
                context,
            )
        if delivery_id is None and request is None:
            await control.user_message(
                value.display_text, "send", features, origin=value.origin,
                host_context=None if context is None else host_context.wire(context),
            )
            control.start_turn(
                value.text,
                origin=value.origin,
                user_message=message,
                allow_assistant_reset="assistant_reset" in features,
            )
            return {"accepted": True, "session_id": runtime.session_id}

        echo_id = delivery_id
        delivery_id = delivery_id or secrets.token_hex(16)
        policy = (
            PolicyRevision(secrets.token_hex(16), runtime.session_id, 1, 0, request.admit_send(), digest)
            if request is not None else None
        )
        message = tag_client_delivery(
            user_message_for_turn(value.text, origin=value.origin, message=message),
            delivery_id,
        )
        outcome: dict[str, object] = {
            "accepted": True,
            "session_id": runtime.session_id,
        }

        store = runtime.opened.store
        published_policy, canceled = await _commit_delivery(
            store, delivery_id, "send", "delivered", outcome,
            message=message, policy=policy,
            digest=digest if _POLICY_FEATURE in features else None,
        )

        binding = loop._background_owner.deferred_policies.register(published_policy) if published_policy is not None else None
        if published_policy is not None and binding is not None:
            self._published_policy = (control._turn_generation + 1, binding)
            loop._viewed_delivery_binding = binding
            self._publish_policy(store, delivery_id, published_policy)
        else:
            self._published_policy = None

        def start() -> None:
            with (loop.tool_registry.delivery_turn(binding) if binding is not None else nullcontext()):
                control.start_turn(
                    value.text, origin=value.origin, user_message=message,
                    persist_user_message=False, allow_assistant_reset="assistant_reset" in features,
                    deliveries=frozenset() if echo_id is None else frozenset({echo_id}),
                )

        await _deliver_after_commit(
            lambda: control.user_message(
                value.display_text, "send", features, delivery_id=echo_id,
                host_context=None if context is None else host_context.wire(context),
            ),
            start,
            canceled=canceled,
        )
        return _policy_result(outcome, published_policy, features)

    async def _send_images(
        self, params: dict[str, Any], features: frozenset[str]
    ) -> dict[str, object]:
        from .handlers import send_images

        _reject_host_context(params)
        control = self._control
        runtime = control.runtime
        if runtime.loop is None or runtime.opened is None:
            raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "no active session")
        delivery_id = self._delivery_id(
            params, features, feature="send_images_delivery_id"
        )
        control.reject_client_turn_if_detached()
        control._reject_if_unhealthy()
        if control.turn_busy():
            raise ProtocolError(
                ErrorDescriptor.OPERATION_BUSY, "a turn is already running"
            )
        validation.require_mutable(runtime, control.has_pending_approvals())
        worker = asyncio.create_task(
            asyncio.to_thread(send_images.prepare_image_delivery, runtime, params)
        )
        try:
            # test-contract: seam request cancellation owns and cleans up this worker
            prepared = await asyncio.shield(worker)
        except asyncio.CancelledError:
            await _cleanup_canceled_image_delivery(worker, runtime)
            raise
        try:
            duplicate = await self._duplicate(
                delivery_id, payload_digest=prepared.payload_digest
            )
            if duplicate is None:  # an already committed send replays; a new one is checked first
                await self._refuse_unavailable_model(features)
        except (Exception, asyncio.CancelledError):
            await asyncio.to_thread(
                send_images.cleanup_image_delivery, runtime, prepared
            )
            raise
        if duplicate is not None:
            await asyncio.to_thread(
                send_images.cleanup_image_delivery, runtime, prepared
            )
            return duplicate
        message = prepared.message
        text = params.get("text", "")
        assert isinstance(text, str)
        if delivery_id is None and not image_echo_handles(features):
            try:
                await control.user_message(text, "send", features, prepared.attachments)
            except asyncio.CancelledError:
                await asyncio.to_thread(
                    send_images.cleanup_image_delivery, runtime, prepared
                )
                raise
            control.start_turn(
                text, message, allow_assistant_reset="assistant_reset" in features
            )
            return {"accepted": True, "session_id": runtime.session_id}

        if delivery_id is not None:
            message = tag_client_delivery(message, delivery_id, prepared.payload_digest)
        outcome: dict[str, object] = {
            "accepted": True,
            "session_id": runtime.session_id,
        }
        store = runtime.opened.store
        attachment_row: tuple[int, str] | None = None

        def capture_attachment_row() -> None:
            nonlocal attachment_row
            # The message is the last row of this commit, including when tagged.
            row_id = store.active_branch_head_id()
            assert row_id is not None
            attachment_row = (store.active_branch_head_sequence(), row_id)

        canceled_after_commit = False
        try:
            if delivery_id is None:
                await store.append_message_async(message, on_persisted=capture_attachment_row)
            else:
                await store.append_client_delivery_async(
                    delivery_id,
                    "send",
                    "delivered",
                    outcome,
                    message=message,
                    on_persisted=capture_attachment_row,
                )
        except asyncio.CancelledError:
            if attachment_row is None:
                await asyncio.to_thread(
                    send_images.cleanup_image_delivery, runtime, prepared
                )
                raise
            canceled_after_commit = True

        await _deliver_after_commit(
            lambda: control.user_message(
                text,
                "send",
                features,
                prepared.attachments,
                delivery_id=delivery_id,
                attachment_row=attachment_row,
            ),
            lambda: control.start_turn(
                text,
                message,
                persist_user_message=False,
                allow_assistant_reset="assistant_reset" in features,
                deliveries=frozenset() if delivery_id is None else frozenset({delivery_id}),
            ),
            canceled=canceled_after_commit,
        )
        return outcome

    async def _steer(
        self, params: dict[str, Any], features: frozenset[str]
    ) -> dict[str, object]:
        _reject_host_context(params)
        request = _policy_request(params, features)
        control = self._control
        runtime = control.runtime
        loop = runtime.loop
        if loop is None or runtime.opened is None:
            raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "no active session")
        requested_delivery_id = self._delivery_id(params, features)
        digest = _policy_digest("steer", params, request, ("text",))
        async with self._turn_guard:
            duplicate = await self._duplicate(
                requested_delivery_id, method="steer", policy_digest=digest,
                policy_requested=request is not None, features=features,
            )
            if duplicate is not None:
                return duplicate
            control._reject_if_unhealthy()
            text = validation.required_string(params, "text")
            if not control.turn_busy():
                raise ProtocolError(
                    ErrorDescriptor.STATE_UNAVAILABLE, "no turn is running"
                )
            await self._refuse_unavailable_model(features)
            binding = self._active_binding()
            async with (binding.publication_lock if binding is not None else nullcontext()):
                if self._active_binding() is not binding:
                    raise ProtocolError(ErrorDescriptor.STATE_UNAVAILABLE, "no turn is running")
                policy = _steer_policy(binding.current if binding is not None else None, request, digest)
                message = with_message_origin(
                    Message(MessageRole.USER, [TextContent(text)]), MessageOrigin.USER
                )
                delivery_id = requested_delivery_id or secrets.token_hex(16)
                outcome: dict[str, object] = {"accepted": True}
                published_policy, canceled = await _commit_delivery(
                    runtime.opened.store, delivery_id, "steer", "queued", outcome,
                    accepted_message=message, policy=policy,
                    digest=digest if policy is not None or _POLICY_FEATURE in features else None,
                )
                if published_policy is not None and request is not None:
                    assert binding is not None
                    binding.publish(published_policy)
                    self._publish_policy(runtime.opened.store, delivery_id, published_policy)
                loop.steer(tag_client_delivery(message, delivery_id))

        await _deliver_after_commit(
            lambda: control.user_message(
                text, "steer", features, delivery_id=requested_delivery_id
            ),
            lambda: None,
            canceled=canceled,
        )
        return _policy_result(outcome, published_policy, features)

    async def finalize_turn(
        self,
        session_id: str,
        state: SessionState,
        turn_id: str,
        outcome: TurnOutcome,
        *,
        inbox_message_ids: tuple[str, ...] = (),
    ) -> None:
        """Finish durable lifecycle work despite cancellation of the turn task."""

        task = asyncio.create_task(
            self._write_turn_end(
                session_id,
                state,
                turn_id,
                outcome,
                inbox_message_ids=inbox_message_ids,
            )
        )
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                pass
        task.result()

    async def _write_turn_end(
        self,
        session_id: str,
        state: SessionState,
        turn_id: str,
        outcome: TurnOutcome,
        *,
        inbox_message_ids: tuple[str, ...],
    ) -> None:
        # a completed turn keeps its unconsumed steering: continue_after_turn
        # starts the next turn with it once turn_end is published.
        reason = {
            TurnOutcome.FAILED: "failed",
            TurnOutcome.SESSION_CANCELED: "abort",
            TurnOutcome.DISCONNECTED: "disconnect",
        }.get(outcome)
        if reason is not None:
            self._published_policy = None
            await self._drop_steering(session_id, state, reason)
        turn_reason = {
            TurnOutcome.COMPLETED: "completed",
            TurnOutcome.FOREGROUND_CANCELED: "user_stop",
            TurnOutcome.SESSION_CANCELED: "user_stop",
            TurnOutcome.FAILED: "error",
            TurnOutcome.DISCONNECTED: "disconnect",
        }[outcome]
        store = state.opened.store
        await store.append_turn_end_async(turn_id, turn_reason, inbox_message_ids=inbox_message_ids)

    async def finalize_or_fail(
        self,
        session_id: str,
        state: SessionState,
        turn_id: str,
        outcome: TurnOutcome,
        *,
        agent_end: StreamEvent | None = None,
    ) -> TurnOutcome:
        """Finalize the turn; if that raises, end it as failed so the client
        still gets an error, turn_end, and agent_end, and no steer stays queued."""
        try:
            try:
                await self.finalize_turn(
                    session_id, state, turn_id, outcome,
                    inbox_message_ids=() if agent_end is None else agent_end.inbox_message_ids,
                )
                return outcome
            except Exception as exc:  # a raise here would wedge the session
                logger.exception(
                    "serve turn finalization failed: session=%s turn=%s",
                    session_id,
                    turn_id,
                )
                error = {"code": "server_error", "message": str(exc)}
            try:
                await self._drop_steering(session_id, state, "failed")
            except Exception:  # the turn must still be released
                logger.exception(
                    "dropping steering after failed finalization failed: session=%s",
                    session_id,
                )
            await self._control._notify(
                event_contract.STREAM_EVENT_WIRE_EVENTS[StreamEventType.ERROR],
                session_id,
                error=error,
                data={},
            )
            return TurnOutcome.FAILED
        finally:
            self._release_turn(state, asyncio.current_task())

    def _release_turn(
        self, state: SessionState, owner_task: asyncio.Task[Any] | None
    ) -> None:
        control = self._control
        control._approvals.prune_ended()
        if control.runtime.state is state:
            state.turn_finished()
        if control._turn_task is owner_task:
            control._turn_handoff_task = owner_task
            control._turn_end_published = False
            control._turn_task = None
            control._turn_cancel_outcome = None

    async def continue_after_turn(
        self,
        session_id: str,
        state: SessionState,
        *,
        allow_assistant_reset: bool = True,
    ) -> None:
        """Answer steering a completed turn did not consume, else wake for notifications.

        Call last in the finished turn task, after its turn_end is published.
        The guard orders this decision against send and steer: a steer that
        passed its busy check is queued before this check, a later steer sees
        no running turn, and a send either starts the turn this check finds or
        sees the turn this decision starts and gets OPERATION_BUSY.
        """

        control = self._control
        async with self._turn_guard:
            running = control._turn_task
            if (
                running is not None
                and not running.done()
                and running is not asyncio.current_task()
            ):
                # a send started that turn under the guard; its first provider
                # request reads the queued steering, and its end wakes as needed.
                return
            steering = state.opened.store.pending_client_steering()
            if not steering:
                self._published_policy = None
                control._schedule_background_wake(session_id)
                return
            controllers = control.server.controllers
            registry = control.server.connections
            shutting_down = registry is not None and registry.frozen
            controller_present = control.controller_present()
            if (
                not shutting_down
                and not controllers.is_closing(control)
                and controller_present
                and not control.client_turn_detached()
                and control.runtime.state is state
            ):
                # the next turn's first provider request drains the queue,
                # so each steer becomes delivered exactly as a mid-turn steer.
                binding = self._active_binding()
                self._published_policy = (control._turn_generation + 1, binding) if binding is not None else None
                with control.runtime.loop.tool_registry.delivery_turn(binding):
                    control.start_turn(
                        "\n\n".join(
                            block.text
                            for message in steering
                            for block in message.content
                            if isinstance(block, TextContent)
                        ),
                        persist_user_message=False,
                        allow_assistant_reset=allow_assistant_reset,
                        # Queued steer ids may be server-random; they never match.
                        deliveries=state.opened.store.pending_client_steering_ids(),
                    )
                return
            if not shutting_down and not controller_present:
                # The finished turn's record need not still own the session.
                resident = controllers.resident(session_id)
                controller_present = (
                    resident is not None and resident.control.controller_present()
                )
            reason: DeliveryDropReason = (
                "turn_end" if controller_present and not shutting_down else "disconnect"
            )
            self._published_policy = None
        await self._drop_steering(session_id, state, reason)

    async def _drop_steering(
        self, session_id: str, state: SessionState, reason: DeliveryDropReason
    ) -> None:
        async with self._turn_guard:
            dropped = await state.opened.store.drop_client_steering_async(reason)
        for entry, accepted_message in dropped:
            row = event_contract.delivery_status_row(entry, accepted_message)
            await self._control._notify(
                event_contract.AUXILIARY_WIRE_EVENTS[
                    event_contract.AuxiliaryEvent.DELIVERY_STATUS
                ],
                session_id,
                replay_row=RowFacts(seq=entry.seq),
                **{key: value for key, value in row.items() if key != "event"},
            )

    def status(
        self, params: dict[str, Any], features: frozenset[str], *, lookup: bool
    ) -> dict[str, object]:
        control = self._control
        _require_feature(features, "delivery_id", "delivery_status")
        delivery_id = _required_delivery_id(params)
        if not lookup:
            # A joined observer cannot originate deliveries.
            return {"delivery_id": delivery_id, "status": "unknown"}
        runtime = control.runtime
        if runtime.opened is None:
            raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "no active session")
        store = runtime.opened.store
        delivery = store.client_delivery(delivery_id)
        if delivery is not None:
            return {"delivery_id": delivery_id, "status": delivery.status}
        outcome = store.client_delivery_outcome(delivery_id)
        if outcome is not None:
            return {
                "delivery_id": delivery_id,
                "status": "evicted",
                "outcome": outcome,
            }
        return {"delivery_id": delivery_id, "status": "unknown"}

    def _delivery_id(
        self,
        params: dict[str, Any],
        features: frozenset[str],
        *,
        feature: str = "delivery_id",
    ) -> str | None:
        if "delivery_id" not in params:
            return None
        _require_feature(features, feature, "delivery_id")
        _require_feature(features, "delivery_id", "delivery_id")
        return _required_delivery_id(params)

    async def _duplicate(
        self, delivery_id: str | None, *, payload_digest: str | None = None,
        method: str | None = None, policy_digest: str | None = None,
        policy_requested: bool = False, features: frozenset[str] = frozenset(),
    ) -> dict[str, object] | None:
        runtime = self._control.runtime
        if delivery_id is None or runtime.opened is None:
            return None
        store = runtime.opened.store
        delivery = await store.replay_client_delivery(delivery_id)
        if delivery is not None:
            if (
                (payload_digest is not None and delivery.payload_digest != payload_digest)
                or (delivery.policy_request_digest is not None and (
                    method != delivery.method or policy_digest != delivery.policy_request_digest
                ))
                or (policy_requested and delivery.policy_request_digest is None)
            ):
                raise ProtocolError(
                    ErrorDescriptor.DELIVERY_ID_EVICTED,
                    "delivery id already used for a different payload",
                    {"outcome": delivery.status},
                )
            if delivery.status == "dropped":
                outcome = {**delivery.outcome, "accepted": False, "duplicate": True, "status": "dropped"}
                return _policy_result(outcome, delivery.delivery_tool_policy, features)
            return _policy_result({**delivery.outcome, "duplicate": True}, delivery.delivery_tool_policy, features)
        outcome = store.client_delivery_outcome(delivery_id)
        if outcome is not None:
            raise ProtocolError(
                ErrorDescriptor.DELIVERY_ID_EVICTED,
                "delivery id already used",
                {"outcome": outcome},
            )
        return None


_POLICY_FEATURE = "delivery_tool_policy_v1"
_POLICY_FIELD = "delivery_tool_policy"


def _invalid_policy() -> ProtocolError:
    descriptor = ErrorDescriptor.DELIVERY_TOOL_POLICY_INVALID
    return ProtocolError(descriptor, descriptor.meaning)


def _policy_request(params: Mapping[str, object], features: frozenset[str]) -> PolicyRequest | None:
    if _POLICY_FIELD not in params:
        return None
    if _POLICY_FEATURE not in features:
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "invalid params")
    try:
        return PolicyRequest.from_wire(params[_POLICY_FIELD])
    except PolicyError:
        raise _invalid_policy() from None


def _steer_policy(
    current: PolicyRevision | None, request: PolicyRequest | None, digest: str,
) -> PolicyRevision | None:
    if request is None:
        return current
    if current is None:
        raise _invalid_policy()
    try:
        overlay = current.overlay.narrow(request)
    except PolicyError:
        raise _invalid_policy() from None
    return PolicyRevision(
        current.causal_policy_id, current.root_session_id,
        current.revision + 1, current.revision, overlay, digest,
    )


def _policy_digest(
    method: str, params: Mapping[str, object], policy: PolicyRequest | None, keys: tuple[str, ...],
) -> str:
    material = {
        "method": method, "version": 1,
        "payload": {key: params[key] for key in keys if key in params},
        _POLICY_FIELD: None if policy is None else json.loads(policy.canonical_bytes()),
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()


def _policy_result(
    outcome: dict[str, object], revision: PolicyRevision | None, features: frozenset[str],
) -> dict[str, object]:
    result = {key: value for key, value in outcome.items() if key != _POLICY_FIELD}
    if revision is not None and _POLICY_FEATURE in features:
        result[_POLICY_FIELD] = revision.summary()
    return result


async def _commit_delivery(
    store: ConversationStore, delivery_id: str, method: DeliveryMethod, status: DeliveryStatus,
    outcome: dict[str, object], *, message: Message | None = None,
    accepted_message: Message | None = None, policy: PolicyRevision | None, digest: str | None,
) -> tuple[PolicyRevision | None, bool]:
    stored_outcome = outcome if policy is None else {
        **outcome, _POLICY_FIELD: policy.overlay.stored_outcome_summary(),
    }
    try:
        accepted = await store.append_client_delivery_async(
            delivery_id, method, status, stored_outcome, message=message, accepted_message=accepted_message,
            delivery_tool_policy=policy, policy_request_digest=digest,
        )
    except (Exception, asyncio.CancelledError) as exc:
        # The writer publishes its durable delta before propagating cancellation
        # or a post-persisted effect failure. Only the accepted row authorizes work.
        canceled = isinstance(exc, asyncio.CancelledError)
        if not canceled and digest is None:
            raise
        accepted = store.client_delivery(delivery_id)
        if accepted is None and digest is not None:
            # A failure at the durable/resident seam may leave the owner index
            # behind disk. Refresh via the same locked log reader, never the request.
            recovery = asyncio.create_task(store._refresh_off_loop())
            while not recovery.done():
                try:
                    await asyncio.shield(recovery)
                except asyncio.CancelledError:
                    canceled = True
            recovery.result()
            accepted = store.client_delivery(delivery_id)
        if accepted is None or (digest is not None and (
            accepted.method != method or accepted.policy_request_digest != digest
        )):
            raise
        return accepted.delivery_tool_policy if policy is not None else None, canceled
    return accepted.delivery_tool_policy if policy is not None else None, False


async def _cleanup_canceled_image_delivery(
    worker: asyncio.Task[Any], runtime: Any
) -> None:
    from .handlers import send_images

    settled = asyncio.Event()
    worker.add_done_callback(lambda _: settled.set())
    while not settled.is_set():
        try:
            await asyncio.shield(settled.wait())
        except asyncio.CancelledError:
            continue
    if worker.cancelled() or worker.exception() is not None:
        return
    cleanup = asyncio.create_task(
        asyncio.to_thread(
            send_images.cleanup_image_delivery, runtime, worker.result()
        )
    )
    while not cleanup.done():
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            continue
    cleanup.result()


async def _deliver_after_commit(
    echo: Callable[[], Coroutine[Any, Any, None]],
    work: Callable[[], object],
    *,
    canceled: bool,
) -> None:
    """Run the best-effort echo, then the committed work exactly once.

    The work runs in this frame's ``finally``, never inside the echo task, so no
    cancel or echo failure can skip it. A caller already canceled at commit gets
    no echo. The first cancel during the echo reaches the echo task once, so the
    bounded frame-write abort runs; later cancels wait for it. A caller cancel is
    re-raised after the work; otherwise an echo error is.
    """
    error: BaseException | None = None
    try:
        if not canceled:
            task = asyncio.create_task(echo())
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    if not canceled:
                        canceled = True
                        task.cancel()
            if not task.cancelled():
                error = task.exception()
    finally:
        work()
    if canceled:
        raise asyncio.CancelledError
    if error is not None:
        raise error


def _host_context(
    params: dict[str, Any], features: frozenset[str]
) -> dict[str, Any] | None:
    if "host_context" not in params:
        return None
    _require_feature(features, "send_host_context", "host_context")
    value = params["host_context"]
    try:
        return host_context.validate(value)
    except host_context.HostContextError as exc:
        if exc.byte_count is not None:
            raise ProtocolError(
                ErrorDescriptor.HOST_CONTEXT_TOO_LARGE,
                f"host_context exceeds {host_context.MAX_BYTES} bytes",
                {"limit_bytes": host_context.MAX_BYTES, "bytes": exc.byte_count},
            ) from None
        raise ProtocolError(
            ErrorDescriptor.HOST_CONTEXT_INVALID,
            "host_context must be an object with data and an optional one-line label",
            {"reason": exc.reason},
        ) from None


def _reject_host_context(params: dict[str, Any]) -> None:
    if "host_context" in params:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS, "host_context is only accepted on send"
        )


def _require_feature(features: frozenset[str], feature: str, param: str) -> None:
    if feature not in features:
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            f"{param} requires negotiated feature '{feature}'",
        )


def _required_delivery_id(params: dict[str, Any]) -> str:
    value = params.get("delivery_id")
    if not valid_client_delivery_id(value):
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            "delivery_id must be 1-128 ASCII letters, digits, '.', '_', ':', or '-'",
        )
    return value


@dataclass(frozen=True, slots=True)
class ResolvedModelInput:
    text: str
    display_text: str
    origin: MessageOrigin
    message: Message | None


class PendingModelInputs:
    """Issue and consume single-use IDs for server-generated envelopes."""

    def __init__(self, *, limit: int = 32) -> None:
        self._limit = limit
        self._inputs: dict[str, tuple[str, ModelInputEnvelope]] = {}

    def register(self, session_id: str, envelope: ModelInputEnvelope) -> str:
        while len(self._inputs) >= self._limit:
            del self._inputs[next(iter(self._inputs))]
        input_id = secrets.token_urlsafe(24)
        self._inputs[input_id] = (session_id, envelope)
        return input_id

    def registrar(
        self, session_id: str, *, enabled: bool
    ) -> Callable[[ModelInputEnvelope], str] | None:
        if not enabled:
            return None
        return lambda envelope: self.register(session_id, envelope)

    def resolve(
        self, session_id: str, params: Mapping[str, object], *, enabled: bool
    ) -> ResolvedModelInput:
        has_text, has_input_id = "text" in params, "input_id" in params
        if has_text == has_input_id:
            raise ValueError("send requires exactly one of text or input_id")
        if has_text:
            text = params["text"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("text must be a nonempty string")
            return ResolvedModelInput(text, text, MessageOrigin.USER, None)
        if not enabled:
            raise ValueError("input_id requires the negotiated model_input_ids feature")
        input_id = params["input_id"]
        if not isinstance(input_id, str) or not input_id:
            raise ValueError("input_id must be a nonempty string")
        pending = self._inputs.pop(input_id, None)
        if pending is None or pending[0] != session_id:
            raise ValueError("input_id is invalid or expired")
        envelope = pending[1]
        message = Message(
            MessageRole.USER,
            [TextContent(envelope.text)],
            metadata={
                MESSAGE_ORIGIN_METADATA: envelope.origin.value,
                "zeta.user_display_text": envelope.display_text,
            },
        )
        return ResolvedModelInput(
            envelope.text, envelope.display_text, envelope.origin, message
        )
