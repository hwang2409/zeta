"""Test generation readiness without admitting a child request."""

from __future__ import annotations

import hashlib
from contextlib import aclosing
from datetime import UTC, datetime
from enum import Enum, auto
from pathlib import Path

from ..accounts.static import StaticCredentials
from ..accounts.store import AccountCredentials
from ..accounts.usage import (
    AccountUsage,
    UsageState,
    normalize_usage,
    record_usage_snapshot,
)
from ..protocol.types import Message, MessageRole, StreamEventType, TextContent
from ..runtime.offload import await_joined_offload
from ..telemetry.final_body import (
    current_capture_home,
    current_logical_call,
    logical_call_scope,
    process_generation,
)
from ..telemetry.owner import ProbeOwner
from ..telemetry.recorder import ObservationRecorder
from .anthropic import AnthropicApiKeyCredential
from .completion import retryable_provider_error


class Readiness(Enum):
    READY = auto()
    RETRY = auto()
    STOP = auto()


def recovery_account(backend):
    credentials = getattr(backend, "token_store", None)
    # one owner per named account: two accounts on one endpoint never share a probe
    if isinstance(credentials, (AccountCredentials, StaticCredentials)):
        return credentials.account
    if isinstance(credentials, AnthropicApiKeyCredential):
        return "anthropic", hashlib.sha256(credentials.api_key.encode()).digest()
    return getattr(backend, "provider", None), getattr(backend, "base_url", None)


async def _exhausted(backend, credentials: AccountCredentials) -> bool:
    usage = AccountUsage(credentials.store)
    async with backend._lease.borrow("provider recovery usage") as client:
        response = await usage._request(credentials.account, client)
    if response.status_code in {401, 403}:
        response.raise_for_status()
    if not response.is_success:
        return False
    now = datetime.now(UTC)
    try:
        snapshot = normalize_usage(credentials.account.provider, response.json(), now)
    except (TypeError, ValueError):
        return False
    await await_joined_offload(record_usage_snapshot, credentials.store, credentials.account, snapshot, now)
    return UsageState(snapshot, "now").known_exhausted(now)


def _waiting(error: object, event_data=None) -> Readiness:
    # an exhausted plan is still waiting for its reset, like the usage pre-check above
    if getattr(error, "subscription_limit", None) is not None or retryable_provider_error(error, event_data):
        return Readiness.RETRY
    return Readiness.STOP


def probe_owner(backend) -> ProbeOwner:
    """Return the stable pseudonymous provider/account + process-generation probe owner."""
    provider = str(getattr(backend, "provider", None) or "unknown")
    account = recovery_account(backend)
    if isinstance(account, tuple):
        raw_key = "|".join(
            item.hex() if isinstance(item, bytes) else str(item) for item in account
        )
    else:
        raw_key = str(account)
    return ProbeOwner.for_account(provider, raw_key, process_generation())


def _resolve_probe_recorder(
    backend: object, home: Path | None, sock: Path | None,
) -> tuple[ObservationRecorder | None, Path | None]:
    if home is None and (bound := current_capture_home()) is not None:
        home, bound_sock = bound
        sock = sock or bound_sock
    elif home is None and (active := current_logical_call()) is not None:
        home = active.recorder.home
        sock = sock or active.socket_path
    recorder = ObservationRecorder.for_owner(home, probe_owner(backend)) if home is not None else None
    return recorder, sock


async def probe_readiness(
    backend,
    *,
    capture_home: Path | None = None,
    capture_socket_path: Path | None = None,
) -> Readiness:
    try:
        if isinstance(credentials := getattr(backend, "token_store", None), AccountCredentials) and await _exhausted(backend, credentials):
            return Readiness.RETRY
        recorder, sock = _resolve_probe_recorder(backend, capture_home, capture_socket_path)
        messages = (Message(MessageRole.USER, [TextContent("x")]),)
        with logical_call_scope(
            recorder=recorder,
            logical_owner_class="probe",
            socket_path=sock,
        ):
            async with aclosing(backend._complete_once(messages, (), probe=True)) as events:
                async for event in events:
                    if event.type == StreamEventType.ERROR:
                        return _waiting(event.error, event.data)
                    if event.type == StreamEventType.MESSAGE_UPDATE and (event.delta or event.content):
                        return Readiness.READY
    except Exception as exc:  # noqa: BLE001 - classify only; never persist a provider's error body
        status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
        if status in {401, 403}:
            return Readiness.STOP
        return _waiting(exc)
    return Readiness.RETRY
