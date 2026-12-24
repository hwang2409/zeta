"""Attest exact requests using only a live, transport-owned delivery."""

from __future__ import annotations

from base64 import urlsafe_b64encode
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Lock
from typing import Protocol

from . import wire as w
from .policy import AuthorityPolicy, AuthorityProjection, AuthorityTarget


class SignerAdapter(Protocol):
    """Blocking interface for a front-door certificate subject, never a root."""

    @property
    def key_id(self) -> str: ...

    def healthy(self) -> bool: ...

    def sign(self, message: bytes) -> bytes: ...


@dataclass(frozen=True, eq=False, slots=True)
class ActiveDelivery:
    source_class: str
    event_id: str
    notify_on_complete: bool

    def capture_turn(self, turn_id: str):
        from ..mesh_status.occurrence import TurnBinding

        return TurnBinding(turn_id, self.source_class, self.notify_on_complete)


class AuthoritySigner:
    """One front-door session. The verified ingress owns the delivery lifetime.

    No JSON is decoded to an ActiveDelivery. Only the trusted ingress can
    register one, against the actual connection object (not a caller id).
    The registry lock protects identity checks only, never I/O or crypto.
    """

    def __init__(self, policy: AuthorityPolicy, session_id: str, adapter: SignerAdapter | None = None):
        self.policy = policy
        self.session_id = w.oid(session_id)
        self._adapter = adapter
        self._lock = Lock()
        self._active: dict[object, ActiveDelivery] = {}

    @contextmanager
    def authenticated_delivery(self, owner: object, source_class: str, event_id: str,
                               *, notify_on_complete: bool) -> Iterator[ActiveDelivery]:
        """Enter only after authenticating the operator in the source transport."""
        with self._delivery(owner, w.enum(source_class, {"imessage", "web"}), event_id, notify_on_complete) as delivery:
            yield delivery

    @contextmanager
    def autonomous_delivery(self, owner: object, event_id: str, *, notify_on_complete: bool) -> Iterator[ActiveDelivery]:
        """An independent lifetime; operator authority is never inherited."""
        with self._delivery(owner, "front_door_agent", event_id, notify_on_complete) as delivery:
            yield delivery

    @contextmanager
    def _delivery(self, owner: object, source_class: str, event_id: str,
                  notify_on_complete: bool) -> Iterator[ActiveDelivery]:
        w.require(type(notify_on_complete) is bool)
        delivery = ActiveDelivery(source_class, w.oid(event_id), notify_on_complete)
        with self._lock:
            w.require(owner not in self._active, "delivery_already_active")
            self._active[owner] = delivery
        try:
            yield delivery
        finally:
            with self._lock:
                if self._active.get(owner) is delivery:
                    del self._active[owner]

    def end_delivery(self, owner: object) -> None:
        with self._lock:
            self._active.pop(owner, None)

    def current_delivery(self, owner: object) -> ActiveDelivery | None:
        with self._lock:
            return self._active.get(owner)

    def _require_active(self, delivery: ActiveDelivery | None) -> None:
        with self._lock:
            w.require(delivery is not None and delivery in self._active.values(), "invalid_delivery")

    def inspect(self) -> AuthorityProjection:
        return self.policy._inspect(*self._signer_state())

    def _signer_state(self) -> tuple[str | None, str]:
        if self._adapter is None:
            return None, "not_configured"
        try:
            if self._adapter.healthy():
                return w.digest(self._adapter.key_id), "ready"
        except Exception:  # noqa: BLE001 - an adapter failure must not escape or disclose details
            return None, "unhealthy"
        return None, "unhealthy"

    def attest(self, delivery: ActiveDelivery | None, capability: str, target: AuthorityTarget,
               operation_id: str, payload_digest: str) -> dict:
        self._require_active(delivery)
        issuer, signing = self._signer_state()
        env, public_key = self.policy._prepare_attestation(
            issuer, signing, (delivery.source_class, delivery.event_id), capability, target, operation_id, payload_digest,
        )
        self._require_active(delivery)
        try:
            raw = self._adapter.sign(w.signing_bytes("envelope", env))
            w.require(type(raw) is bytes and len(raw) == 64)
            signed = {"tbs": env, "signature": urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")}
            w.verify("envelope", signed, public_key)
        except Exception:  # noqa: BLE001 - do not disclose adapter failure details
            raise w.AuthorityRefusal("signer_unhealthy") from None
        self._require_active(delivery)
        return signed


def inspect_authority(policy: AuthorityPolicy, signer: AuthoritySigner | None = None,
                      session_id: str | None = None, parent_session_id: str | None = None) -> AuthorityProjection:
    """Home-wide receiving; signing belongs only to the selected runtime."""
    from ..storage_format import StorageFeature, feature_enabled, verify

    if signer is not None and (session_id is None or session_id == signer.session_id):
        projection = signer.inspect()
    elif signer is not None and parent_session_id == signer.session_id:
        parent = signer.inspect()
        signing = "policy_required" if parent.signing == "policy_required" else "not_applicable"
        projection = replace(parent, signing=signing, parent_signing=parent.signing)
    else:
        projection = policy.inspect()
    if feature_enabled(verify(policy.home).writer_epoch, StorageFeature.ROOT_AUTHORIZATION):
        return replace(projection, **policy._root_effects.view(session_id, parent_session_id))
    return projection
