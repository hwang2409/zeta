"""RAM-only, one-shot listener authentication for enrolled controllers."""

from __future__ import annotations

import asyncio
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from ..authority import controller_policy
from ..authority import wire as w
from .protocol import ErrorDescriptor, FeatureDescriptor, closed_error

FEATURES = frozenset({FeatureDescriptor.SERVE_CONTROLLER_AUTH_V1, FeatureDescriptor.MESH_AUTHORITY_V1})
_TTL = 60
_CAPACITY = 32


@dataclass(frozen=True, slots=True)
class ConnectionPrincipal:
    connection_class: Literal["trusted_controller"]
    name: str
    generation: int
    key_id: str
    permission: Literal["mesh.root_authorization"]

    @classmethod
    def from_row(cls, row: dict) -> ConnectionPrincipal:
        return cls("trusted_controller", row["name"], row["generation"], row["key_id"], controller_policy.PERMISSION)


@dataclass(frozen=True, slots=True, repr=False)
class _Attempt:
    auth_id: str
    signed: bytes
    public_key: bytes
    principal: ConnectionPrincipal
    deadline: float
    timeout: asyncio.TimerHandle


class ControllerAuthentication:
    """Connection registry's auth state. Only proof of possession installs a principal."""

    def __init__(self, loop, run_blocking):
        self._loop = loop
        self._run_blocking = run_blocking
        self._policy = None
        self._attempts = {}
        self._principals = {}

    def _owner(self, home):
        if self._policy is None:
            self._policy = controller_policy.ControllerPolicy(home)
        return self._policy

    async def available(self, home) -> bool:
        try:
            return await self._run_blocking(self._owner(home).enabled) is not None
        except controller_policy.PolicyUnavailable:
            return False

    def _take(self, connection) -> _Attempt | None:
        if (attempt := self._attempts.pop(connection, None)) is not None:
            attempt.timeout.cancel()
        return attempt

    def forget(self, connection) -> None:
        self._take(connection)
        self._principals.pop(connection, None)

    @staticmethod
    def _active(state) -> bool:
        return state.role == "controller" and not state.lost and FEATURES <= state.features

    async def begin(self, state, params):
        error = ErrorDescriptor.TRUSTED_CONTROLLER_AUTH_FAILED
        connection = state.connection
        try:
            w.require(self._active(state) and connection not in self._principals)
            w.exact(params, "name")
            name = controller_policy.name(params["name"])
            row = await self._run_blocking(lambda: self._owner(connection.server.home).enabled(name))
            w.require(row is not None and self._active(state))
            now = self._loop.time()
            for other, attempt in tuple(self._attempts.items()):
                if attempt.deadline <= now:
                    self._take(other)
            self._take(connection)
            w.require(len(self._attempts) < _CAPACITY)
            public = {"auth_id": secrets.token_urlsafe(32), "challenge": secrets.token_urlsafe(32),
                      "instance_id": connection.server.instance_id, "connection_id": state.auth_connection_id,
                      "generation": row["generation"], "expires_at": w.ts(datetime.now(UTC) + timedelta(seconds=_TTL))}
            signed = {key: public[key] for key in ("auth_id", "challenge", "instance_id", "connection_id")}
            signed.update(credential_name=name, credential_generation=row["generation"],
                          protocol_version=state.protocol_version, features=sorted(state.features))
            deadline = now + _TTL
            timeout = self._loop.call_at(deadline, self._take, connection)
            self._attempts[connection] = _Attempt(
                public["auth_id"], b"zeta.serve.trusted-controller.v1\0" + w.canonical(signed),
                w.binary(row["public_key"], 32), ConnectionPrincipal.from_row(row), deadline, timeout,
            )
            return public
        except controller_policy.PolicyUnavailable:
            error = ErrorDescriptor.TRUSTED_CONTROLLER_UNAVAILABLE
        except w.AuthorityRefusal:
            pass
        raise closed_error(error)

    async def complete(self, state, params):
        error = ErrorDescriptor.TRUSTED_CONTROLLER_AUTH_FAILED
        connection = state.connection
        attempt = self._take(connection)
        try:
            w.require(self._active(state) and attempt is not None and self._loop.time() < attempt.deadline)
            w.exact(params, "auth_id signature")
            w.require(params["auth_id"] == attempt.auth_id)
            signature = w.binary(params["signature"], 64)
            read = self._owner(connection.server.home).enabled

            def verify():
                Ed25519PublicKey.from_public_bytes(attempt.public_key).verify(signature, attempt.signed)
                return read(attempt.principal.name)

            row = await self._run_blocking(verify)
            w.require(row is not None and self._active(state) and self._loop.time() < attempt.deadline
                      and ConnectionPrincipal.from_row(row) == attempt.principal
                      and connection not in self._principals)
            self._principals[connection] = attempt.principal
            return {"authenticated": True, "class": "trusted_controller", "name": attempt.principal.name,
                    "generation": attempt.principal.generation}
        except controller_policy.PolicyUnavailable:
            error = ErrorDescriptor.TRUSTED_CONTROLLER_UNAVAILABLE
        except (w.AuthorityRefusal, InvalidSignature, ValueError):
            pass
        raise closed_error(error)

    async def require(self, state) -> None:
        connection = state.connection
        principal = self._principals.get(connection)
        if self._active(state) and principal is not None:
            try:
                row = await self._run_blocking(lambda: self._owner(connection.server.home).enabled(principal.name))
            except controller_policy.PolicyUnavailable:
                row = None
            if (row is not None and ConnectionPrincipal.from_row(row) == principal and self._active(state)
                    and self._principals.get(connection) is principal):
                return
            self.forget(connection)
        raise closed_error(ErrorDescriptor.TRUSTED_CONTROLLER_REQUIRED)
