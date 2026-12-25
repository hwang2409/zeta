"""Explicit local activation of the fixed operator policy source."""

from __future__ import annotations

import logging
import os
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from .._unix_permissions import (
    PrivateDir,
    UnsafeDirectory,
    open_directory,
    open_file,
    private_dir,
)
from ..storage_format import StorageFeature, feature_enabled, verify
from . import root_authorization as r
from . import wire as w
from .policy import AuthorityPolicy, AuthorityProjection

if TYPE_CHECKING:
    from .join import JoinLock

SOURCE_PATH = "$ZETA_HOME/mesh/autonomy.toml"
_SOURCE_LIMIT = 64 << 10
_SOURCE_FIELDS = "version policy_id revision defaults budgets grants require_tap revocations expires_at"


@dataclass(frozen=True, slots=True)
class PolicyActivationResult:
    policy: dict
    projection: AuthorityProjection


class _RootAdapter(Protocol):
    def sign(self, root_descriptor: dict, expected: r.RootProofExpectation) -> dict: ...


def _secure_enclave_adapter() -> _RootAdapter:
    from ._mac_secure_enclave import MacSecureEnclaveRootAdapter

    return MacSecureEnclaveRootAdapter()


def _read_source(home: Path) -> bytes:
    class UnsafeSource(ValueError):
        pass

    try:
        directory = private_dir(home, create=False)
        w.require(isinstance(directory, PrivateDir), "autonomy_source_unavailable")
        with (
            directory,
            open_directory("mesh", label="mesh", error=UnsafeSource, parent_fd=directory.fd) as mesh_fd,
            open_file(mesh_fd, "autonomy.toml", label=SOURCE_PATH, error=UnsafeSource,
                      owner_uid=os.geteuid()) as stream,
        ):
            data = stream.read(_SOURCE_LIMIT + 1)
    except (OSError, UnsafeDirectory, UnsafeSource):
        raise w.AuthorityRefusal("autonomy_source_unavailable") from None
    w.require(len(data) <= _SOURCE_LIMIT, "input_too_large")
    return data


def _source_tbs(data: bytes, now: datetime, *, minimum_revision: int = 2) -> dict:
    try:
        source = tomllib.loads(data.decode("utf-8"))
        # Validate the editable input, not the stored signed policy shape.
        source.setdefault("expires_at", None)
        w.exact(source, _SOURCE_FIELDS)
        w.integer(source["revision"], minimum_revision)
        for key in ("grants", "require_tap", "revocations"):
            w.require(type(source[key]) is list)
            for row in source[key]:
                w.require(type(row) is dict)
                for field in ("projects", "machines", "conditions", "capabilities"):
                    if field in row:
                        values = row[field]
                        w.require(type(values) is list and all(type(value) is str for value in values))
                        values.sort()
        source["grants"].sort(key=w.canonical)
        source["require_tap"].sort(key=w.canonical)
        source["revocations"].sort(key=lambda row: (row["kind"], row["id"]))
    except w.AuthorityRefusal:
        raise
    except (ValueError, KeyError, TypeError, RecursionError):
        raise w.AuthorityRefusal("invalid_schema") from None

    source["issued_at"] = w.ts(now)
    # Validate before preparation can reconcile claims. Only the real head digest is signed.
    source["previous_policy_digest"] = None if source["revision"] == 1 else w.sha(b"")
    r.validate_tbs("policy", source)
    return source


class AutonomySource:
    def __init__(self, policy: AuthorityPolicy, *, clock: Callable[[], datetime] = lambda: datetime.now(UTC),
                 adapter_factory: Callable[[], _RootAdapter] = _secure_enclave_adapter):
        self._policy = policy
        self._clock = clock
        self._adapter_factory = adapter_factory

    def activate(self, expected_state_revision: int, *, held_lock: JoinLock | None = None) -> PolicyActivationResult:
        from .join import use_or_acquire_join_lock

        data = _read_source(self._policy.home)
        now = self._clock()
        w.require(isinstance(now, datetime) and now.utcoffset() == timedelta(0), "invalid_clock")
        tbs = _source_tbs(data, now)
        with use_or_acquire_join_lock(self._policy.home, held_lock):
            preparation = self._policy.prepare_policy_activation()
            w.require(w.integer(expected_state_revision, 1) == preparation.expected_state_revision, "state_revision_conflict")
            w.require((tbs["policy_id"], tbs["revision"]) == (preparation.policy_id, preparation.policy_revision + 1),
                      "policy_chain_conflict")
            w.require(preparation.operator_root["kind"] == "secure_enclave", "unsupported_root_kind")
            tbs["previous_policy_digest"] = preparation.policy_digest
            existing_times = dict(preparation.revocation_times)
            for row in tbs["revocations"]:
                existing_time = existing_times.get((row["kind"], row["id"]))
                if existing_time is None:
                    row["effective_at"] = tbs["issued_at"]
                else:
                    w.require(row["effective_at"] == existing_time, "revocation_not_monotonic")
            r.validate_tbs("policy", tbs)
            proof = self._adapter_factory().sign(preparation.operator_root, r.expectation("policy", tbs))
            rooted = r.rooted_object("policy", w.decode(w.canonical({"tbs": tbs, "root_proof": proof})))
            cache_issuer = feature_enabled(verify(self._policy.home).writer_epoch, StorageFeature.MESH_DEVICE_ISSUER)
            if cache_issuer:
                from .issuance import (
                    MAX_POLICY_BYTES,
                    cache_policy_candidate,
                    prune_policies_to_head,
                )

                if len(w.canonical(rooted)) <= MAX_POLICY_BYTES:
                    cache_policy_candidate(self._policy.home, rooted, keep_digest=preparation.policy_digest, now=now)
            projection = self._policy.activate_policy(rooted, preparation.expected_state_revision)
            if cache_issuer:
                try:
                    prune_policies_to_head(self._policy.home, head_digest=w.object_digest("policy", tbs), now=now)
                except w.AuthorityRefusal as exc:
                    logging.getLogger(__name__).warning("mesh_issuer_prune_failed: %s", exc.code)
                except OSError:
                    logging.getLogger(__name__).warning("mesh_issuer_prune_failed")
            return PolicyActivationResult(policy=rooted, projection=projection)
