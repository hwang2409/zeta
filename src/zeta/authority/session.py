"""The epoch-22 operation reservation, proof, and startup seam."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace

from ..core.session_files import SessionError
from ..core.session_operation import (
    OperationArtifact,
    OperationIdentity,
    read_operation,
)
from ..core.session_operation.transaction import (
    PreparedInitialSession,
    pin_directory,
    prove,
)
from ..core.session_publication import owned_publication_attempt
from ..core.session_tree_budget import (
    BudgetError,
    BudgetLimits,
    BudgetWindowPolicy,
    SessionTreeBudget,
)
from ..storage_format import StorageFeature, feature_enabled
from . import store as s
from . import wire as w
from .policy import _claim, _result, _terminalize


@dataclass(frozen=True, slots=True)
class SessionPreparation:
    """Resolve local settings from the exact signed existing new-session params."""

    resolve: Callable[[dict], PreparedInitialSession]


class OperationReserved(SessionError):
    """Typed refusal: a mesh claim already owns the operation identity."""

    code = "operation_reserved"


def preparation_digest(pending: bytes, root: str, config: dict) -> str:
    proof = w.canonical({"version": 1, "ledger_version": 3, "root_session_id": root, "config": config})
    return hashlib.sha256(b"zeta.mesh.session-preparation.v1\0" + len(pending).to_bytes(8, "big")
                          + pending + len(proof).to_bytes(8, "big") + proof).hexdigest()


def _config(artifact: OperationArtifact, policy: dict) -> dict:
    limits, window = artifact.settings.session_tree_budget, artifact.settings.session_tree_budget_window
    w.require(limits is not None and window is not None and artifact.identity.version == 2, "invalid_session_budget")
    return SessionTreeBudget._dual_config(limits, window, total_tokens=policy["budgets"]["max_tree_observed_tokens"],
                                          daily_tokens=policy["budgets"]["max_daily_observed_tokens"])


def _prepare(env, payload, preparation):
    w.require(preparation is not None, "session_preparation_required")
    params = w.decode(payload)
    try:
        limits = BudgetLimits.from_mapping(params["session_tree_budget"])
        window = BudgetWindowPolicy.from_mapping(params["session_tree_budget_window"])
        identity = OperationIdentity.from_wire(env["operation_id"], params)
    except (ValueError, KeyError, BudgetError):
        raise w.AuthorityRefusal("invalid_session_budget") from None
    creation = preparation.resolve(params)
    w.require((creation.settings.session_tree_budget, creation.settings.session_tree_budget_window) == (limits, window)
              and creation.project_id == env["target"]["project_id"], "invalid_session_preparation")
    artifact = OperationArtifact(identity, creation.settings, "pending")
    pending = artifact.encode()
    replace(artifact, state="complete").encode()
    from ..core.session_operation import _decode_operation

    _decode_operation(pending)
    return creation, artifact, pending


def _budget(manager, session_id):
    # Proof/initialization cannot create attempt markers. The actual worker
    # incarnation is supplied by the normal runtime budget owner when it opens.
    return SessionTreeBudget(manager.home, session_id, "0" * 32)


def _effect(session_id):
    return {"kind": "admission", "id": session_id}


def _publication(manager, session_id):
    w.require(manager is not None, "session_manager_required")
    return owned_publication_attempt(manager.home, manager._storage_lease, session_id)


def _invalid():
    s.security_event()
    raise w.AuthorityRefusal("invalid_session_reservation")


@contextmanager
def _ledger_proof(manager, session_id, fd, artifact, row, config=None, *, create=False):
    pending = row["state"] == "pending"
    if pending and artifact.state != "pending":
        _invalid()
    if artifact.identity.operation_digest != row["session_operation_digest"]:
        _invalid()
    raw = replace(artifact, state="pending").encode()
    if config is not None and preparation_digest(raw, session_id, config) != row["preparation_digest"]:
        _invalid()
    try:
        with _budget(manager, session_id)._dual_reservation(manager.observed_storage_epoch, fd, config,
                                                           create=create, pending=pending) as existing:
            if existing is not None and preparation_digest(raw, session_id, existing) != row["preparation_digest"]:
                _invalid()
            if not pending and (existing is None or row["effect"] != _effect(session_id)):
                _invalid()
            yield existing
    except BudgetError:
        _invalid()


def _publish(manager, attempt, creation, artifact, pending, before_reference_publication):
    settings = artifact.settings
    return manager.create(provider=settings.provider, model=settings.model, cwd=settings.cwd,
                          project_id=creation.project_id, auto_project=False,
                          tool_allow=creation.tool_allow, tool_deny=creation.tool_deny,
                          tool_allow_layers=creation.tool_allow_layers, compaction_budget=creation.compaction_budget,
                          budget_pinned=creation.budget_pinned, _session_id=artifact.identity.session_id,
                          _publication_attempt=attempt, _pending_operation=pending,
                          _before_reference_publication=before_reference_publication)


def _provision(policy, transaction, state, row, attempt, prepared, config):
    manager = policy._sessions
    creation, wanted, pending = prepared
    session_id = wanted.identity.session_id

    def reserve(opened):
        fd = opened.store.directory_fd
        generation, found = read_operation(session_id, fd)
        if found != wanted:
            _invalid()
        with _ledger_proof(manager, session_id, fd, found, row, config, create=True):
            prove(manager, session_id, fd, generation)
            now = policy._now()
            w.require(now < w.timestamp(row["attempt_deadline"]), "claim_expired")
            _terminalize(state, row, now, _effect(session_id))
            transaction.commit(state, w.ts(now))

    with pin_directory(manager, session_id) as fd:
        if fd is not None:
            generation, found = read_operation(session_id, fd)
            if found != wanted:
                _invalid()
            metadata = manager._read(session_id, directory_fd=fd)
            if (metadata.session_id, metadata.project_id, metadata.provider, metadata.model, metadata.cwd) != (
                session_id, creation.project_id, wanted.settings.provider, wanted.settings.model, wanted.settings.cwd,
            ):
                _invalid()
            with _ledger_proof(manager, session_id, fd, found, row, config, create=True):
                prove(manager, session_id, fd, generation)
                now = policy._now()
                w.require(now < w.timestamp(row["attempt_deadline"]), "claim_expired")
                _terminalize(state, row, now, _effect(session_id))
                transaction.commit(state, w.ts(now))
        else:
            opened = _publish(manager, attempt, creation, wanted, pending, reserve)
            opened.store.close()
    _finalize_accepted(manager, attempt, row)


def claim(policy, transaction, state, env, payload, preparation, binding, decision, now, active):
    prepared = _prepare(env, payload, preparation)
    artifact, pending = prepared[1:]
    config = _config(artifact, active)
    session_id = artifact.identity.session_id
    binding.update(session_operation_digest=artifact.identity.operation_digest,
                   preparation_digest=preparation_digest(pending, session_id, config))
    manager = policy._sessions
    with _publication(manager, session_id) as attempt, pin_directory(manager, session_id) as fd:
        w.require(not any(other["session_operation_digest"] == artifact.identity.operation_digest for other in state["replay"]),
                  "operation_reserved")
        # The ordinary winner may have completed while claim creation waited.
        w.require(fd is None, "operation_reserved")
        row = _claim(state, env, binding, now, decision)
        transaction.commit(state, w.ts(now))
        if row["state"] == "pending":
            _provision(policy, transaction, state, row, attempt, prepared, config)
        return _result(state, row)


def retry(policy, transaction, state, row, env, payload, preparation, now):
    if row["state"] == "denied":
        identity = OperationIdentity.from_wire(env["operation_id"], w.decode(payload))
        w.require(identity.operation_digest == row["session_operation_digest"], "operation_conflict")
        return _result(state, row)
    # The caller must present the same params and resolve the same pending bytes.
    prepared = _prepare(env, payload, preparation)
    artifact, pending = prepared[1:]
    root = artifact.identity.session_id
    manager = policy._sessions
    if row["state"] == "pending" and now >= w.timestamp(row["attempt_deadline"]):
        raise w.AuthorityRefusal("claim_expired")
    with _publication(manager, root) as attempt, pin_directory(manager, root) as fd:
        if row["state"] == "accepted":
            if fd is None:
                _invalid()
            generation, found = read_operation(root, fd)
            if found is None:
                _invalid()
            with _ledger_proof(manager, root, fd, found, row) as config:
                w.require(preparation_digest(pending, root, config) == row["preparation_digest"], "operation_conflict")
                prove(manager, root, fd, generation)
            _finalize_accepted(manager, attempt, row)
        elif row["state"] == "pending":
            config = _config(artifact, policy._active(state))
            w.require(preparation_digest(pending, root, config) == row["preparation_digest"], "operation_conflict")
            _provision(policy, transaction, state, row, attempt, prepared, config)
    return _result(state, row)


def reconcile(manager, transaction, state, row, now, active):
    session_id = row["session_operation_digest"][:32]
    with _publication(manager, session_id) as attempt, pin_directory(manager, session_id) as fd:
        accepted = None
        if fd is not None:
            generation, artifact = read_operation(session_id, fd)
            if artifact is None:
                # Metadata without a binding cannot be privately published prep.
                if "meta.json" in os.listdir(fd) or "session_tree_budget.json" in os.listdir(fd):
                    _invalid()
                manager._delete_generation(session_id, attempt, expected=os.fstat(fd))
            else:
                config = _config(artifact, active)
                with _ledger_proof(manager, session_id, fd, artifact, row, config) as existing:
                    prove(manager, session_id, fd, generation)
                    if existing is not None:
                        manager._read(session_id, directory_fd=fd)
                        accepted = _effect(session_id)
                    else:
                        manager._delete_generation(session_id, attempt, expected=os.fstat(fd))
                    _terminalize(state, row, now, accepted)
                    transaction.commit(state, w.ts(now))
                    return
        _terminalize(state, row, now, None)
        transaction.commit(state, w.ts(now))


@contextmanager
def operation_guard(manager, *, nonblocking=False):
    """Epoch-22 ordinary/resume guard; older homes never open mesh state."""
    if not feature_enabled(manager.observed_storage_epoch, StorageFeature.MESH_AUTHORITY):
        yield None
        return
    with s.locked(manager.home, manager.observed_storage_epoch, nonblocking=nonblocking) as transaction:
        yield transaction.read()


def find(state, operation_digest):
    return next((row for row in state["replay"] if row["session_operation_digest"] == operation_digest), None) if state else None


def for_open(state, artifact):
    if artifact is None:
        return None
    row = find(state, artifact.identity.operation_digest)
    if row is not None and row["state"] != "accepted":
        raise OperationReserved("operation_reserved")
    return row


@contextmanager
def finalization_proof(manager, session_id, fd, artifact, row):
    if feature_enabled(manager.observed_storage_epoch, StorageFeature.MESH_AUTHORITY):
        s.require_lock()
    if row is None:
        yield
    else:
        w.require(row["state"] == "accepted", "operation_reserved")
        with _ledger_proof(manager, session_id, fd, artifact, row):
            yield


def resume_accepted(manager, row):
    with _publication(manager, row["session_operation_digest"][:32]) as attempt:
        _finalize_accepted(manager, attempt, row)


def _finalize_accepted(manager, attempt, row):
    session_id = row["session_operation_digest"][:32]
    with pin_directory(manager, session_id) as fd:
        if fd is None:
            _invalid()
        generation, artifact = read_operation(session_id, fd)
        if artifact is None:
            _invalid()
        if artifact.state == "complete":
            with finalization_proof(manager, session_id, fd, artifact, row):
                os.fsync(fd)
                prove(manager, session_id, fd, generation)
        else:
            opened, _ = manager._open_published(session_id, fd, attempt.reference(manager.home, session_id), generation,
                                                  mesh_row=row)
            opened.store.close()
