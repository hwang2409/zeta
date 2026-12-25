"""The mesh operation reservation, proof, and startup seam."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace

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
from ..core.session_publication import (
    SessionPublicationInProgressError,
    lock_stripes,
    owned_publication_attempt,
    stripe_index,
)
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
    requested = asdict(limits._counters())
    return {"total_limits": {**requested, "tokens": min(requested["tokens"], policy["budgets"]["max_tree_observed_tokens"])},
            "utc_day_limits": {**requested, "tokens": min(requested["tokens"], policy["budgets"]["max_daily_observed_tokens"])},
            "utc_day_policy": window.to_wire()}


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
        with _budget(manager, session_id)._reconciled_reservation(manager.observed_storage_epoch, fd, config,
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
    w.require(feature_enabled(transaction.epoch, StorageFeature.SESSION_TREE_BUDGET_RESIDENT_V1), "feature_disabled")
    prepared = _prepare(env, payload, preparation)
    artifact, pending = prepared[1:]
    config = _config(artifact, active)
    session_id = artifact.identity.session_id
    binding.update(session_operation_digest=artifact.identity.operation_digest,
                   preparation_digest=preparation_digest(pending, session_id, config))
    manager = policy._sessions
    with _publication(manager, session_id) as attempt, pin_directory(manager, session_id) as fd:
        w.require(session_id not in state.index.destinations,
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


class EffectMismatch(w.AuthorityRefusal):
    def __init__(self, row, reason, artifact=None, budget=None):
        super().__init__("invalid_session_reservation")
        self.identity = {"operation_key_digest": s.operation_key(row).removeprefix("sha256:"),
                         "session_operation_digest": row["session_operation_digest"], "reason": reason,
                         "artifact_digest": artifact, "budget_config_digest": budget}


@contextmanager
def _effect_evidence(manager, row, active, publication):
    session_id = row["session_operation_digest"][:32]
    pending = row["state"] == "pending"
    artifact_digest = budget_digest = None

    def mismatch(reason):
        return EffectMismatch(row, reason, artifact_digest, budget_digest)

    # Only evidence-reading errors enter the mismatch set, not errors applying
    # the already-proved outcome (for example an interrupted atomic replace).
    from ..core.session import read_session_metadata

    with ExitStack() as stack:
        try:
            attempt = stack.enter_context(publication(manager, session_id))
            fd = stack.enter_context(pin_directory(manager, session_id))
            prepared = False
            generation = None
            if fd is None:
                if not pending:
                    raise mismatch("effect_ambiguous")
            else:
                generation, artifact = read_operation(session_id, fd)
                if artifact is None:
                    if not pending or {"meta.json", "session_tree_budget.json"}.intersection(os.listdir(fd)):
                        raise mismatch("effect_ambiguous")
                else:
                    artifact_digest = generation.artifact[2]
                    raw = replace(artifact, state="pending").encode()
                    if hashlib.sha256(artifact.encode()).hexdigest() != artifact_digest:
                        raise mismatch("artifact_mismatch")
                    if pending and artifact.state != "pending":
                        raise mismatch("completed_before_acceptance")
                    if artifact.identity.operation_digest != row["session_operation_digest"]:
                        raise mismatch("artifact_mismatch")
                    if pending:
                        expected = _config(artifact, active)
                        if preparation_digest(raw, session_id, expected) != row["preparation_digest"]:
                            raise mismatch("artifact_mismatch")
                    config, effective = stack.enter_context(_budget(manager, session_id)._reconciled_evidence(
                        manager.observed_storage_epoch, fd))
                    if config is not None:
                        budget_digest = hashlib.sha256(w.canonical(config)).hexdigest()
                        if preparation_digest(raw, session_id, config) != row["preparation_digest"]:
                            raise mismatch("budget_mismatch")
                        if pending and effective:
                            raise mismatch("effect_ambiguous")
                        metadata = read_session_metadata(manager.sessions_dir, session_id, directory_fd=fd)
                        if (metadata.session_id, metadata.provider, metadata.model, metadata.cwd) != (
                            session_id, artifact.settings.provider, artifact.settings.model, artifact.settings.cwd,
                        ):
                            raise mismatch("effect_ambiguous")
                        prepared = True
                    elif not pending:
                        raise mismatch("budget_mismatch")
                    prove(manager, session_id, fd, generation)
        except (EffectMismatch, SessionPublicationInProgressError):
            raise
        except (OSError, SessionError, BudgetError, ValueError, RecursionError) as exc:
            raise mismatch("effect_unreadable") from exc
        yield attempt, fd, generation, prepared


@contextmanager
def read_only_publication(manager, session_id):
    # Authority excludes epoch-24 publishers. Borrow an existing stripe, but
    # never create one just to diagnose an absent or invalid claim.
    with ExitStack() as stack:
        try:
            lock_stripes(manager.home, (stripe_index(session_id),), stack, create=False)
        except BlockingIOError as exc:
            raise SessionPublicationInProgressError("session is changing; retry") from exc
        yield None


def prove_effects(manager, rows, active):
    failures = []
    for row in rows:
        try:
            with _effect_evidence(manager, row, active, read_only_publication):
                pass
        except EffectMismatch as exc:
            failures.append(exc.identity)
    return failures


def reconcile(manager, transaction, state, row, now, active):
    session_id = row["session_operation_digest"][:32]
    with _effect_evidence(manager, row, active, _publication) as (attempt, fd, generation, prepared):
        if fd is not None and not prepared:
            manager._delete_generation(session_id, attempt, expected=os.fstat(fd), artifact=(generation.artifact,))
        _terminalize(state, row, now, _effect(session_id) if prepared else None)
        transaction.commit(state, w.ts(now))


@contextmanager
def operation_guard(manager, *, nonblocking=False):
    """Epoch-24 ordinary/resume guard; older homes never open mesh state."""
    if not feature_enabled(manager.observed_storage_epoch, StorageFeature.MESH_AUTHORITY):
        yield None
        return
    with s.locked(manager.home, manager.observed_storage_epoch, nonblocking=nonblocking) as transaction:
        yield transaction.read()


def reserved(state, session_id):
    return state.index.destinations.get(session_id) if state is not None else None


def for_open(state, session_id, artifact):
    row = reserved(state, session_id)
    if row is not None and (row["state"] != "accepted" or artifact is None
                            or row["session_operation_digest"] != artifact.identity.operation_digest):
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
