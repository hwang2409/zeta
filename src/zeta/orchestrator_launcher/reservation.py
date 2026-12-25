"""Durable spawn identity and start barrier behind the launcher owner lock."""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import asdict, replace

from ..authority import store, wire
from ..core.child_spawn_operation import (
    RepositoryIdentity,
    WorktreeReservation,
    WorktreeTarget,
)
from ..core.session_execution import (
    OwnerSurface,
    SessionExecutionLease,
    execution_owner_state,
)
from ..core.session_files import session_directory
from ..core.session_operation import OperationIdentity
from ..project_inbox_provenance import inbox_payload
from . import storage
from .adapter import ProcessProof, StartTicket, TmuxProcessProof, live_birth
from .custody import ControlOwner, validate_dispatch
from .initial_work import derive, find_unique, initial_work_id, validate_committed
from .policy import NodeConfig, Tmux
from .request import Control, Spawn, launcher_id
from .state import (
    Failure,
    Lifecycle,
    Publication,
    ReceiptJoin,
    Refusal,
    State,
    TransitionRefused,
    derive_relay_address,
)

_MAX_NONTERMINAL = 32
_PROCESS_SLOTS = {State.STARTING, State.PROCESS_READY, State.READY, State.STOPPING}
_TERMINAL = {State.STOPPED, State.FAILED, State.CRASHED, State.UNAVAILABLE, State.RETIRING}


def _hex(value, size=64):
    return wire.pattern(value, rf"[a-f0-9]{{{size}}}")


def _identity(request, join, config, slug, node_session):
    selection = config.select(request)
    session = OperationIdentity.from_wire(request.operation_id, {})
    wire.require(session.session_id != node_session, "session_conflict")
    return {
        "request_digest": request.identity.request_digest,
        "join": asdict(join),
        "project_id": request.project_id,
        "launcher_id": request.launcher_id,
        "profile_id": request.profile_id,
        "adapter": "tmux" if isinstance(selection.adapter, Tmux) else "headless",
        "config_digest": config.digest,
        "node_session_id": node_session,
        "session_operation_digest": session.operation_digest,
        "session_id": session.session_id,
        "relay_address": derive_relay_address(slug, request.project_id, session),
    }


def _lifecycle(row):
    raw = wire.exact(row["lifecycle"], "state revision generation publication was_ready failure")
    state = State(raw["state"])
    revision = wire.integer(raw["revision"], 1)
    generation = wire.integer(raw["generation"])
    wire.require(generation < revision and type(raw["was_ready"]) is bool, "state_unavailable")
    return Lifecycle(state, revision, generation, Publication(raw["publication"]), raw["was_ready"],
                     None if raw["failure"] is None else Failure(raw["failure"]))


def _process(row, lifecycle):
    raw = row["process"]
    if raw is None:
        wire.require(lifecycle.state not in {State.PROCESS_READY, State.READY, State.STOPPING}, "state_unavailable")
        return None
    tmux = row["adapter"] == "tmux"
    data = wire.exact(raw, "pid birth_token execution_epoch generation" + (" window_id" if tmux else ""))
    wire.integer(data["pid"], 1)
    wire.pattern(data["birth_token"], r"[0-9]{1,20}(?::[0-9]{1,20}){0,3}")
    _hex(data["execution_epoch"], 32)
    wire.require(wire.integer(data["generation"], 1) == lifecycle.generation, "state_unavailable")
    if tmux:
        wire.pattern(data["window_id"], r"@[0-9]{1,20}")
    return (TmuxProcessProof if tmux else ProcessProof)(**data)


def _publication(row, lifecycle, operation_digest):
    initial = row["initial_work"]
    if lifecycle.publication in {Publication.NONE, Publication.NOT_PUBLISHED}:
        wire.require(initial is None, "state_unavailable")
        return
    committed = lifecycle.publication == Publication.COMMITTED
    wire.exact(initial, "id to_project to_session payload_digest" + (" witness_digest" if committed else ""))
    wire.require((initial["id"], initial["to_project"], initial["to_session"]) == (
        initial_work_id(operation_digest, row["session_id"]), row["project_id"], row["session_id"],
    ), "effect_conflict")
    wire.digest(initial["payload_digest"])
    if committed:
        wire.digest(initial["witness_digest"])


def _workspace(value):
    wire.exact(value, "repository worktree")
    return WorktreeTarget(RepositoryIdentity.from_mapping(value["repository"]),
                          WorktreeReservation.from_mapping(value["worktree"]))


def _checked(row, operation_digest):
    keys = ("request_digest join project_id launcher_id profile_id adapter config_digest node_session_id "
            "session_operation_digest session_id relay_address lifecycle process initial_work")
    wire.exact(row, keys + (" worktree" if "worktree" in row else ""))
    if "worktree" in row:
        _workspace(row["worktree"])
    _hex(row["request_digest"])
    join = ReceiptJoin(**wire.exact(row["join"], "receipt_id operation_key_digest payload_digest effect_digest "
                                                "carrier_id body_digest"))
    wire.require(join.receipt_id == "sha256:" + join.operation_key_digest, "state_unavailable")
    launcher_id(row["launcher_id"])
    launcher_id(row["profile_id"])
    wire.enum(row["adapter"], {"headless", "tmux"})
    wire.digest(row["config_digest"])
    _hex(row["node_session_id"], 32)
    session = OperationIdentity(_hex(row["session_operation_digest"]), row["request_digest"])
    wire.require(row["session_id"] == session.session_id and row["session_id"] != row["node_session_id"],
                 "state_unavailable")
    address = row["relay_address"]
    wire.require(type(address) is str and address == derive_relay_address(address.split("/", 1)[0],
                                                                          row["project_id"], session),
                 "state_unavailable")
    lifecycle = _lifecycle(row)
    _process(row, lifecycle)
    _publication(row, lifecycle, operation_digest)
    return lifecycle


class SpawnReservation:
    """Serialize exact retries and lifecycle revisions without holding locks across work."""

    def __init__(self, home, device: str, operation_digest: str):
        self.home = home
        self.device = device
        self.operation_digest = _hex(operation_digest)

    @classmethod
    def reserve(cls, home, config: NodeConfig, request: Spawn, join: ReceiptJoin, *, slug: str, node_session: str):
        """The caller proves accepted control custody before presenting its join."""
        owner = cls(home, config.device_id, request.identity.operation_digest)
        identity = _identity(request, join, config, slug, node_session)
        with storage.locked(home, owner.device, create=True) as (publish, active, retired):
            records = active["records"]
            for entry in retired["entries"].values():
                wire.require(type(entry) is dict, "state_unavailable")
                if entry.get("launcher_operation_digest") == owner.operation_digest:
                    raise TransitionRefused(Refusal.SPAWN_RETIRED)
            if owner.operation_digest in records:
                current = records[owner.operation_digest]
                _checked(current, owner.operation_digest)
                if current["config_digest"] != identity["config_digest"]:
                    raise wire.AuthorityRefusal("configuration_changed")
                if any(current[key] != value for key, value in identity.items()):
                    raise TransitionRefused(Refusal.OPERATION_CONFLICT)
                return owner
            wire.require(len(records) < storage.MAX_RECORDS, "authority_capacity")
            count = 0
            for key, row in records.items():
                count += _checked(row, key).state not in _TERMINAL
                wire.require(row["relay_address"] != identity["relay_address"]
                             and row["join"] != identity["join"], "operation_conflict")
            wire.require(count < _MAX_NONTERMINAL, "authority_capacity")
            row = {**identity, "process": None, "initial_work": None,
                   "lifecycle": asdict(Lifecycle.reserve(initial_work=request.initial_work is not None))}
            _checked(row, owner.operation_digest)
            records[owner.operation_digest] = row
            publish(storage.ACTIVE, active)
        return owner

    def snapshot(self, *, expected_home_fd=None):
        with storage.locked(self.home, self.device, expected_home_fd=expected_home_fd) as (_, active, _):
            row = active["records"].get(self.operation_digest)
            wire.require(row is not None, "effect_missing")
            _checked(row, self.operation_digest)
            return row

    def reserve_workspace(self, target: WorktreeTarget):
        """Persist the resolved base before git can create a checkout."""
        with storage.locked(self.home, self.device, create=True) as (publish, active, _):
            row = active["records"].get(self.operation_digest)
            wire.require(row is not None, "effect_missing")
            life = _checked(row, self.operation_digest)
            if "worktree" in row:
                return _workspace(row["worktree"])
            wire.require(life.state == State.RESERVED, "operation_busy")
            row["worktree"] = {"repository": target.repository.to_dict(), "worktree": target.worktree.to_dict()}
            self._save(publish, active, row)
            return target

    def _transition(self, revision, transition, *, process=None, max_active=None, expected_home_fd=None, control=None):
        with storage.locked(self.home, self.device, create=True, expected_home_fd=expected_home_fd) as (
            publish, active, _,
        ):
            row = active["records"].get(self.operation_digest)
            wire.require(row is not None, "effect_missing")
            prior = _checked(row, self.operation_digest)
            prior._cas(revision)
            life = transition(prior)
            if life.generation != prior.generation:
                wire.require(type(max_active) is int and 1 <= max_active <= 32, "launcher_unavailable")
                slots = sum(_checked(other, key).state in _PROCESS_SLOTS
                            for key, other in active["records"].items())
                wire.require(slots < max_active, "launcher_unavailable")
                row["process"] = None
            if process is not None:
                wire.require(row["process"] is None and prior.state == State.STARTING, "effect_conflict")
                row["process"] = asdict(process)
            row["lifecycle"] = asdict(life)
            if control is not None:
                request, receipt_id = control
                key = request.identity.operation_digest
                wire.require(key not in active["controls"], "operation_conflict")
                wire.require(len(active["controls"]) < storage.MAX_CONTROLS, "authority_capacity")
                active["controls"][key] = self._control_identity(request, receipt_id, life.generation)
            self._save(publish, active, row)
            return life

    def _save(self, publish, active, row):
        _checked(row, self.operation_digest)
        active["latest_status"].pop(self.operation_digest, None)
        publish(storage.ACTIVE, active)

    def advance(self, revision, state, *, failure=None, max_active=None):
        """Commit a local observation against the revision that requested it."""
        return self._transition(revision, lambda life: life.advance(revision, state, failure=failure),
                                max_active=max_active)

    def _process_and_lease_absent(self, row):
        life = _lifecycle(row)
        proof = _process(row, life)
        with session_directory(self.home / "sessions", row["session_id"], lifetime=True) as (_, fd):
            return execution_owner_state(fd) is None and (
                proof is None or live_birth(proof.pid) != proof.birth_token
            )

    def observe_exit(self):
        """Classify only a proved generation after both process and lease are gone."""
        row = self.snapshot()
        life = _lifecycle(row)
        if row["process"] is None or life.state not in {State.STARTING, State.PROCESS_READY, State.READY}:
            return life
        if not self._process_and_lease_absent(row):
            return life
        if life.state == State.STARTING:
            return self.advance(life.revision, State.FAILED, failure=Failure.PROCESS_START_FAILED)
        return self.advance(life.revision, State.CRASHED, failure=Failure.PROCESS_EXITED)

    def retire(self, revision, *, inbox):
        """Compact a stopped launch without deleting its session, worktree or publication."""
        from ..authority import AuthorityPolicy

        with AuthorityPolicy(self.home)._transaction() as transaction, storage.locked(
            self.home, self.device, create=True, expected_home_fd=transaction.fd,
        ) as (publish, active, retired):
            row = active["records"].get(self.operation_digest)
            existing = retired["entries"].get(self.operation_digest)
            if row is None and existing is not None:
                return
            wire.require(row is not None, "effect_missing")
            life = _checked(row, self.operation_digest)
            life._cas(revision)
            absent = self._process_and_lease_absent(row)
            owner = ControlOwner(transaction)
            with owner.locked() as (_, controls):
                control = self._control(transaction, owner, controls, row)
                wire.require(control["custody"] != "dispatch_pending", "operation_busy")
                work_absent = False
                if life.publication == Publication.NOT_PUBLISHED:
                    mid = initial_work_id(self.operation_digest, row["session_id"])
                    try:
                        with (
                            inbox._lock(row["project_id"], exclusive=True) as fd,
                            inbox._directory_handles(fd, create=False) as dirs,
                        ):
                            work_absent = find_unique(inbox, dirs, mid) is None
                    except FileNotFoundError:
                        work_absent = True
                _, kind = life.retire(revision, process_and_lease_absent=absent, initial_work_absent=work_absent)
                tombstone = {key: row[key] for key in (
                    "request_digest", "join", "project_id", "node_session_id", "session_id", "initial_work",
                )}
                tombstone["launcher_operation_digest"] = self.operation_digest
                if kind == "published_committed":
                    wire.require(validate_committed(control) == row["initial_work"]["witness_digest"], "effect_conflict")
                wire.require(existing in (None, tombstone), "effect_conflict")
                if existing is None:
                    wire.require(len(retired["entries"]) < storage.MAX_TOMBSTONES, "authority_capacity")
                    retired["entries"][self.operation_digest] = tombstone
                    publish(storage.TOMBSTONES, retired)
                del active["records"][self.operation_digest]
                active["latest_status"].pop(self.operation_digest, None)
                publish(storage.ACTIVE, active)

    def reserve_restart(self, authority, receipt_id, config: NodeConfig):
        """Prove the accepted restart request before reserving the next generation."""
        row = self.snapshot()
        life = _lifecycle(row)
        absent = life.state in {State.STOPPED, State.CRASHED} and self._process_and_lease_absent(row)
        with authority._transaction() as transaction:
            wire.require(self.snapshot(expected_home_fd=transaction.fd) == row, "effect_conflict")
            wire.require(config.device_id == self.device and row["config_digest"] == config.digest,
                         "configuration_changed")
            request = self._pending_control(transaction, row, receipt_id, "restart", authority._now())
            life._cas(request.expected_revision)
            return self._transition(request.expected_revision, lambda prior: prior.begin_control(
                request, old_process_and_lease_absent=absent,
            ), max_active=config.max_active_launches, expected_home_fd=transaction.fd, control=(request, receipt_id))

    def _control_identity(self, request, receipt_id, generation):
        return {"spawn_operation_digest": self.operation_digest, "request_digest": request.identity.request_digest,
                "action": request.action, "receipt_id": receipt_id, "generation": generation}

    def control_progress(self, request, receipt_id):
        with storage.locked(self.home, self.device) as (_, active, _):
            life = _checked(active["records"][self.operation_digest], self.operation_digest)
            progress = active["controls"].get(request.identity.operation_digest)
            if progress is None:
                return None
            wire.require(progress == self._control_identity(request, receipt_id, life.generation), "operation_conflict")
            return life

    def _pending_control(self, transaction, row, receipt_id, action, now):
        owner = ControlOwner(transaction)
        with owner.locked() as (_, controls):
            self._control(transaction, owner, controls, row)
            control = controls.get(receipt_id)
            wire.require(control is not None and control["action"] == action
                         and control["custody"] == "dispatch_pending"
                         and control["target"] == {"device_id": self.device, "project_id": row["project_id"],
                                                   "session_id": row["node_session_id"], "attention_id": None},
                         "effect_conflict")
            wire.require(now < wire.timestamp(control["dispatch"]["expires_at"]), "expired")
            request = validate_dispatch(control["dispatch"]).request
            wire.require(isinstance(request, Control) and request.spawn_operation_digest == self.operation_digest,
                         "effect_conflict")
        return request

    def accept_resident_stop(self, receipt_id, *, epoch, generation, now):
        """The resident commits only its own exact, authorized stop generation."""
        from ..authority import AuthorityPolicy

        with AuthorityPolicy(self.home)._transaction() as transaction:
            row = self.snapshot(expected_home_fd=transaction.fd)
            life = _lifecycle(row)
            proof = _process(row, life)
            wire.require(life.state == State.READY and proof is not None and (
                proof.pid, proof.birth_token, proof.execution_epoch, proof.generation,
            ) == (os.getpid(), live_birth(os.getpid()), epoch, generation), "effect_conflict")
            request = self._pending_control(transaction, row, receipt_id, "stop", now)
            self._transition(request.expected_revision, lambda prior: prior.begin_control(request, quiescent=True),
                             expected_home_fd=transaction.fd, control=(request, receipt_id))

    def stop_resident(self, receipt_id):
        """Send a bounded cooperative request, never a signal to a PID."""
        from .process_control import request_stop, stop_path

        row = self.snapshot()
        life = _lifecycle(row)
        if life.state == State.STOPPING:
            return self.observe_stop()
        proof = _process(row, life)
        if life.state != State.READY or proof is None:
            raise TransitionRefused(Refusal.OPERATION_BUSY)
        result = request_stop(stop_path(self.home, self.operation_digest, proof.execution_epoch), proof, receipt_id)
        if result == "not_quiescent":
            raise TransitionRefused(Refusal.NOT_QUIESCENT)
        return self.observe_stop()

    def observe_stop(self):
        row = self.snapshot()
        life = _lifecycle(row)
        if life.state != State.STOPPING or not self._process_and_lease_absent(row):
            return life
        return self._transition(life.revision, lambda prior: prior.finish_stop(
            life.revision, process_and_lease_absent=True,
        ))

    def commit(self, ticket: StartTicket, proof: ProcessProof) -> None:
        """StartBarrier: persist the single transferred execution generation."""
        wire.require(ticket.operation_digest == self.operation_digest, "effect_conflict")
        row = self.snapshot()
        life = _lifecycle(row)
        wire.require(proof.generation == ticket.generation == life.generation, "effect_conflict")
        self._transition(life.revision, lambda prior: replace(prior, revision=prior.revision + 1), process=proof)

    def prove_adoption(self, *, session_id, project_id, surface: OwnerSurface, generation, epoch,
                       ready_lease: SessionExecutionLease | None = None):
        """Join the proposed handoff; commit readiness only with the adopted lease itself."""
        ready = ready_lease is not None
        with storage._existing_home(self.home, write=ready) as transaction, storage.locked(
            self.home, self.device, expected_home_fd=transaction.fd, create=ready,
        ) as (publish, active, retired):
            row = active["records"].get(self.operation_digest)
            wire.require(row is not None and not any(
                item.get("launcher_operation_digest") == self.operation_digest
                for item in retired["entries"].values()
            ), "effect_conflict")
            life = _checked(row, self.operation_digest)
            wire.require(life.state == State.STARTING and row["session_id"] == session_id
                         and row["project_id"] == project_id
                         and surface == "headless", "effect_conflict")
            proof = _process(row, life)
            birth = live_birth(os.getpid())
            wire.require(proof is not None and birth is not None and (
                proof.pid, proof.birth_token, proof.execution_epoch, proof.generation,
            ) == (os.getpid(), birth, epoch, generation), "effect_conflict")
            owner = ControlOwner(transaction)
            with owner.locked() as (_, controls):
                control = self._control(transaction, owner, controls, row)
                wire.require(control["custody"] != "expired", "expired")
                if ready_lease is not None:
                    with session_directory(self.home / "sessions", session_id, lifetime=True) as (_, fd):
                        ready_lease.assert_adopted(fd, surface)
                        ready_lease.assert_owned(epoch)
                    life = life.advance(life.revision, State.PROCESS_READY)
                    if life.publication == Publication.NONE:
                        life = life.advance(life.revision, State.READY)
                    row["lifecycle"] = asdict(life)
                    self._save(publish, active, row)

    def finish_resident_start(self, authority, *, inbox, generation, lease):
        """Resume only the publication of this live, adopted headless generation."""
        with authority._transaction() as transaction:
            row = self.snapshot(expected_home_fd=transaction.fd)
            life = _lifecycle(row)
            if life.state == State.READY and life.publication == Publication.NONE:
                return
            proof = _process(row, life)
            wire.require(life.state == State.PROCESS_READY
                         and proof is not None and (proof.pid, proof.birth_token, proof.generation,
                                                     proof.execution_epoch) == (
                             os.getpid(), live_birth(os.getpid()), generation, lease.epoch,
                         ), "effect_conflict")
            with session_directory(self.home / "sessions", row["session_id"], lifetime=True) as (_, fd):
                lease.assert_adopted(fd, "headless")
                lease.assert_owned(proof.execution_epoch)
            inbox._ensure_directories(row["project_id"])
            if life.publication == Publication.NOT_PUBLISHED:
                revision, _ = self.begin_publication(transaction, life.revision, now=authority._now())
            else:
                revision = life.revision
            if life.publication != Publication.COMMITTED:
                life = self.commit_publication(transaction, revision, inbox=inbox, now=authority._now())
            self._ready_from_publication(transaction, life, inbox)

    def _ready_from_publication(self, transaction, expected, inbox):
        with storage.locked(self.home, self.device, create=True, expected_home_fd=transaction.fd) as (
            publish, active, retired,
        ):
            row = active["records"].get(self.operation_digest)
            wire.require(row is not None, "effect_missing")
            life = _checked(row, self.operation_digest)
            wire.require(life == expected and life.publication == Publication.COMMITTED, "effect_conflict")
            self._unique_publication(active, retired, row)
            owner = ControlOwner(transaction)
            with owner.locked() as (_, controls):
                state = transaction.read()
                owner.require_exact_rows(state, controls)
                with inbox._held_directories(row["project_id"]) as dirs:
                    self.join_publication(state, owner, controls, row, inbox, dirs)
                    row["lifecycle"] = asdict(life.advance(life.revision, State.READY))
                    self._save(publish, active, row)

    def begin_publication(self, transaction, revision, *, now):
        """Reserve delivery before returning screened bytes to the inbox owner."""
        store.require_lock()
        with storage.locked(self.home, self.device, create=True, expected_home_fd=transaction.fd) as (
            publish, active, _,
        ):
            row = active["records"].get(self.operation_digest)
            wire.require(row is not None, "effect_missing")
            life = _checked(row, self.operation_digest)
            life._cas(revision)
            wire.require(life.state == State.PROCESS_READY, "operation_busy")
            owner = ControlOwner(transaction)
            with owner.locked() as (_, controls):
                control = self._control(transaction, owner, controls, row)
                record = derive(control, operation_digest=self.operation_digest, request_digest=row["request_digest"],
                                session_id=row["session_id"], now=now)
                proof = {k: record[k] for k in ("id", "to_project", "to_session")}
                proof["payload_digest"] = wire.sha(inbox_payload(record))
                if life.publication == Publication.PUBLISHING:
                    wire.require(row["initial_work"] == proof, "effect_conflict")
                else:
                    life = life.publication_started(revision)
                    row.update(lifecycle=asdict(life), initial_work=proof)
                    self._save(publish, active, row)
                return life.revision, record

    def commit_publication(self, transaction, revision, *, inbox, now):
        """Recover or commit the witness first, then release the delivery CAS."""
        store.require_lock()
        with storage.locked(self.home, self.device, create=True, expected_home_fd=transaction.fd) as (
            publish, active, _,
        ):
            row = active["records"].get(self.operation_digest)
            wire.require(row is not None, "effect_missing")
            life = _checked(row, self.operation_digest)
            updated = life.publication_committed(revision)
            owner = ControlOwner(transaction)
            with owner.locked() as (_, controls):
                self._control(transaction, owner, controls, row)
            witness_digest = owner.commit_initial_work(
                row["join"]["receipt_id"], operation_digest=self.operation_digest,
                request_digest=row["request_digest"], session_id=row["session_id"], inbox=inbox,
                now=now, expected_publication=row["initial_work"],
            )
            row["initial_work"]["witness_digest"] = witness_digest
            row["lifecycle"] = asdict(updated)
            self._save(publish, active, row)
            return updated

    def prove_publication(self, transaction, *, inbox):
        """Rejoin a committed publication without creating or repairing any row."""
        with self.publication_guard(transaction, inbox=inbox) as (_, _, record):
            return record

    @contextmanager
    def publication_guard(self, transaction, *, inbox, exclusive=False):
        """Hold the exact joined row and all owners through an inbox action."""
        store.require_lock()
        wire.require(inbox.observed_epoch == transaction.epoch and os.path.samestat(
            os.fstat(inbox.registry._storage_lease.directory_fd), os.fstat(transaction.fd),
        ), "target_mismatch")
        with storage.locked(self.home, self.device, expected_home_fd=transaction.fd) as (_, active, retired):
            row = active["records"].get(self.operation_digest)
            wire.require(row is not None, "effect_missing")
            life = _checked(row, self.operation_digest)
            wire.require(life.publication == Publication.COMMITTED, "effect_conflict")
            project = row["project_id"]
            self._unique_publication(active, retired, row)
            owner = ControlOwner(transaction)
            with owner.locked() as (_, controls):
                state = transaction.read()
                owner.require_exact_rows(state, controls)
                with (
                    inbox._lock(project, exclusive=exclusive) as project_fd,
                    inbox._directory_handles(project_fd, create=False) as dirs,
                ):
                    stage, record, _ = self.join_publication(state, owner, controls, row, inbox, dirs)
                    yield dirs, stage, record

    def _unique_publication(self, active, retired, row):
        mid = row["initial_work"]["id"]
        for key, other in active["records"].items():
            if key != self.operation_digest:
                _checked(other, key)
                wire.require((other["initial_work"] or {}).get("id") != mid
                             and other["join"] != row["join"], "effect_ambiguous")
        for other in retired["entries"].values():
            wire.require(type(other) is dict and other.get("launcher_operation_digest") != self.operation_digest,
                         "effect_ambiguous")

    def join_publication(self, state, owner, controls, row, inbox, dirs):
        """Prove the publication in one authority/launcher/custody/inbox snapshot."""
        publication = row["initial_work"]
        mid, project, session = publication["id"], row["project_id"], row["session_id"]
        control = self._spawn_control(owner, controls, row)
        witness = control.get("published_committed")
        wire.require(witness is not None and validate_committed(control) == publication["witness_digest"],
                     "effect_conflict")
        wire.require((witness["spawn_operation_digest"], witness["spawn_request_digest"],
                      witness["initial_work_id"], witness["target_project_id"], witness["target_session_id"],
                      witness["inbox_payload_digest"]) == (self.operation_digest, row["request_digest"],
                                                          mid, project, session, publication["payload_digest"]),
                     "effect_conflict")
        found = find_unique(inbox, dirs, mid)
        wire.require(found is not None, "effect_missing")
        stage, record = found
        wire.require((record["id"], record["to_project"], record["to_session"],
                      wire.sha(inbox_payload(record))) == (mid, project, session, publication["payload_digest"]),
                     "effect_digest_mismatch")
        rid = row["join"]["receipt_id"]
        receipt, = [item for item in state["receipts"] if item["receipt_id"] == rid]
        replay, = [item for item in state["replay"] if item["receipt_id"] == rid]
        return stage, record, store.InboxReceipt(
            rid, replay["issuer_key_id"], receipt["principal"], receipt["authority"],
            replay["policy_revision"], replay["payload_digest"], replay["effect_digest"],
        )

    def _control(self, transaction, owner, controls, row):
        owner.require_exact_rows(transaction.read(), controls)
        return self._spawn_control(owner, controls, row)

    def _spawn_control(self, owner, controls, row):
        control = controls.get(row["join"]["receipt_id"])
        wire.require(control is not None and control["join"] == row["join"] and control["action"] == "spawn"
                     and control["target"] == {"device_id": self.device, "project_id": row["project_id"],
                                               "session_id": row["node_session_id"], "attention_id": None},
                     "effect_conflict")
        owner._require_sole_spawn(controls, row["join"]["receipt_id"], self.operation_digest)
        return control
