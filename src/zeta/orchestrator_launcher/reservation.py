"""Durable spawn identity and start barrier behind the launcher owner lock."""

from __future__ import annotations

from dataclasses import asdict, replace

from ..authority import wire
from ..core.session_operation import OperationIdentity
from . import storage
from .adapter import ProcessProof, StartTicket, TmuxProcessProof
from .policy import NodeConfig, Tmux
from .request import Spawn, launcher_id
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


def _checked(row):
    wire.exact(row, "request_digest join project_id launcher_id profile_id adapter config_digest node_session_id "
                    "session_operation_digest session_id relay_address lifecycle process")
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
            if owner.operation_digest in records:
                current = records[owner.operation_digest]
                _checked(current)
                if current["config_digest"] != identity["config_digest"]:
                    raise wire.AuthorityRefusal("configuration_changed")
                if any(current[key] != value for key, value in identity.items()):
                    raise TransitionRefused(Refusal.OPERATION_CONFLICT)
                return owner
            for entry in retired["entries"].values():
                wire.require(type(entry) is dict, "state_unavailable")
                if entry.get("launcher_operation_digest") == owner.operation_digest:
                    raise TransitionRefused(Refusal.SPAWN_RETIRED)
            wire.require(len(records) < storage.MAX_RECORDS, "authority_capacity")
            count = 0
            for row in records.values():
                count += _checked(row).state not in _TERMINAL
                wire.require(row["relay_address"] != identity["relay_address"]
                             and row["join"] != identity["join"], "operation_conflict")
            wire.require(count < _MAX_NONTERMINAL, "authority_capacity")
            row = {**identity, "process": None,
                   "lifecycle": asdict(Lifecycle.reserve(initial_work=request.initial_work is not None))}
            _checked(row)
            records[owner.operation_digest] = row
            publish(storage.ACTIVE, active)
        return owner

    def snapshot(self):
        with storage.locked(self.home, self.device) as (_, active, _):
            row = active["records"].get(self.operation_digest)
            wire.require(row is not None, "effect_missing")
            _checked(row)
            return row

    def _transition(self, revision, transition, *, process=None, max_active=None):
        with storage.locked(self.home, self.device, create=True) as (publish, active, _):
            row = active["records"].get(self.operation_digest)
            wire.require(row is not None, "effect_missing")
            prior = _checked(row)
            prior._cas(revision)
            life = transition(prior)
            if life.generation != prior.generation:
                wire.require(type(max_active) is int and 1 <= max_active <= 32, "launcher_unavailable")
                slots = sum(_checked(other).state in _PROCESS_SLOTS for other in active["records"].values())
                wire.require(slots < max_active, "launcher_unavailable")
                row["process"] = None
            if process is not None:
                wire.require(row["process"] is None and prior.state == State.STARTING, "effect_conflict")
                row["process"] = asdict(process)
            row["lifecycle"] = asdict(life)
            _checked(row)
            active["latest_status"].pop(self.operation_digest, None)
            publish(storage.ACTIVE, active)
            return life

    def advance(self, revision, state, *, failure=None, max_active=None):
        """Commit a local observation against the revision that requested it."""
        return self._transition(revision, lambda life: life.advance(revision, state, failure=failure),
                                max_active=max_active)

    def commit(self, ticket: StartTicket, proof: ProcessProof) -> None:
        """StartBarrier: persist the single transferred execution generation."""
        wire.require(ticket.operation_digest == self.operation_digest, "effect_conflict")
        row = self.snapshot()
        life = _lifecycle(row)
        wire.require(proof.generation == ticket.generation == life.generation, "effect_conflict")
        self._transition(life.revision, lambda prior: replace(prior, revision=prior.revision + 1), process=proof)
