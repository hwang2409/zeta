"""Local upgrade evidence; this leaf never fences, stops, or opens a host.

The host owns the admission fence, work inventory and writer leases. The coordinator
owns the upgrade lock and decides when to cut over. A trusted launcher (wired in a
later slice) supplies only its inherited handoff, never its reported build or epoch.
"""

from __future__ import annotations

import asyncio
import math
import re
import subprocess
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Protocol

from zeta.session_incarnation import current_owner

from . import _receipt
from ._provenance import Build, process_identity, verify_build

Surface = Literal["tui", "serve"]
ProofKind = Literal["finished", "parked_recoverable"]
Outcome = Literal["done", "aborted"]
_INVALID = (OSError, ValueError, TypeError, KeyError, RecursionError)


@dataclass(frozen=True, slots=True)
class UpgradeResume:
    attempt_id: str
    target_sha: str
    actual_sha: str


class RecoverableStateCheck(Protocol):
    """Read-only durable state check, safe to run in a worker thread.

    A timeout discards the result, not the thread. Implementations must bound
    their own I/O and must not start work, acquire writer leases, or mutate state.
    """

    def is_state_recoverable(self, *, home: Path, session_id: str, attempt_id: str) -> bool: ...


def _hex(value: str) -> None:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise ValueError("invalid upgrade identity")


@dataclass(frozen=True, slots=True)
class Root:
    session_id: str
    incarnation: str

    def __post_init__(self):
        if type(self.session_id) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", self.session_id):
            raise ValueError("invalid upgrade root")
        _hex(self.incarnation)

    def is_current(self, home: Path) -> bool:
        owner = current_owner(home, self.session_id)
        return owner is not None and owner.source_incarnation_id == self.incarnation


@dataclass(frozen=True, slots=True)
class Handoff:
    """A fresh fence generation for one holder; inherited across exec, not discovered on disk."""

    attempt_id: str
    surface: Surface
    pid: int
    birth: str
    generation: str

    def __post_init__(self):
        _hex(self.attempt_id)
        _hex(self.generation)
        if (self.surface not in ("tui", "serve") or type(self.pid) is not int or self.pid <= 0
                or type(self.birth) is not str or not re.fullmatch(r"[0-9a-f.:-]{1,128}", self.birth)):
            raise ValueError("invalid upgrade holder")

    def is_current(self) -> bool:
        return (self.pid, self.birth) == process_identity()

    @property
    def key(self) -> str:
        return f"{self.attempt_id}.{self.generation}"


@dataclass(frozen=True, slots=True)
class Attempt:
    attempt_id: str
    # Canonical path plus filesystem identity, not just a home name.
    home: tuple[str, int, int]
    old_build: Build
    target_build: Build
    old_epoch: int
    target_epoch: int

    def __post_init__(self):
        _hex(self.attempt_id)
        path, device, inode = self.home
        if (not isinstance(path, str) or not path.startswith("/") or "\0" in path or len(path) > 4096
                or type(device) is not int or type(inode) is not int or device < 0 or inode <= 0
                or type(self.old_epoch) is not int or type(self.target_epoch) is not int
                or not 0 <= self.old_epoch <= self.target_epoch):
            raise ValueError("invalid upgrade attempt")


def identify_home(home: Path) -> tuple[str, int, int]:
    with _receipt.home_dir(home) as (_, identity):
        return identity


@dataclass(frozen=True, slots=True)
class RootDrain:
    """Host snapshot after closing admission, held closed through publication.

    `committed` includes admitted-but-not-started and pending terminal deliveries
    (or a positive idle snapshot). Writer joins are the complete set of actual
    join futures: success means writer exit and terminal commit, not cancellation.
    """

    root: Root
    admission_closed: bool
    committed: bool
    children_terminal: bool
    writer_joins: tuple[asyncio.Future[None], ...]
    kind: ProofKind = "finished"

    def is_quiet(self) -> bool:
        return (self.admission_closed is True and self.committed is True and self.children_terminal is True
                and all(join.done() and not join.cancelled() and join.exception() is None
                        for join in self.writer_joins))


@dataclass(frozen=True, slots=True)
class RootProof:
    root: Root
    kind: ProofKind

    def __post_init__(self):
        if self.kind not in ("finished", "parked_recoverable"):
            raise ValueError("invalid root proof kind")


@dataclass(frozen=True, slots=True)
class FinishProof:
    attempt: Attempt
    handoff: Handoff
    roots: tuple[RootProof, ...]

    def __post_init__(self):
        # No roots is a host (a serve with nothing resident) that proved it holds no work.
        if (self.handoff.attempt_id != self.attempt.attempt_id
                or len({item.root.session_id for item in self.roots}) != len(self.roots)):
            raise ValueError("invalid finish proof")


@dataclass(frozen=True, slots=True)
class ParkedProof:
    """Separate positive acknowledgment that the finished host tore down and released writers."""

    handoff: Handoff


@dataclass(frozen=True, slots=True)
class _Launch:
    build: Build
    process: tuple[int, str]


# Single assignment, including unsupported launch. Never retry against a later HEAD.
_launch: _Launch | None = None
_captured = False
_handoff: Handoff | None = None


def _capture_launch() -> bool:
    """Trusted entry only, under the install fence, before host imports/admission."""
    global _captured, _launch
    if _captured:
        raise RuntimeError("upgrade launch provenance already captured")
    _captured = True
    try:
        _launch = _Launch(verify_build(), process_identity())
    except (*_INVALID, subprocess.SubprocessError, RuntimeError):
        return False
    return True


def _inherit_handoff(handoff: Handoff) -> bool:
    """Bind an inherited handoff to this launch's pin; True only if the parked host is this process."""
    global _handoff
    if _handoff is not None:
        raise RuntimeError("upgrade handoff already inherited")
    _handoff = handoff  # keep failed handoffs distinct from ordinary startup
    return _launch is not None and _launch.process == (handoff.pid, handoff.birth)


def current_handoff() -> Handoff | None:
    return _handoff


def drop_handoff() -> None:
    """Continue as an ordinary launch: no claimed roots, and no upgrade context on resume."""
    global _handoff
    _handoff = None


def _actual_build() -> Build | None:
    if _launch is not None and _launch.process == process_identity():
        return _launch.build
    return None


async def prove_finish(
    *, home: Path, attempt: Attempt, handoff: Handoff, roots: tuple[RootDrain, ...],
    deadline: float, recoverable: RecoverableStateCheck | None = None,
) -> FinishProof | None:
    """Evaluate a closed snapshot without cancelling, draining, or releasing its writers.

    `deadline` uses `time.monotonic()`. The host must hold its fence and lease pin
    throughout, including across retries. A negative result publishes nothing.
    """
    try:
        if (not math.isfinite(deadline) or time.monotonic() >= deadline
                or handoff.attempt_id != attempt.attempt_id or not handoff.is_current()
                or _actual_build() != attempt.old_build or identify_home(home) != attempt.home
                or len({item.root.session_id for item in roots}) != len(roots)
                or not all(item.is_quiet() and item.root.is_current(home) for item in roots)):
            return None
        for item in roots:
            match item.kind:
                case "parked_recoverable" if recoverable is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    try:
                        async with asyncio.timeout(remaining):
                            result = await asyncio.to_thread(
                                recoverable.is_state_recoverable, home=home,
                                session_id=item.root.session_id, attempt_id=attempt.attempt_id,
                            )
                    except Exception:  # noqa: BLE001 - adapter failures are negative proof
                        return None
                    if result is not True:
                        return None
                case "finished":
                    pass
                case _:
                    return None
        if (time.monotonic() >= deadline or identify_home(home) != attempt.home
                or not all(item.is_quiet() and item.root.is_current(home) for item in roots)):
            return None
        return FinishProof(attempt, handoff, tuple(RootProof(item.root, item.kind) for item in roots))
    except _INVALID:
        return None


def _check_home(attempt: Attempt, identity) -> None:
    if attempt.home != identity:
        raise ValueError("upgrade attempt names another home")


class StaleProof(ValueError):
    """Publication refused by its checks, before any receipt write."""


def publish_finish(*, home: Path, proof: FinishProof) -> None:
    """Publish while the same holder still pins its writer lease.

    Raises `StaleProof` only when nothing was written; any other error is uncertain.
    """
    attempt = proof.attempt
    with ExitStack() as stack:
        try:
            fd, identity = stack.enter_context(_receipt.home_dir(home))
            _check_home(attempt, identity)
            handoff = proof.handoff
            if (handoff.attempt_id != attempt.attempt_id or not handoff.is_current()
                    or _actual_build() != attempt.old_build or _receipt.epoch(fd) != attempt.old_epoch
                    or not all(item.root.is_current(home) for item in proof.roots)):
                raise ValueError("finish proof no longer matches holder")
        except _INVALID as exc:
            raise StaleProof("finish proof no longer matches holder") from exc
        with _receipt.records(fd, create=True) as records:
            _receipt.publish(records, f"{handoff.key}.finish.json", _encode_finish(proof))


def _encode_finish(proof: FinishProof) -> dict:
    return {"attempt": asdict(proof.attempt), "proof": _encode_proof(proof)}


def _encode_proof(proof: FinishProof) -> dict:
    return {"handoff": asdict(proof.handoff), "roots": [asdict(item) for item in proof.roots]}


def _decode_finish(record, attempt: Attempt) -> FinishProof:
    if set(record) != {"attempt", "proof"} or _decode_attempt(record["attempt"]) != attempt:
        raise ValueError("wrong finish attempt")
    return _decode_proof(attempt, **record["proof"])


def _decode_attempt(raw) -> Attempt:
    return Attempt(**{**raw, "home": tuple(raw["home"]), "old_build": Build(**raw["old_build"]),
                       "target_build": Build(**raw["target_build"])})


def _decode_proof(attempt: Attempt, /, *, handoff, roots) -> FinishProof:
    if type(roots) is not list:
        raise ValueError("invalid proof roots")
    return FinishProof(attempt, Handoff(**handoff), tuple(_decode_root(**root) for root in roots))


def _decode_root(*, root, kind) -> RootProof:
    return RootProof(Root(**root), kind)


def _read_finish(records, attempt: Attempt, handoff: Handoff) -> FinishProof:
    proof = _decode_finish(_receipt.read(records, f"{handoff.key}.finish.json"), attempt)
    if proof.handoff != handoff or handoff.attempt_id != attempt.attempt_id:
        raise ValueError("wrong finish holder")
    return proof


def _decode_parked(*, handoff) -> ParkedProof:
    return ParkedProof(Handoff(**handoff))


def publish_parked(
    *, home: Path, attempt: Attempt, handoff: Handoff, clean_teardown: bool, writers_released: bool,
) -> ParkedProof:
    """Waiter entry: attest actual teardown and release, never use disappearance as evidence."""
    if clean_teardown is not True or writers_released is not True or not handoff.is_current():
        raise ValueError("holder did not park cleanly")
    parked = ParkedProof(handoff)
    with _receipt.home_dir(home) as (fd, identity), _receipt.records(fd) as records:
        _check_home(attempt, identity)
        _read_finish(records, attempt, handoff)
        _receipt.publish(records, f"{handoff.key}.parked.json", asdict(parked))
    return parked


def _validate_holders(attempt: Attempt, outcome: Outcome, hosts: tuple[FinishProof, ...]) -> None:
    # An abort may release no one: every host was still busy and reopened by itself.
    if ((not hosts and outcome != "aborted") or any(host.handoff.attempt_id != attempt.attempt_id for host in hosts)
            or len({host.handoff.generation for host in hosts}) != len(hosts)
            or len({(host.handoff.pid, host.handoff.birth) for host in hosts}) != len(hosts)):
        raise ValueError("invalid receipt holders")
    roots = [item.root.session_id for host in hosts for item in host.roots]
    if len(set(roots)) != len(roots):
        raise ValueError("duplicate receipt root")


def _outcome_epoch(attempt: Attempt, outcome: Outcome) -> int:
    if outcome == "done":
        return attempt.target_epoch
    if outcome == "aborted":
        return attempt.old_epoch
    raise ValueError("invalid upgrade outcome")


def publish_outcome(*, home: Path, attempt: Attempt, outcome: Outcome, parked: tuple[Handoff, ...]) -> None:
    """Coordinator only: under the upgrade lock, after storage/installation verification.

    On abort the list contains only already parked holders, not still-running ones.
    The coordinator supplies the reconciled holder set, not a discovery scan here.
    """
    with _receipt.home_dir(home) as (fd, identity), _receipt.records(fd) as records:
        _check_home(attempt, identity)
        if _receipt.epoch(fd) != _outcome_epoch(attempt, outcome):
            raise ValueError("wrong terminal storage epoch")
        hosts = tuple(_read_finish(records, attempt, handoff) for handoff in parked)
        _validate_holders(attempt, outcome, hosts)
        for handoff in parked:
            if _decode_parked(**_receipt.read(records, f"{handoff.key}.parked.json")) != ParkedProof(handoff):
                raise ValueError("wrong parked holder")
        _receipt.publish(records, f"{attempt.attempt_id}.json", {
            "version": 1, "attempt": asdict(attempt), "outcome": outcome,
            "hosts": [{"finished": _encode_proof(host), "parked": asdict(ParkedProof(host.handoff))} for host in hosts],
        })


@dataclass(frozen=True, slots=True)
class ReopenClaim:
    handoff: Handoff
    root: Root


_activated: set[ReopenClaim] = set()


class RecoveryRequired(RuntimeError):
    """The selected handoff has no compatible terminal outcome; do not admit writers."""


def _terminal_outcome(home: Path, handoff: Handoff) -> tuple[Attempt, Outcome, FinishProof]:
    if not handoff.is_current():
        raise ValueError("upgrade holder identity changed")
    with _receipt.home_dir(home) as (fd, identity), _receipt.records(fd) as records:
        raw = _receipt.read(records, f"{handoff.attempt_id}.json")
        if (type(raw) is not dict or set(raw) != {"version", "attempt", "outcome", "hosts"}
                or type(raw["version"]) is not int or raw["version"] != 1 or type(raw["hosts"]) is not list):
            raise ValueError("unsupported upgrade receipt")
        attempt = _decode_attempt(raw["attempt"])
        _check_home(attempt, identity)
        outcome = raw["outcome"]
        if attempt.attempt_id != handoff.attempt_id or _receipt.epoch(fd) != _outcome_epoch(attempt, outcome):
            raise ValueError("upgrade epoch does not match terminal outcome")
        hosts = []
        for entry in raw["hosts"]:
            if set(entry) != {"finished", "parked"}:
                raise ValueError("invalid holder evidence")
            proof = _decode_proof(attempt, **entry["finished"])
            if _decode_parked(**entry["parked"]) != ParkedProof(proof.handoff):
                raise ValueError("parked proof does not match finish proof")
            hosts.append(proof)
        _validate_holders(attempt, outcome, tuple(hosts))
        for host in hosts:
            if host.handoff == handoff:
                return attempt, outcome, host
        if outcome == "aborted":
            # Finished after the coordinator's last read: an abort changed nothing, so this
            # holder reopens its own proven roots on the old build, like a named one.
            host = _read_finish(records, attempt, handoff)
            if _decode_parked(**_receipt.read(records, f"{handoff.key}.parked.json")) != ParkedProof(handoff):
                raise ValueError("wrong parked holder")
            return attempt, outcome, host
    raise ValueError("receipt did not prove this holder")


def _verified_outcome(home: Path) -> tuple[Attempt, Outcome, Build, FinishProof]:
    handoff = _handoff
    build = _actual_build()
    if handoff is None or build is None:
        raise ValueError("no verified launch handoff")
    attempt, outcome, host = _terminal_outcome(home, handoff)
    if build != (attempt.target_build if outcome == "done" else attempt.old_build):
        raise ValueError("upgrade launch does not match terminal outcome")
    return attempt, outcome, build, host


def pending_reopens(*, home: Path, surface: Surface) -> tuple[ReopenClaim, ...]:
    """Ordered startup intents for a verified handoff (including old-build abort).

    Use the claim's exact root ID/incarnation. Check the incarnation under the opened
    root lease before activating; do not activate a replacement root.
    Ordinary startup has no handoff and does not read receipts. A selected but
    invalid handoff requires recovery; never fall back to another root/build.
    """
    if _handoff is None:
        return ()
    try:
        _, _, _, host = _verified_outcome(home)
        if surface != host.handoff.surface:
            raise ValueError("handoff surface mismatch")
        return tuple(claim for item in host.roots
                     if (claim := ReopenClaim(host.handoff, item.root)) not in _activated)
    except _INVALID:
        raise RecoveryRequired("upgrade handoff has no compatible terminal receipt") from None


def record_activation(*, home: Path, claim: ReopenClaim) -> bool:
    """Acknowledge only after ordinary activation succeeds with the exact root lease pinned.

    A failed open/activation never calls this. Unacknowledged claims remain pending;
    retry has no receipt writes and success is idempotent in this launch.
    """
    try:
        _, _, _, host = _verified_outcome(home)
        if (claim.handoff != host.handoff or not any(item.root == claim.root for item in host.roots)
                or not claim.root.is_current(home)):
            return False
        _activated.add(claim)
        return True
    except _INVALID:
        return False


def resolve_resume(*, home: Path, root_session_id: str, surface: Surface) -> UpgradeResume | None:
    """Read successful upgrade context after normal root activation and writer pinning.

    This is not admission or a command to reopen. Consumers deduplicate their own
    work using (attempt_id, root_session_id); repeated reads do not consume proof.
    """
    if _handoff is None or surface != _handoff.surface:
        return None
    try:
        attempt, outcome, build, host = _verified_outcome(home)
        if outcome == "done":
            for item in host.roots:
                root = item.root
                if (root.session_id == root_session_id and ReopenClaim(host.handoff, root) in _activated
                        and root.is_current(home)):
                    return UpgradeResume(attempt.attempt_id, attempt.target_build.sha, build.sha)
    except _INVALID:
        pass
    return None
