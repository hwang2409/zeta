"""Durable exact-root acceptance, ordered recovery, and delivery settlement.

This v1 ledger is outside sessions, project state, and ephemeral run storage.
No predecessor writes it. The adapter must separately gate any new shared
transcript format and run the resident scanner before exposing send.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
import uuid
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from .._unix_permissions import Absent, UnsafeDirectory, private_dir
from ..core.session_files import SessionError, open_session_file
from ..session_incarnation import SessionOwner
from .presence import (
    FleetAddress,
    FleetPresenceError,
    FleetRootLock,
    fleet_root_lock,
    read_verified_presence_locked,
)
from .provenance import (
    FleetAttributionClaim,
    FleetExternalMessage,
    FleetIngress,
    FleetSendRequest,
    InvalidFleetSend,
)

MAX_PENDING = 128  # across activations and incarnations of one exact root id
MAX_RECEIPTS = 16_384  # not evicted: eviction would forget idempotency
MAX_PAGE_LIMIT = 128
DEFAULT_PAGE_LIMIT = 32
_DB = "spool.sqlite3"
_SCHEMA = """
CREATE TABLE sends (
    sequence INTEGER PRIMARY KEY,
    operation TEXT NOT NULL UNIQUE,
    fingerprint TEXT NOT NULL,
    event TEXT NOT NULL UNIQUE,
    machine TEXT NOT NULL,
    activation TEXT NOT NULL,
    epoch TEXT NOT NULL,
    incarnation TEXT NOT NULL,
    ingress TEXT,
    text TEXT,
    claim TEXT,
    delivery TEXT UNIQUE,
    CHECK ((delivery IS NULL AND text IS NOT NULL AND ingress IS NOT NULL)
        OR (delivery IS NOT NULL AND text IS NULL AND ingress IS NULL AND claim IS NULL))
)
"""


class FleetSpoolError(RuntimeError):
    code = "fleet_spool_error"


class FleetTargetOffline(FleetSpoolError):
    code = "fleet_target_offline"


class FleetOperationConflict(FleetSpoolError):
    code = "fleet_operation_conflict"


class FleetSpoolFull(FleetSpoolError):
    code = "fleet_spool_full"


class FleetDeliveryUnproven(FleetSpoolError):
    code = "fleet_delivery_unproven"


@dataclass(frozen=True, slots=True)
class FleetAcceptanceReceipt:
    target: FleetAddress
    operation_id: str
    event_id: str

    def to_wire(self) -> dict[str, str | dict[str, str]]:
        return {
            "state": "accepted",
            "target": self.target.to_wire(),
            "operation_id": self.operation_id,
            "event_id": self.event_id,
        }


@dataclass(frozen=True, slots=True)
class FleetPendingSend:
    sequence: int
    receipt: FleetAcceptanceReceipt
    message: FleetExternalMessage


@dataclass(frozen=True, slots=True)
class FleetPendingPage:
    items: tuple[FleetPendingSend, ...]
    next_after: int | None


type ProveFleetDelivery = Callable[[FleetPendingSend, str], bool]


@contextmanager
def _locked(home: Path, session_id: str) -> Iterator[FleetRootLock]:
    try:
        with fleet_root_lock(home, session_id) as lock:
            yield lock
    except FleetPresenceError:
        raise FleetSpoolError("cannot lock fleet spool") from None


def _check_file(info: os.stat_result) -> None:
    if (
        not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1
    ):
        raise FleetSpoolError("unsafe fleet spool file")


def fleet_spool_file(home: Path, session_id: str) -> Path:
    """Name the one file every committed spool change rewrites (journal_mode DELETE)."""
    return Path(home).expanduser().absolute() / "fleet-spool-v1" / session_id / _DB


@contextmanager
def _ledger(lock: FleetRootLock, *, create: bool = False) -> Iterator[sqlite3.Connection | None]:
    # SQLite opens its own sidecars by pathname. A verified owner-only directory
    # with non-writable ancestors and the fleet lock protects those names. Do
    # not use WAL or a shared/group-writable directory here.
    folder = lock.home / "fleet-spool-v1"
    path = folder / lock.session_id
    try:
        with ExitStack() as stack:
            supply = private_dir(folder, create=create)
            if isinstance(supply, Absent):
                yield None
                return
            base = stack.enter_context(supply)
            supply = private_dir(path, create=create)
            if isinstance(supply, Absent):
                yield None
                return
            directory = stack.enter_context(supply)
            try:
                info = os.stat(_DB, dir_fd=directory.fd, follow_symlinks=False)
            except FileNotFoundError:
                if not create:
                    yield None
                    return
                fd = open_session_file(directory.fd, _DB, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
                try:
                    os.fchmod(fd, 0o600)
                    info = os.fstat(fd)
                finally:
                    os.close(fd)
            _check_file(info)
            for suffix in ("-journal", "-wal", "-shm"):
                try:
                    info = os.stat(_DB + suffix, dir_fd=directory.fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                _check_file(info)
                if suffix != "-journal":
                    raise FleetSpoolError("unexpected fleet spool sidecar")

            uri = (path / _DB).as_uri() + "?mode=rw"
            db = stack.enter_context(closing(sqlite3.connect(uri, uri=True, timeout=0)))
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA trusted_schema=OFF")
            if db.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
                raise FleetSpoolError("unsupported fleet spool journal mode")
            db.execute("PRAGMA synchronous=EXTRA")
            db.execute("PRAGMA fullfsync=ON")  # Darwin; harmless on Linux
            db.execute("PRAGMA secure_delete=ON")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                if db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone() is not None:
                    raise FleetSpoolError("unversioned fleet spool")
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute(_SCHEMA)
                    db.execute("CREATE INDEX pending ON sends (incarnation, sequence) WHERE delivery IS NULL")
                    db.execute("PRAGMA user_version=1")
            elif version != 1:
                raise FleetSpoolError("unsupported fleet spool version")
            if create:
                # A different root may have created the common directory and
                # died before syncing its parent. Persist the whole new path.
                parent = private_dir(lock.home, create=False)
                if isinstance(parent, Absent):
                    raise FleetSpoolError("fleet spool home disappeared")
                with parent:
                    for fd in (directory.fd, base.fd, parent.fd):
                        os.fsync(fd)
            yield db
    except (OSError, SessionError, UnsafeDirectory, sqlite3.Error):
        raise FleetSpoolError("fleet spool storage unavailable") from None


def _receipt(row: sqlite3.Row, session_id: str) -> FleetAcceptanceReceipt:
    return FleetAcceptanceReceipt(
        FleetAddress(row["machine"], session_id, row["activation"], row["epoch"]),
        row["operation"], row["event"],
    )


def _pending(row: sqlite3.Row, session_id: str) -> FleetPendingSend:
    try:
        claim = FleetAttributionClaim(row["claim"]) if row["claim"] is not None else None
        message = FleetExternalMessage(FleetIngress(row["ingress"]), row["text"], claim)
    except (TypeError, ValueError):
        raise FleetSpoolError("invalid stored fleet message") from None
    return FleetPendingSend(row["sequence"], _receipt(row, session_id), message)


def _verified_incarnation(lock: FleetRootLock, target: FleetAddress) -> str:
    root = read_verified_presence_locked(
        lock, expected_activation_id=target.activation_id, expected_execution_epoch=target.execution_epoch,
    )
    if root is None or root.address != target or root.session_incarnation is None:
        raise FleetTargetOffline("exact fleet activation is offline or has no durable identity")
    return root.session_incarnation


def accept_fleet_send(home: Path, request: FleetSendRequest, *, ingress: FleetIngress) -> FleetAcceptanceReceipt:
    """Return a durable acceptance, not a delivery receipt.

    Adapters supply ingress only after authentication. Operation IDs are scoped
    to the home and addressed session ID, not the activation. Match an existing
    receipt before looking at liveness; never recycle a stored operation ID.
    """
    target = request.target
    message = FleetExternalMessage(ingress, request.text, request.on_behalf_of)
    encoded = json.dumps((target.to_wire(), message.to_wire()), sort_keys=True, separators=(",", ":"))
    fingerprint = hashlib.sha256(encoded.encode("ascii")).hexdigest()
    with _locked(home, target.session_id) as lock, ExitStack() as stack:
        db = stack.enter_context(_ledger(lock))
        if db is None:
            _verified_incarnation(lock, target)  # no durable allocation for an offline address
            db = stack.enter_context(_ledger(lock, create=True))
            if db is None:
                raise FleetSpoolError("cannot create fleet spool")
        row = db.execute("SELECT * FROM sends WHERE operation = ?", (request.operation_id,)).fetchone()
        if row is not None:
            if row["fingerprint"] != fingerprint:
                raise FleetOperationConflict("operation already has a different target or payload")
            return _receipt(row, target.session_id)

        incarnation = _verified_incarnation(lock, target)
        pending = db.execute("SELECT count(*) FROM sends WHERE delivery IS NULL").fetchone()[0]
        receipts = db.execute("SELECT count(*) FROM sends").fetchone()[0]
        if pending >= MAX_PENDING or receipts >= MAX_RECEIPTS:
            raise FleetSpoolFull("fleet spool capacity reached")
        receipt = FleetAcceptanceReceipt(target, request.operation_id, f"fleet:{uuid.uuid4().hex}")
        claim = request.on_behalf_of
        with db:
            db.execute(
                "INSERT INTO sends (operation, fingerprint, event, machine, activation, epoch, "
                "incarnation, ingress, text, claim) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (receipt.operation_id, fingerprint, receipt.event_id, target.machine_id, target.activation_id,
                 target.execution_epoch, incarnation, ingress.value, request.text, claim.label if claim else None),
            )
            if _verified_incarnation(lock, target) != incarnation:
                raise FleetTargetOffline("exact fleet root changed before acceptance")
        return receipt


def pending_fleet_sends(
    home: Path, owner: SessionOwner, *, after: int = 0, limit: int = DEFAULT_PAGE_LIMIT,
) -> FleetPendingPage:
    """Scan from the resident runtime's captured owner, not a caller-supplied address.

    Reuse a cursor only within a sweep. Start from zero on the next poll so an
    earlier entry left pending (including after a crash) is always retried.
    """
    if type(after) is not int or not 0 <= after <= MAX_RECEIPTS:
        raise InvalidFleetSend("invalid fleet pending cursor")
    if type(limit) is not int or not 1 <= limit <= MAX_PAGE_LIMIT:
        raise InvalidFleetSend("invalid fleet pending page limit")
    with _locked(home, owner.source_session_id) as lock, _ledger(lock) as db:
        if db is None:
            return FleetPendingPage((), None)
        rows = db.execute(
            "SELECT * FROM sends WHERE incarnation = ? AND delivery IS NULL AND sequence > ? "
            "ORDER BY sequence LIMIT ?",
            (owner.source_incarnation_id, after, limit + 1),
        ).fetchall()
        items = tuple(_pending(row, owner.source_session_id) for row in rows[:limit])
        return FleetPendingPage(items, items[-1].sequence if len(rows) > limit else None)


def acknowledge_fleet_send(
    home: Path, owner: SessionOwner, *, event_id: str, delivery_id: str, prove_delivery: ProveFleetDelivery,
) -> None:
    """Settle one accepted event only after proving its exact durable transcript ack.

    The resident scanner must verify the matching persisted notification AND its
    durable acknowledgement, not insertion/staging alone. Proof runs under the
    fleet lock: do not call with a transcript writer lock already held, and do
    not reenter this module from the verifier. A repeated identical ack is safe.
    """
    if (
        type(delivery_id) is not str or not 1 <= len(delivery_id) <= 128
        or not delivery_id.isascii() or not delivery_id.isprintable() or not delivery_id.strip()
    ):
        raise FleetDeliveryUnproven("invalid durable delivery ID")
    if (
        type(event_id) is not str or len(event_id) != 38 or not event_id.startswith("fleet:")
        or any(c not in "0123456789abcdef" for c in event_id[6:])
    ):
        raise FleetDeliveryUnproven("invalid fleet event ID")
    with _locked(home, owner.source_session_id) as lock, _ledger(lock) as db:
        if db is None:
            raise FleetDeliveryUnproven("unknown fleet event for this root")
        row = db.execute(
            "SELECT * FROM sends WHERE event = ? AND incarnation = ?", (event_id, owner.source_incarnation_id),
        ).fetchone()
        if row is None:
            raise FleetDeliveryUnproven("unknown fleet event for this root")
        if row["delivery"] == delivery_id:
            return
        if row["delivery"] is not None:
            raise FleetDeliveryUnproven("fleet event already has a different delivery ID")
        if db.execute("SELECT 1 FROM sends WHERE delivery = ?", (delivery_id,)).fetchone() is not None:
            raise FleetDeliveryUnproven("delivery ID belongs to another fleet event")
        if prove_delivery(_pending(row, owner.source_session_id), delivery_id) is not True:
            raise FleetDeliveryUnproven("no durable delivery proof for fleet event")
        with db:
            db.execute(
                "UPDATE sends SET text = NULL, claim = NULL, ingress = NULL, delivery = ? WHERE event = ?",
                (delivery_id, event_id),
            )
