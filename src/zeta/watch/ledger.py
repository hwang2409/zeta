"""A bounded watch ledger. Result commit is not input acceptance or a wake."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from ..core.session_files import atomic_publish_file, read_session_file
from ..locking import domain_authority
from ..storage_format import (
    ACCEPTED_KEY_SETS,
    StorageFeature,
    WriterLease,
    feature_enabled,
)

WATCH_RETRY_SECONDS = 24 * 60 * 60
_MAX_OPERATIONS = 128
_MAX_WATCHES = 64
MAX_RESULT_BYTES = 16 * 1024
MAX_SCOPE_BYTES = 2048
_MAX_RESULT_BYTES = MAX_RESULT_BYTES
_MAX_SPEC_BYTES = MAX_SCOPE_BYTES
_MAX_LEDGER_BYTES = 2 * 1024 * 1024
_NAME = "watches.json"
_UUID = re.compile(r"[a-f0-9]{32}")
_OP_ID = re.compile(r"([1-9][0-9]{0,12})\.([a-f0-9]{32})")

WatchState = Literal["pending", "settled", "canceled"]
AdmissionStatus = Literal["watch_no_capacity", "watch_delivery_blocked", "watch_evidence_too_large"]
WATCH_RETRY_HINTS = {
    "watch_no_capacity": "change capacity, then /watch retry",
    "watch_delivery_blocked": "input retained; restore route, then /watch retry",
}
WATCH_STATUS_HINTS = {
    **WATCH_RETRY_HINTS,
    "watch_evidence_too_large": "evidence exceeded size limit",
}


class WatchResultTooLarge(ValueError):
    pass


def encode_watch_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _encode_utf8(value: object) -> bytes:
    return encode_watch_json(value)


def _encode(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
    ).encode("ascii")


def encode_watch_scope(scope: object) -> bytes:
    """Canonical ASCII-bounded serialization for a watch scope/binding."""
    if type(scope) is not dict or not scope:
        raise ValueError("invalid watch result scope")
    encoded = _encode(scope)
    if len(encoded) > MAX_SCOPE_BYTES:
        raise ValueError("invalid watch result scope bound")
    return encoded


def encode_watch_result(result: object) -> bytes:
    """Canonical UTF-8 serialization and size check for watch result payloads."""
    if type(result) is not dict or not result:
        raise ValueError("invalid watch result payload")
    encoded = encode_watch_json(result)
    if len(encoded) > MAX_RESULT_BYTES:
        raise WatchResultTooLarge("watch result exceeds reserved space")
    return encoded


def new_operation_id(now: float | None = None) -> str:
    """Timestamped IDs let an expired retry fail even after its tombstone is gone."""
    return f"{int(time.time() if now is None else now)}.{uuid.uuid4().hex}"


def _operation_time(operation_id: str, now: float) -> int:
    match = _OP_ID.fullmatch(operation_id)
    if match is None:
        raise ValueError("invalid watch operation ID")
    issued = int(match[1])
    if issued > now + 60:
        raise ValueError("watch operation ID is in the future")
    if issued + WATCH_RETRY_SECONDS <= now:
        raise ValueError("watch retry lifetime expired; use a new operation ID")
    return issued


@dataclass(frozen=True, slots=True)
class TransferDestination:
    """One irreversible route on the original ledger, activated by role CAS."""

    project: str
    role: str
    source_generation: int
    switch: str
    root: str
    incarnation: str

    def __post_init__(self) -> None:
        from ..project_schema import validate_project_id

        validate_project_id(self.project)
        if (any(type(value) is not str or _UUID.fullmatch(value) is None
                for value in (self.role, self.switch, self.root, self.incarnation))
            or type(self.source_generation) is not int or not 1 <= self.source_generation < (1 << 63) - 1):
            raise ValueError("invalid watch transfer destination")


@dataclass(frozen=True, slots=True)
class Record:
    watch_id: str
    state: WatchState
    spec: dict[str, Any]
    binding: dict[str, Any]
    result: dict[str, Any] | None = None

    admission: AdmissionStatus | None = None
    destination: TransferDestination | None = None

    @property
    def result_id(self) -> str | None:
        return self.watch_id if self.state == "settled" else None

    @classmethod
    def load(cls, watch_id: str, row: Any) -> Record:
        if not _UUID.fullmatch(watch_id) or type(row) is not dict:
            raise ValueError("invalid watch record")
        required = {"state", "spec", "binding", "result"}
        if not required <= set(row) <= ACCEPTED_KEY_SETS["watch_ledger.record"]:
            raise ValueError("invalid watch record fields")
        state, spec, binding, result = row["state"], row["spec"], row["binding"], row["result"]
        if (state not in {"pending", "settled", "canceled"} or type(spec) is not dict or not spec
            or type(binding) is not dict or not binding or len(_encode([spec, binding])) > _MAX_SPEC_BYTES
            or state != "settled" and result is not None):
            raise ValueError("invalid watch record values")
        if state == "settled" and result is not None:
            encode_watch_result(result)
        admission = row.get("admission")
        if admission is not None and (
            spec.get("selector") == "child" or state != "settled"
            or (admission != "watch_evidence_too_large" if result is None else admission not in WATCH_RETRY_HINTS)
        ):
            raise ValueError("invalid watch admission status")
        try:
            destination = TransferDestination(**row["destination"]) if "destination" in row else None
        except TypeError as exc:
            raise ValueError("invalid watch transfer destination") from exc
        if destination is not None and (spec.get("selector") not in {"gh_run", "pr_checks"} or state == "canceled"):
            raise ValueError("invalid transferred watch")
        return cls(watch_id, state, spec, binding, result, admission, destination)


@dataclass(frozen=True, slots=True)
class _Operation:
    watch_ids: tuple[str, ...]
    fingerprint: str


class _Rows:
    def __init__(self, owner: str, raw: Any) -> None:
        if (type(raw) is not dict or set(raw) != ACCEPTED_KEY_SETS["watch_ledger"]
            or raw["version"] != 1 or raw["owner"] != owner):
            raise ValueError("watch ledger identity or version mismatch")
        watches, operations = raw["watches"], raw["operations"]
        if type(watches) is not dict or type(operations) is not dict:
            raise ValueError("invalid watch ledger")
        if len(watches) > _MAX_WATCHES or len(operations) > _MAX_OPERATIONS:
            raise ValueError("watch ledger exceeds its bound")
        self.owner = owner
        self.watches = watches
        self.operations = operations
        self.records = {key: Record.load(key, row) for key, row in watches.items()}
        for key, raw_op in operations.items():
            if (not _OP_ID.fullmatch(key) or type(raw_op) is not dict
                or set(raw_op) != ACCEPTED_KEY_SETS["watch_ledger.operation"] or type(raw_op["watches"]) is not list
                or not raw_op["watches"] or any(type(key) is not str or key not in watches for key in raw_op["watches"])
                or type(raw_op["fingerprint"]) is not str or not re.fullmatch(r"[a-f0-9]{64}", raw_op["fingerprint"])):
                raise ValueError("invalid watch operation record")

    def save(self, fd: int) -> None:
        data = _encode_utf8({
            "version": 1, "owner": self.owner, "watches": self.watches, "operations": self.operations,
        })
        if len(data) > _MAX_LEDGER_BYTES:
            raise ValueError("watch ledger is full")
        atomic_publish_file(fd, _NAME, data)

    def operation(self, operation_id: str) -> _Operation | None:
        row = self.operations.get(operation_id)
        return _Operation(tuple(row["watches"]), row["fingerprint"]) if row is not None else None

    def expire_operations(self, now: float) -> None:
        for key in list(self.operations):
            if int(key.split(".", 1)[0]) + WATCH_RETRY_SECONDS <= now:
                del self.operations[key]
        retained = {key for op in self.operations.values() for key in op["watches"]}
        for key, row in list(self.watches.items()):
            if key not in retained and "destination" not in row and row["state"] != "pending" and row["result"] is None:
                del self.watches[key]
                del self.records[key]


class Ledger:
    """The original owner's watched specs and immutable terminal results.

    Open only with a safely pinned session directory and validated owner
    incarnation/run identity. Call off-loop. Admission needs reference
    publication authority before taking the ledger lock. `publish_refs` must
    durably protect owner and sources before the pending rows are published;
    an interrupted publication can retry the same planned IDs.
    """

    @staticmethod
    def present(directory_fd: int) -> bool:
        try:
            os.stat(_NAME, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        return True

    def __init__(self, lease: WriterLease, directory_fd: int, owner: str) -> None:
        if not owner or len(owner.encode("utf-8")) > 512 or not owner.isprintable():
            raise ValueError("invalid watch owner identity")
        if not feature_enabled(lease.observed_epoch, StorageFeature.CHILD_PARK):
            raise ValueError("watch ledger requires a newer home epoch")
        self._home: Path = lease.home
        self._fd = directory_fd
        self._owner = owner
        self._key = "watch-ledger-" + hashlib.sha256(owner.encode()).hexdigest()

    def _read(self) -> _Rows:
        try:
            raw = json.loads(read_session_file(self._fd, _NAME, limit=_MAX_LEDGER_BYTES))
        except FileNotFoundError:
            raw = {"version": 1, "owner": self._owner, "watches": {}, "operations": {}}
        return _Rows(self._owner, raw)

    @contextmanager
    def _mutation(self) -> Iterator[_Rows]:
        with domain_authority(self._home, self._key, "mutation", exclusive=True, leaf=True):
            yield self._read()

    def records(self, authorize: Callable[[Record], bool]) -> tuple[Record, ...]:
        """List a coherent snapshot with no hint/display dependency."""
        return tuple(row for row in self._read().records.values() if authorize(row))

    def confirm_publication(self) -> None:
        """Confirm a rename whose directory fsync could not be acknowledged."""
        with self._mutation():
            os.fsync(self._fd)

    def register(
        self, operation_id: str, specs: tuple[Mapping[str, Any], ...], binding: Mapping[str, Any], *,
        publish_refs: Callable[[tuple[Record, ...]], None], now: float | None = None,
    ) -> tuple[Record, ...]:
        """Idempotently bind caller-authorized, canonical specs to this owner."""
        now = time.time() if now is None else now
        _operation_time(operation_id, now)
        if not 1 <= len(specs) <= _MAX_WATCHES or not binding:
            raise ValueError("invalid watch registration")
        ordered = sorted({_encode(spec) for spec in specs})
        spec_rows = [json.loads(spec) for spec in ordered]
        binding_row = json.loads(_encode(binding))
        for spec in spec_rows:
            if not spec or len(_encode([spec, binding_row])) > _MAX_SPEC_BYTES:
                raise ValueError("watch spec or scope is too large")
        fingerprint = hashlib.sha256(_encode([binding_row, spec_rows])).hexdigest()
        with self._mutation() as rows:
            rows.expire_operations(now)
            prior = rows.operation(operation_id)
            if prior is not None:
                if prior.fingerprint != fingerprint:
                    raise ValueError("watch operation ID conflicts with an earlier registration")
                return tuple(rows.records[key] for key in prior.watch_ids)
            active = {(_encode(row.spec), _encode(row.binding)): row for row in rows.records.values() if row.state == "pending" and row.destination is None}
            watches = []
            new = []
            for spec in spec_rows:
                row = active.get((_encode(spec), _encode(binding_row)))
                if row is None:
                    # Use a deterministic planned ID so crash recovery can reconcile a
                    # pre-ledger ref without treating it as another registration.
                    key = hashlib.sha256(_encode([self._owner, operation_id, spec])).hexdigest()[:32]
                    if key in rows.watches:
                        raise ValueError("watch identity collision")
                    row = Record(key, "pending", spec, binding_row)
                    new.append(row)
                watches.append(row)
            if len(rows.watches) + len(new) > _MAX_WATCHES or len(rows.operations) >= _MAX_OPERATIONS:
                raise ValueError("watch ledger is full")
            if new:
                publish_refs(tuple(new))
            for row in new:
                rows.watches[row.watch_id] = {
                    "state": row.state, "spec": row.spec, "binding": row.binding, "result": None,
                }
            rows.operations[operation_id] = {"watches": [r.watch_id for r in watches], "fingerprint": fingerprint}
            rows.save(self._fd)
            return tuple(watches)

    def transfer(self, record: Record, destination: TransferDestination) -> None:
        """CAS ownership, retaining identity, evidence authority and operation history."""
        with self._mutation() as rows:
            current = rows.records.get(record.watch_id)
            if current != record or current.state != "pending" or current.result is not None:
                raise ValueError("watch transfer unavailable")
            if current.destination == destination:
                os.fsync(self._fd)
                return
            if current.destination is not None or current.spec.get("selector") not in {"gh_run", "pr_checks"}:
                raise ValueError("watch transfer unavailable")
            rows.watches[record.watch_id]["destination"] = asdict(destination)
            rows.save(self._fd)

    def settle(
        self, record: Record, result: Mapping[str, Any], *, effect: AbstractContextManager[None] | None = None,
    ) -> bool:
        """CAS pending to terminal; return true only after fsync. Do not hint here."""
        if not isinstance(result, Mapping) or not result:
            raise ValueError("watch result is empty")
        payload = result if type(result) is dict else dict(result)
        oversized = False
        canonical: dict[str, Any] | None = None
        try:
            encoded = encode_watch_result(payload)
        except WatchResultTooLarge:
            oversized = True
        else:
            canonical = json.loads(encoded)
            if record.spec.get("selector") != "child":
                from .input import result_message

                try:
                    result_message(record.watch_id, canonical)
                except WatchResultTooLarge:
                    oversized = True
                    canonical = None
        if oversized and record.spec.get("selector") == "child":
            raise WatchResultTooLarge("child watch result exceeds reserved space")
        with self._mutation() as rows:
            current = rows.records.get(record.watch_id)
            if current != record or current.state != "pending" or (current.destination is not None and effect is None):
                return False
            with effect if effect is not None else nullcontext():
                saved = rows.watches[record.watch_id]
                saved.update(state="settled", result=None if oversized else canonical)
                if oversized:
                    saved["admission"] = "watch_evidence_too_large"
                rows.save(self._fd)
                return True

    def cancel(self, watch_id: str, authorize: Callable[[Record], bool]) -> Record | None:
        """Do not reveal an unauthorized watch or replace a terminal result."""
        with self._mutation() as rows:
            row = rows.records.get(watch_id)
            if row is None or row.destination is not None or not authorize(row):
                return None
            if row.state == "pending":
                rows.watches[watch_id]["state"] = "canceled"
                rows.save(self._fd)
                return Record.load(watch_id, rows.watches[watch_id])
            return row

    def set_admission(self, record: Record, status: AdmissionStatus | None) -> Record | None:
        """Set or explicitly reopen admission without changing frozen evidence."""
        with self._mutation() as rows:
            if rows.records.get(record.watch_id) != record or record.result is None:
                return None
            saved = rows.watches[record.watch_id]
            if status is None:
                saved.pop("admission", None)
            else:
                saved["admission"] = status
            rows.save(self._fd)
            return Record.load(record.watch_id, saved)

    def compact(self, record: Record, dispatch_settled: Callable[[str], bool]) -> bool:
        """Drop only a result already materialized in the destination history."""
        with self._mutation() as rows:
            current = rows.records.get(record.watch_id)
            if current != record or current.destination is not None or current.state != "settled" or current.result is None:
                return False
            if not dispatch_settled(record.watch_id):
                return False
            rows.watches[record.watch_id].pop("admission", None)
            rows.watches[record.watch_id]["result"] = None
            rows.save(self._fd)
            return True
