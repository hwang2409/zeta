"""Dormant crash-recoverable session quarantine transaction.

The transaction is intentionally reachable only through the dormant planner.
It owns retention authority, durable reservation, cross-directory rename,
manifest replay, and bounded tree removal behind one ``advance`` interface.
"""

from __future__ import annotations

import errno
import json
import os
import stat
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from ..attention_forks import remove_attention_source_links
from ..attention_records import remove_fork_session_links
from ..core.session_files import (
    SessionError,
    SessionReferenceGate,
    atomic_publish_file,
    child_directory,
    read_reference_generation,
)
from ..core.session_publication import try_owned_publication_attempt
from ..project_errors import ProjectRegistryError
from ..project_inbox import InboxError, ProjectInbox
from ..project_registry import ProjectRegistry
from ..runtime.project_registry_state import available_project_registry
from ..storage_format import (
    StorageFormatError,
    WriterLease,
    mapping_mutations,
)
from ..transcript_search.index import TranscriptIndexError, remove_indexed_sessions
from ..watch.references import has_watch_references
from . import CoordinatorToken
from .record_format import (
    validate_retention_arm,
    validate_retention_manifest,
    validate_retention_reservation,
    validate_retention_state,
)

_ARM_NAME = "retention-arm.json"
_STATE_NAME = "retention-state.json"
_TRASH_NAME = "session-trash"
_RESERVATIONS_NAME = "reservations"
_TRANSACTIONS_NAME = "transactions"
_MANIFEST_NAME = "manifest.json"
_TREE_NAME = "tree"
_MAX_JSON_BYTES = 1 << 20
_MAX_DEPTH = 64


class TransactionError(Exception):
    """The transaction blocked without changing later durable stages."""


class TransactionYield(TransactionError):
    """A user open is pending; the transaction can resume from its durable stage."""


class CandidateRejected(TransactionError):
    """Final candidate evidence no longer authorizes quarantine."""


@dataclass(frozen=True)
class Candidate:
    """Final candidate evidence held under its complete shape lease set."""

    session_id: str
    device: int
    inode: int
    descendants: tuple[str, ...]
    bytes: int
    generation: int


class CandidateVerifier(Protocol):
    def __call__(
        self, session_id: str, days: int, *, reserved: bool = False
    ) -> AbstractContextManager[Candidate]: ...


@dataclass(frozen=True)
class TransactionOutcome:
    """One bounded transaction step observed by the planner."""

    advanced: bool
    blocked: str | None = None
    session_id: str | None = None
    completed: bool = False
    yielded: bool = False
    changed: bool = False


class _ChargedScan:
    """The only transaction directory enumerator; never materializes entries."""

    def __init__(self, directory_fd: int, charge: Callable[[int], None]):
        try:
            fd = os.open(
                ".", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory_fd,
            )
            try:
                entries = os.scandir(fd)
            except BaseException:
                os.close(fd)
                raise
        except OSError as exc:
            raise TransactionError("unsafe retention directory") from exc
        self._fd = fd
        self._entries = entries
        self._charge = charge
        self._pending = None
        self._closed = False

    def __iter__(self) -> Iterator[os.DirEntry[str]]:
        return self

    def __next__(self) -> os.DirEntry[str]:
        if self._pending is None:
            try:
                entry = next(self._entries)
                info = entry.stat(follow_symlinks=False)
            except StopIteration:
                raise
            except OSError as exc:
                raise TransactionError("unsafe retention entry") from exc
            self._pending = (entry, info.st_size if stat.S_ISREG(info.st_mode) else 0)
        entry, size = self._pending
        self._charge(size)
        self._pending = None
        return entry

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._entries.close()
        os.close(self._fd)

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class _Budget:
    def __init__(
        self, *, entries: int, deadline_ns: int, clock: Callable[[], int],
        yield_check: Callable[[], bool] | None = None,
    ):
        self.remaining = entries
        self.deadline_ns = deadline_ns
        self.clock = clock
        self.yield_check = yield_check

    def charge(self, _size: int = 0) -> None:
        if self.yield_check is not None and self.yield_check():
            raise TransactionYield
        if self.remaining <= 0 or self.clock() >= self.deadline_ns:
            raise TransactionError("retention transaction bound reached")
        self.remaining -= 1


class _QuarantineTransaction:
    """Own one complete recovery-or-quarantine step per planner pass."""

    def __init__(
        self,
        home: Path,
        lease: WriterLease,
        *,
        entries: int,
        worker_ns: int,
        clock: Callable[[], int] = time.time_ns,
    ) -> None:
        self.home = Path(home)
        self.lease = lease
        self.entries = entries
        self.worker_ns = worker_ns
        self.clock = clock
        self.project_ids: tuple[str, ...] = ()
        self.changed = False

    def _mark_changed(self) -> None:
        self.changed = True

    def advance(
        self,
        *,
        days: int,
        preview: dict | None,
        verify: CandidateVerifier,
        token: CoordinatorToken,
        deadline_ns: int,
        yield_check: Callable[[], bool] | None = None,
    ) -> TransactionOutcome:
        """Recover first, otherwise quarantine one arm-authorized candidate."""
        try:
            import asyncio

            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise SessionError("retention transaction requested on an asyncio event-loop thread")
        token.require_active()
        self.changed = False
        budget = _Budget(
            entries=self.entries,
            deadline_ns=deadline_ns,
            clock=self.clock,
            yield_check=yield_check,
        )
        try:
            with SessionReferenceGate(self.home, self.lease).exclusive():
                recovered = self._recover_one(token, budget)
                if recovered is not None:
                    return replace(recovered, changed=recovered.changed or self.changed)
            budget.charge()
            return replace(self._start_one(token, days, preview, verify), changed=self.changed)
        except TransactionYield:
            return TransactionOutcome(False, yielded=True, changed=self.changed)
        except (
            OSError, ProjectRegistryError, SessionError, StorageFormatError, TransactionError
        ) as exc:
            return TransactionOutcome(False, _bounded(str(exc)), changed=self.changed)

    def prepare(self) -> None:
        self.project_ids = ()
        if _entry_exists(self.home / _TRASH_NAME, _RESERVATIONS_NAME):
            registry = self._project_registry()
            self.project_ids = tuple(
                project.project_id for project in registry.list_projects()
            )

    def _recover_one(self, token: CoordinatorToken, budget: _Budget) -> TransactionOutcome | None:
        trash = self.home / _TRASH_NAME
        if not _entry_exists(self.home, _TRASH_NAME) or not _entry_exists(
            trash, _RESERVATIONS_NAME
        ):
            return None
        with (
                self._trash_directories(token, create=False) as (
                    _trash_fd, reservations_fd, txns_fd
                ),
                _ChargedScan(reservations_fd, budget.charge) as entries,
            ):
                    for entry in entries:
                        if entry.name.startswith("."):
                            continue
                        if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                            raise TransactionError("unsafe retention reservation")
                        reservation = _read_validated_json(
                            reservations_fd, entry.name,
                            validate_retention_reservation,
                        )
                        return self._recover_reservation(
                            token, reservations_fd, txns_fd, entry.name, reservation, budget
                        )
        return None

    def _recover_reservation(
        self, token: CoordinatorToken, reservations_fd: int, txns_fd: int, name: str,
        reservation: dict, budget: _Budget,
    ) -> TransactionOutcome:
        txid = _validated_reservation_name(name, reservation)
        if txns_fd is None:
            self._delete(token, reservations_fd, name)
            return TransactionOutcome(
                True, session_id=reservation["session_id"], completed=True
            )
        try:
            txn_fd = os.open(
                txid, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=txns_fd
            )
        except FileNotFoundError:
            self._delete(token, reservations_fd, name)
            return TransactionOutcome(
                True, session_id=reservation["session_id"], completed=True
            )
        try:
            try:
                tree_fd = os.open(
                    _TREE_NAME, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=txn_fd,
                )
            except FileNotFoundError:
                return self._recover_missing_tree(
                    token, reservations_fd, txns_fd, txn_fd, name, reservation
                )
            try:
                info = os.fstat(tree_fd)
                if (info.st_dev, info.st_ino) != (
                    reservation["device"], reservation["inode"]
                ):
                    raise TransactionError("retention trash identity mismatch")
                manifest = _read_optional_validated_json(
                    txn_fd, _MANIFEST_NAME, validate_retention_manifest
                )
                manifest_missing = manifest is None
                if manifest_missing:
                    descendants, retained_bytes = _scan_quarantined_tree(
                        tree_fd, reservation["session_id"], budget
                    )
                    manifest = {
                        **_manifest_from_reservation(reservation),
                        "descendants": list(descendants),
                        "bytes": retained_bytes,
                        "generation": read_reference_generation(self.home),
                    }
            finally:
                os.close(tree_fd)
            if manifest_missing:
                self._publish(token, txn_fd, _MANIFEST_NAME, manifest, validate_retention_manifest)
                return TransactionOutcome(True, session_id=reservation["session_id"])
            _match_manifest(reservation, manifest)
            return self._advance_manifest(
                token, reservations_fd, txns_fd, txn_fd, name, manifest, budget
            )
        finally:
            os.close(txn_fd)

    def _recover_missing_tree(
        self, token, reservations_fd, txns_fd, txn_fd, name, reservation
    ) -> TransactionOutcome:
        manifest = _read_optional_validated_json(
            txn_fd, _MANIFEST_NAME, validate_retention_manifest
        )
        if manifest is None:
            return self._finish_empty_transaction(
                token, reservations_fd, txns_fd, txn_fd, name, reservation
            )
        _match_manifest(reservation, manifest)
        if manifest["stage"] == "removing":
            self._publish(token,
                txn_fd,
                _MANIFEST_NAME,
                {**manifest, "stage": "removed"},
                validate_retention_manifest,
            )
            return TransactionOutcome(True, session_id=reservation["session_id"])
        if manifest["stage"] != "removed":
            raise TransactionError("retention tree disappeared before removal")
        self._delete(token, txn_fd, _MANIFEST_NAME)
        return self._finish_empty_transaction(
            token, reservations_fd, txns_fd, txn_fd, name, reservation
        )

    def _finish_empty_transaction(
        self, token, reservations_fd, txns_fd, txn_fd, name, reservation
    ) -> TransactionOutcome:
        self._mark_changed()
        completed = _remove_empty_transaction(
            token, txns_fd, txn_fd, reservation["transaction_id"]
        )
        if completed:
            self._delete(token, reservations_fd, name)
        return TransactionOutcome(
            True, session_id=reservation["session_id"], completed=completed
        )

    def _start_one(
        self, token: CoordinatorToken, days: int, preview: dict | None, verify: CandidateVerifier
    ) -> TransactionOutcome:
        token.require_active()
        arm = self._read_arm()
        if arm is None or preview is None:
            return TransactionOutcome(False)
        if preview.get("days") != days:
            return TransactionOutcome(False, "retention arm does not match current preview")
        if not preview.get("root_ids"):
            return TransactionOutcome(False)
        session_id = preview["root_ids"][0]
        try:
            with (
                SessionReferenceGate(self.home, self.lease).exclusive(),
                verify(session_id, days) as candidate,
            ):
                reservation = self._reserve_candidate(token, candidate)
            attempt = try_owned_publication_attempt(
                self.home, self.lease, session_id, reserved_session=True,
            )
            if attempt is None:
                # No lower-ranked locks are held. Recovery can discard this
                # reservation with no tree on the next pass.
                raise TransactionYield
            with attempt, verify(session_id, days, reserved=True) as current:
                if (current.device, current.inode) != (candidate.device, candidate.inode):
                    raise CandidateRejected("session changed after retention reservation")
                self._quarantine_reserved(token, current, reservation)
        except CandidateRejected as exc:
            return TransactionOutcome(False, _bounded(str(exc)), session_id)
        return TransactionOutcome(True, session_id=session_id)

    def _reserve_candidate(self, token: CoordinatorToken, candidate: Candidate) -> dict:
        session_id = candidate.session_id
        home_fd = _open_home(self.home)
        try:
            with child_directory(home_fd, "sessions") as sessions_fd, child_directory(sessions_fd, session_id) as root_fd:
                if has_watch_references(self.lease, root_fd, session_id):
                    raise CandidateRejected("session is referenced by an active watch")
        finally:
            os.close(home_fd)
        txid = uuid.uuid4().hex
        reservation = {
            "schema_version": 1,
            "session_id": session_id,
            "transaction_id": txid,
            "source_path": f"sessions/{session_id}",
            "trash_path": f"session-trash/transactions/{txid}/tree",
            "device": candidate.device,
            "inode": candidate.inode,
        }
        validate_retention_reservation(reservation)
        with self._trash_directories(token, create=True) as (_, reservations_fd, txns_fd):
            token.require_active()
            self._mark_changed()
            os.mkdir(txid, mode=0o700, dir_fd=txns_fd)
            os.fsync(txns_fd)
            self._publish(
                token, reservations_fd, f"{session_id}.json", reservation,
                validate_retention_reservation,
            )
        return reservation

    def _quarantine_reserved(self, token: CoordinatorToken, candidate: Candidate, reservation: dict):
        token.require_active()
        session_id = candidate.session_id
        with self._trash_directories(token, create=False) as (trash_fd, reservations_fd, txns_fd):
            name = f"{session_id}.json"
            if _read_validated_json(reservations_fd, name, validate_retention_reservation) != reservation:
                raise CandidateRejected("retention reservation changed before quarantine")
            with child_directory(txns_fd, reservation["transaction_id"]) as txn_fd:
                home_fd = _open_home(self.home)
                try:
                    with child_directory(home_fd, "sessions") as sessions_fd:
                        with child_directory(sessions_fd, session_id) as root_fd:
                            if has_watch_references(self.lease, root_fd, session_id):
                                raise CandidateRejected("session is referenced by an active watch")
                        self._move_to_trash(token, session_id, txn_fd, sessions_fd)
                        os.fsync(sessions_fd)
                        os.fsync(txn_fd)
                finally:
                    os.close(home_fd)
                manifest = {
                    **_manifest_from_reservation(reservation),
                    "descendants": list(candidate.descendants),
                    "bytes": candidate.bytes,
                    "generation": candidate.generation,
                }
                self._publish(token, txn_fd, _MANIFEST_NAME, manifest, validate_retention_manifest)
            os.fsync(trash_fd)

    def _advance_manifest(
        self, token, reservations_fd, txns_fd, txn_fd, reservation_name,
        manifest, budget,
    ) -> TransactionOutcome:
        session_id = manifest["session_id"]
        if _entry_exists(self.home / "sessions", session_id):
            if manifest["stage"] != "id_republished":
                manifest = {**manifest, "stage": "id_republished"}
                self._publish(token, txn_fd, _MANIFEST_NAME, manifest, validate_retention_manifest)
            return TransactionOutcome(False, "id_republished", session_id)
        stages = ("quarantined", "projects", "inbox", "attention", "indexes")
        if manifest["stage"] in stages:
            self._cleanup_stage(manifest["stage"], manifest, budget)
            following = (
                stages[stages.index(manifest["stage"]) + 1]
                if manifest["stage"] != "indexes"
                else "references-clean"
            )
            manifest = {**manifest, "stage": following}
            self._publish(token,
                txn_fd, _MANIFEST_NAME, manifest, validate_retention_manifest
            )
            return TransactionOutcome(True, session_id=session_id)
        if manifest["stage"] == "references-clean":
            manifest = {**manifest, "stage": "removing"}
            self._publish(token, txn_fd, _MANIFEST_NAME, manifest, validate_retention_manifest)
            return TransactionOutcome(True, session_id=session_id)
        if manifest["stage"] == "removing":
            if not self._remove_tree_step(token, txn_fd, manifest, budget):
                return TransactionOutcome(True, session_id=session_id)
            manifest = {**manifest, "stage": "removed"}
            self._publish(token, txn_fd, _MANIFEST_NAME, manifest, validate_retention_manifest)
            return TransactionOutcome(True, session_id=session_id)
        if manifest["stage"] == "removed":
            self._delete(token, txn_fd, _MANIFEST_NAME)
            if not _remove_empty_transaction(
                token, txns_fd, txn_fd, manifest["transaction_id"]
            ):
                raise TransactionError("retention transaction directory is not empty")
            self._delete(token, reservations_fd, reservation_name)
            return TransactionOutcome(True, session_id=session_id, completed=True)
        return TransactionOutcome(False, "retention transaction is blocked", session_id)

    def _project_registry(self) -> ProjectRegistry:
        state = available_project_registry(
            self.home / "projects", _storage_lease=self.lease
        )
        if state.registry is None:
            raise ProjectRegistryError("project registry is unavailable")
        return state.registry

    def _cleanup_stage(self, stage: str, manifest: dict, budget: _Budget) -> None:
        self._mark_changed()
        candidate_ids = (manifest["session_id"], *manifest["descendants"])
        budget.charge()
        registry = self._project_registry()
        try:
            if stage == "quarantined":
                registry.remove_session_links(
                    self.project_ids, candidate_ids, charge=budget.charge
                )
            elif stage == "projects":
                ProjectInbox(
                    registry, sessions_root=self.home / "sessions"
                ).remove_terminal_session_references(
                    self.project_ids, candidate_ids, charge=budget.charge
                )
            elif stage == "inbox":
                remove_fork_session_links(
                    self.home / "sessions",
                    candidate_ids,
                    writer_epoch=self.lease.observed_epoch,
                    charge=budget.charge,
                )
                remove_attention_source_links(
                    self.home / "sessions", candidate_ids, charge=budget.charge
                )
            elif stage == "attention":
                remove_indexed_sessions(
                    registry.root,
                    self.project_ids,
                    candidate_ids,
                    charge=budget.charge,
                )
            elif stage != "indexes":
                raise TransactionError("unknown retention cleanup stage")
        except (
            InboxError,
            ProjectRegistryError,
            TranscriptIndexError,
            TypeError,
            ValueError,
        ) as exc:
            raise TransactionError(str(exc)) from exc

    def _remove_tree_step(self, token: CoordinatorToken, txn_fd: int, manifest: dict, budget: _Budget) -> bool:
        home_fd = _open_home(self.home)
        try:
            state = _read_optional_validated_json(
                home_fd, _STATE_NAME, validate_retention_state
            )
        finally:
            os.close(home_fd)
        if not _state_matches_manifest(state, manifest):
            state = _removal_state(manifest, state["preview"] if state is not None else None)
        frontier = [tuple(path) for path in state["frontier"]]
        if not frontier:
            return True
        path = frontier[-1]
        try:
            directory_fd = _descend(txn_fd, (_TREE_NAME, *path))
        except FileNotFoundError:
            frontier.pop()
            self._publish_state(token, {**state, "frontier": [list(p) for p in frontier]})
            return not frontier
        try:
            first = _first_entry(directory_fd, budget)
            if first is not None:
                self._remove_tree_entry(token, directory_fd, path, first, state, frontier)
                return False
        finally:
            os.close(directory_fd)
        _remove_empty_tree_directory(token, txn_fd, path)
        frontier.pop()
        self._publish_state(token, {**state, "frontier": [list(p) for p in frontier]})
        return not frontier

    def _remove_tree_entry(self, token: CoordinatorToken, directory_fd, path, entry, state, frontier) -> None:
        info = entry.stat(follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            if len(path) >= _MAX_DEPTH:
                raise TransactionError("retention trash is too deep")
            frontier.append((*path, entry.name))
            self._publish_state(token, {**state, "frontier": [list(p) for p in frontier]})
            return
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise TransactionError("unsafe retention trash entry")
        self._publish_state(token, state)
        self._unlink_tree_entry(token, directory_fd, entry.name)
        os.fsync(directory_fd)

    def _unlink_tree_entry(self, token: CoordinatorToken, directory_fd: int, name: str) -> None:
        token.require_active()
        self._mark_changed()
        os.unlink(name, dir_fd=directory_fd)

    def _move_to_trash(self, token: CoordinatorToken, session_id: str, txn_fd: int, sessions_fd: int) -> None:
        from ..fleet_board import discard_board

        token.require_active()
        self._mark_changed()
        os.rename(session_id, _TREE_NAME, src_dir_fd=sessions_fd, dst_dir_fd=txn_fd)
        # The root's board is a home-level derived cache, never part of the trash tree.
        discard_board(self.home / "sessions", session_id)

    def _read_arm(self) -> dict | None:
        home_fd = _open_home(self.home)
        try:
            return _read_optional_validated_json(home_fd, _ARM_NAME, validate_retention_arm)
        finally:
            os.close(home_fd)

    def _delete(self, token: CoordinatorToken, directory_fd, name) -> None:
        token.require_active()
        self._mark_changed()
        self.lease.delete(directory_fd, name)

    def _publish(self, token: CoordinatorToken, directory_fd, name, payload, validate) -> None:
        token.require_active()
        self._mark_changed()
        validate(payload)
        self.lease.publish_json(
            directory_fd, name, mapping_mutations(payload),
            lambda fd, filename, data: atomic_publish_file(fd, filename, data),
            initial={},
        )

    def _publish_state(self, token: CoordinatorToken, state: dict) -> None:
        token.require_active()
        self._mark_changed()
        validate_retention_state(state)
        home_fd = _open_home(self.home)
        try:
            self._publish(token, home_fd, _STATE_NAME, state, validate_retention_state)
        finally:
            os.close(home_fd)

    def _trash_directories(self, token: CoordinatorToken, *, create: bool):
        stack = ExitStack()
        try:
            home_fd = _open_home(self.home)
            stack.callback(os.close, home_fd)
            trash_fd = stack.enter_context(
                _durable_child_directory(token, home_fd, _TRASH_NAME, create=create)
            )
            reservations_fd = stack.enter_context(
                _durable_child_directory(token, trash_fd, _RESERVATIONS_NAME, create=create)
            )
            try:
                txns_fd = stack.enter_context(
                    _durable_child_directory(
                        token, trash_fd, _TRANSACTIONS_NAME, create=create
                    )
                )
            except FileNotFoundError:
                txns_fd = None
            return _StackedDirectories(stack, trash_fd, reservations_fd, txns_fd)
        except BaseException:
            stack.close()
            raise


class _StackedDirectories:
    def __init__(self, stack, trash_fd, reservations_fd, txns_fd):
        self.stack = stack
        self.value = (trash_fd, reservations_fd, txns_fd)

    def __enter__(self):
        return self.value

    def __exit__(self, *exc):
        self.stack.close()


def _open_home(home: Path) -> int:
    return os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


@contextmanager
def _durable_child_directory(token: CoordinatorToken, parent_fd: int, name: str, *, create: bool):
    existed = True
    if create:
        try:
            token.require_active()
            os.mkdir(name, mode=0o700, dir_fd=parent_fd)
        except FileExistsError:
            pass
        else:
            existed = False
    with child_directory(parent_fd, name) as directory_fd:
        if not existed:
            os.fsync(parent_fd)
        yield directory_fd


def _entry_exists(parent: Path, name: str) -> bool:
    try:
        parent_fd = _open_home(parent)
    except FileNotFoundError:
        return False
    try:
        try:
            os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        return True
    finally:
        os.close(parent_fd)


def _component(value: str, what: str) -> None:
    if not value or value in {".", ".."} or "/" in value or "\x00" in value:
        raise TransactionError(f"invalid retention {what}")


def _hex_id(value: str, what: str) -> None:
    if len(value) != 32 or any(character not in "0123456789abcdef" for character in value):
        raise TransactionError(f"invalid retention {what}")


def _read_validated_json(directory_fd, name, validate) -> dict:
    value = _read_optional_validated_json(directory_fd, name, validate)
    if value is None:
        raise TransactionError(f"missing retention record: {name}")
    return value


def _read_optional_validated_json(directory_fd, name, validate) -> dict | None:
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
    except FileNotFoundError:
        return None
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_size > _MAX_JSON_BYTES
        ):
            raise TransactionError(f"unsafe retention record: {name}")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            value = json.load(stream)
    except (OSError, ValueError) as exc:
        raise TransactionError(f"malformed retention record: {name}") from exc
    finally:
        if fd != -1:
            os.close(fd)
    if type(value) is not dict:
        raise TransactionError(f"malformed retention record: {name}")
    try:
        validate(value)
    except StorageFormatError as exc:
        raise TransactionError(f"malformed retention record: {name}") from exc
    return value


def _validated_reservation_name(name: str, reservation: dict) -> str:
    session_id = reservation["session_id"]
    txid = reservation["transaction_id"]
    if name != f"{session_id}.json":
        raise TransactionError("retention reservation name mismatch")
    _hex_id(txid, "transaction id")
    _component(session_id, "session id")
    if reservation["source_path"] != f"sessions/{session_id}":
        raise TransactionError("retention reservation source mismatch")
    if reservation["trash_path"] != f"session-trash/transactions/{txid}/tree":
        raise TransactionError("retention reservation trash mismatch")
    return txid


def _manifest_from_reservation(reservation: dict) -> dict:
    return {
        "schema_version": 1,
        "session_id": reservation["session_id"],
        "transaction_id": reservation["transaction_id"],
        "device": reservation["device"],
        "inode": reservation["inode"],
        "descendants": [],
        "bytes": 0,
        "stage": "quarantined",
        "generation": 0,
    }


def _scan_quarantined_tree(
    tree_fd: int,
    root_id: str,
    budget: _Budget,
    path: tuple[str, ...] = (),
) -> tuple[tuple[str, ...], int]:
    """Rebuild the manifest evidence lost by a crash before publication."""
    if len(path) > _MAX_DEPTH:
        raise TransactionError("retention trash is too deep")
    descendants = []
    retained_bytes = 0
    with _ChargedScan(tree_fd, budget.charge) as entries:
        for entry in entries:
            nested, nested_bytes = _scan_quarantined_entry(
                tree_fd, entry, root_id, budget, path
            )
            descendants.extend(nested)
            retained_bytes += nested_bytes
    return tuple(sorted(descendants)), retained_bytes


def _scan_quarantined_entry(tree_fd, entry, root_id, budget, path):
    info = entry.stat(follow_symlinks=False)
    if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
        return (), info.st_size
    if not stat.S_ISDIR(info.st_mode):
        raise TransactionError("unsafe retention trash entry")
    child_path = (*path, entry.name)
    child_fd = os.open(
        entry.name,
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
        dir_fd=tree_fd,
    )
    try:
        descendants, retained_bytes = _scan_quarantined_tree(
            child_fd, root_id, budget, child_path
        )
    finally:
        os.close(child_fd)
    if path and path[-1] == "agents":
        child_id = ":".join(part for part in child_path if part != "agents")
        descendants = (*descendants, f"{root_id}:{child_id}")
    return descendants, retained_bytes


def _match_manifest(reservation: dict, manifest: dict) -> None:
    for name in ("session_id", "transaction_id", "device", "inode"):
        if reservation[name] != manifest[name]:
            raise TransactionError("retention manifest does not match reservation")


def _state_matches_manifest(state: dict | None, manifest: dict) -> bool:
    return state is not None and all(
        (
            state.get("phase") == "removing",
            state.get("root_id") == manifest["session_id"],
            state.get("device") == manifest["device"],
            state.get("inode") == manifest["inode"],
            state.get("lease_epoch") == manifest["transaction_id"],
        )
    )


def _removal_state(manifest: dict, preview: dict | None) -> dict:
    return {
        "root_id": manifest["session_id"], "device": manifest["device"],
        "inode": manifest["inode"], "cutoff": "0", "walk_started_at": "0",
        "lease_epoch": manifest["transaction_id"], "frontier": [[]],
        "completed_directories": [], "max_activity": 0, "bytes": manifest["bytes"],
        "descendant_ids": list(manifest["descendants"]), "entry_count": 0,
        "reference_cursor": {}, "start_generation": manifest["generation"],
        "references": {}, "phase": "removing", "preview": preview,
    }


def _first_entry(directory_fd: int, budget: _Budget):
    with _ChargedScan(directory_fd, budget.charge) as entries:
        return next(entries, None)


def _remove_empty_tree_directory(token: CoordinatorToken, txn_fd: int, path: tuple[str, ...]) -> None:
    token.require_active()
    if not path:
        os.rmdir(_TREE_NAME, dir_fd=txn_fd)
        os.fsync(txn_fd)
        return
    parent_fd = _descend(txn_fd, (_TREE_NAME, *path[:-1]))
    try:
        os.rmdir(path[-1], dir_fd=parent_fd)
        os.fsync(parent_fd)
    finally:
        os.close(parent_fd)


def _descend(parent_fd: int, components: tuple[str, ...]) -> int:
    fd = os.dup(parent_fd)
    try:
        for component in components:
            next_fd = os.open(
                component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=fd,
            )
            os.close(fd)
            fd = next_fd
        return fd
    except BaseException:
        os.close(fd)
        raise


def _remove_empty_transaction(token: CoordinatorToken, txns_fd: int, txn_fd: int, txid: str) -> bool:
    token.require_active()
    try:
        os.rmdir(txid, dir_fd=txns_fd)
    except OSError as exc:
        if exc.errno in {errno.ENOTEMPTY, errno.EEXIST}:
            return False
        raise
    os.fsync(txns_fd)
    return True


def _bounded(message: str) -> str:
    return message[:120]
