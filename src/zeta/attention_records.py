"""Atomic session-local storage for user attention requests."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import stat
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from .storage_format import (
    FEATURE_EPOCHS,
    StorageFeature,
    feature_enabled,
    require_closed_variant,
)

# merge-resolution: src/zeta/attention_records.py constant ATTENTION_KIND_EPOCH -> owned by FEATURE_EPOCHS[StorageFeature.ATTENTION_KINDS]
AttentionKind = Literal["decision", "answer", "decided", "deferred"]
AttentionReason = Literal[
    "unreadable",
    "invalid_name",
    "invalid_json",
    "invalid_schema",
    "id_mismatch",
    "too_large",
]

from .core.session_files import (
    SessionFileTooLarge,
    child_directory,
    open_session_file,
    read_session_file,
    session_directory,
    write_session_file,
)
from .storage_format import reject_unknown_keys, verify

_MAX_RECORD_BYTES = 256 * 1024
_MAX_BROKEN_ID_CHARS = 160


def observed_epoch_for_session(session_dir: Path) -> int:
    return verify(Path(session_dir).parent.parent).writer_epoch


def _safe_broken_id(filename: str) -> str:
    rendered = "".join(
        character if character.isprintable() else "�" for character in filename
    )
    if len(rendered) <= _MAX_BROKEN_ID_CHARS:
        return rendered
    return rendered[: _MAX_BROKEN_ID_CHARS - 3] + "..."


@dataclass(frozen=True, slots=True)
class Missing:
    pass


@dataclass(frozen=True, slots=True)
class Loaded:
    value: AttentionRecord


@dataclass(frozen=True, slots=True)
class Broken:
    id: str
    path: str
    reason: AttentionReason
    recoverability: str
    bytes: bytes


RecordState = Missing | Loaded | Broken


def broken_record_refusal(record: Broken) -> str:
    return (
        f"attention record {record.id} is broken ({record.reason}); "
        f"repair {record.path} before replying"
    )


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


MAX_UNVERIFIED_REPLIES = 5
# New requests only; stored records keep whatever bounds their writer had.
MAX_ASK_CHARS = 160
MAX_WHY_CHARS = 600
# Calls that still use the old title/recommendation names keep the old bounds.
_LEGACY_MAX_WHY_CHARS = 32_000
_MAX_RECOMMENDATION_CHARS = 8_000


# A reply's own bound; closing an item stores it as the decision.
MAX_REPLY_BYTES = 32_000
# Every character a reply may hold can encode to six JSON bytes (``\\u0001``).
_WORST_REPLY = "\x01" * MAX_REPLY_BYTES
_WORST_TEXT = "x" * 64


def call_attention_id(session_id: str, tool_call_id: str) -> str:
    """The item id of one tool call: a replay of the call finds its item, a new call gets a new one."""
    return hashlib.sha256(f"request_attention\0{session_id}\0{tool_call_id}".encode()).hexdigest()[:32]


def require_closable(record: AttentionRecord, decision: str | None, resolved_by: ResolvedBy | None) -> None:
    """Refuse, before any reply is sent, a closure the reader would reject."""
    encode_record(replace(record, status="resolved", resolved_at=_now(), decision=decision, resolved_by=resolved_by))


def _require_reply_room(record: AttentionRecord) -> None:
    """A new item keeps room for the largest valid reply, fork link, and reply metadata."""
    worst = UnverifiedReply("0" * 32, "inbox", _WORST_TEXT, _WORST_TEXT, _WORST_TEXT)
    closed = replace(
        record, fork_session_id="f" * 32,
        unverified_replies=(worst,) * MAX_UNVERIFIED_REPLIES if record.kind == "decision" else (),
    )
    try:
        require_closable(closed, _WORST_REPLY, ResolvedBy("0" * 32, _WORST_TEXT, _WORST_TEXT))
    except ValueError:
        raise ValueError(
            "attention item is too large: options, why, and ask must leave room for a "
            f"{MAX_REPLY_BYTES}-byte reply within {_MAX_RECORD_BYTES} stored bytes"
        ) from None


def _single_line(value: str) -> str:
    """Fold whitespace runs to one space and drop other control characters."""
    return "".join(character for character in " ".join(value.split()) if character.isprintable())


def _one_line(value: object, name: str) -> str:
    text = value.strip() if isinstance(value, str) else ""
    if not text or len(text) > MAX_ASK_CHARS or not text.isprintable():
        raise ValueError(f"{name} must be one nonempty line of at most {MAX_ASK_CHARS} characters")
    return text


def _is_hex_id(value: object) -> bool:
    return isinstance(value, str) and len(value) == 32 and all(
        character in "0123456789abcdef" for character in value
    )


def _nonempty_texts(value: dict[str, Any], names: tuple[str, ...]) -> None:
    if any(not isinstance(value.get(name), str) or not value[name] for name in names):
        raise ValueError("invalid attention reply origin")


@dataclass(frozen=True, slots=True)
class ResolvedBy:
    """The user inbox message that closed an item."""

    message_id: str
    from_project: str
    from_session: str

    @classmethod
    def from_dict(cls, value: object) -> ResolvedBy:
        if not isinstance(value, dict):
            raise TypeError("resolved_by must be an object")
        reject_unknown_keys(value, "attention_resolved_by")
        _nonempty_texts(value, ("from_project", "from_session"))
        if not _is_hex_id(value.get("message_id")):
            raise ValueError("invalid resolved_by message id")
        return cls(value["message_id"], value["from_project"], value["from_session"])

    def to_dict(self) -> dict[str, str]:
        return {
            "message_id": self.message_id,
            "from_project": self.from_project,
            "from_session": self.from_session,
        }


@dataclass(frozen=True, slots=True)
class UnverifiedReply:
    """Metadata of a reply that named an item but could not close it; no body or title."""

    message_id: str
    via: str
    from_project: str
    from_session: str
    received_at: str

    @classmethod
    def from_dict(cls, value: object) -> UnverifiedReply:
        if not isinstance(value, dict):
            raise TypeError("an unverified reply must be an object")
        reject_unknown_keys(value, "attention_unverified_reply")
        _nonempty_texts(value, ("from_project", "from_session", "received_at"))
        require_closed_variant("attention.unverified_via", value.get("via"))
        if not _is_hex_id(value.get("message_id")):
            raise ValueError("invalid unverified reply message id")
        return cls(
            value["message_id"], value["via"], value["from_project"],
            value["from_session"], value["received_at"],
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "message_id": self.message_id,
            "via": self.via,
            "from_project": self.from_project,
            "from_session": self.from_session,
            "received_at": self.received_at,
        }


@dataclass(frozen=True, slots=True)
class AttentionRecord:
    id: str
    created_at: str
    session_id: str
    project_id: str | None
    entry_id: str | None
    entry_seq: int | None
    lane: str
    title: str
    why: str
    options: tuple[str, ...]
    recommendation: str | None
    status: str
    resolved_at: str | None = None
    fork_session_id: str | None = None
    decision: str | None = None
    kind: AttentionKind = "decision"
    resolved_by: ResolvedBy | None = None
    unverified_replies: tuple[UnverifiedReply, ...] = ()
    # index into options of the choice the agent takes without an answer; recommendation
    # stays free-text advice and never implies a default
    default: int | None = None

    @property
    def requires_action(self) -> bool:
        return self.kind in {"decision", "deferred"}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> AttentionRecord:
        reject_unknown_keys(value, "attention_record")
        allowed = set(cls.__dataclass_fields__)
        if not set(value).issubset(allowed):
            raise ValueError("unknown attention record fields")
        normalized = dict(value)
        normalized["kind"] = value.get("kind", "decision")
        require_closed_variant("attention.kind", normalized["kind"])
        normalized["options"] = tuple(value.get("options", ()))
        if "resolved_by" in value:
            normalized["resolved_by"] = ResolvedBy.from_dict(value["resolved_by"])
        if "unverified_replies" in value:
            replies = value["unverified_replies"]
            if not isinstance(replies, list) or not replies or len(replies) > MAX_UNVERIFIED_REPLIES:
                raise ValueError("unverified_replies must hold 1 to 5 entries")
            normalized["unverified_replies"] = tuple(UnverifiedReply.from_dict(item) for item in replies)
        record = cls(**normalized)
        try:
            created_at = datetime.fromisoformat(record.created_at)
        except (TypeError, ValueError):
            created_at = None
        if (
            created_at is None
            or created_at.tzinfo is None
            or not isinstance(record.id, str)
            or len(record.id) != 32
            or any(ch not in "0123456789abcdef" for ch in record.id)
            or record.status not in {"open", "resolved"}
            or not isinstance(record.title, str)
            or not record.title
            or not isinstance(record.why, str)
            or not record.why
            or any(
                not isinstance(option, str) or not option for option in record.options
            )
            or not (
                record.recommendation is None
                or isinstance(record.recommendation, str)
            )
            or (
                record.default is not None
                and (
                    type(record.default) is not int
                    or record.kind != "decision"
                    or not 0 <= record.default < len(record.options)
                )
            )
        ):
            raise ValueError("invalid attention record")
        return record

    def state_row(self, *, card: bool = False) -> dict[str, Any]:
        """``card`` adds what a decision card shows: options and default before why."""
        from .state_snapshot import timestamp_ns

        row: dict[str, Any] = {
            "attention_id": self.id, "project_id": self.project_id, "session_id": self.session_id,
            "kind": self.kind, "requires_action": self.requires_action,
            "status": "open" if self.status == "open" else "done",
            "title": self.title, "created_ns": timestamp_ns(self.created_at),
            "updated_ns": timestamp_ns(self.resolved_at or self.created_at),
        }
        if self.resolved_by is not None:
            row["resolved_by"] = self.resolved_by.to_dict()
        if self.unverified_replies:
            row["unverified_replies"] = [item.to_dict() for item in self.unverified_replies]
        if card:
            row.update(
                options=list(self.options), default=self.default,
                recommendation=self.recommendation, why=self.why,
            )
        return row

    def to_dict(self) -> dict[str, Any]:
        result = {
            "id": self.id,
            "created_at": self.created_at,
            "session_id": self.session_id,
            "project_id": self.project_id,
            "entry_id": self.entry_id,
            "entry_seq": self.entry_seq,
            "lane": self.lane,
            "title": self.title,
            "why": self.why,
            "options": list(self.options),
            "recommendation": self.recommendation,
            "status": self.status,
            "resolved_at": self.resolved_at,
            "fork_session_id": self.fork_session_id,
            "decision": self.decision,
        }
        if self.kind != "decision":
            result["kind"] = self.kind
        if self.resolved_by is not None:
            result["resolved_by"] = self.resolved_by.to_dict()
        if self.unverified_replies:
            result["unverified_replies"] = [item.to_dict() for item in self.unverified_replies]
        if self.default is not None:
            result["default"] = self.default
        return result

    @property
    def has_message_reply_keys(self) -> bool:
        return self.resolved_by is not None or bool(self.unverified_replies)


class AttentionStore:
    """Own attention records behind one small session-local interface."""

    def __init__(self, session_dir: Path, *, writer_epoch: int):
        self.session_dir = Path(session_dir)
        self.writer_epoch = writer_epoch
        self.directory = self.session_dir / "attention"

    def request(
        self,
        *,
        session_id: str,
        project_id: str | None,
        entry_id: str | None,
        entry_seq: int | None,
        title: str,
        why: str,
        options: list[str] | tuple[str, ...] = (),
        recommendation: str | None = None,
        default: str | None = None,
        lane: str = "orchestrator",
        kind: AttentionKind = "decision",
        legacy: bool = False,
        attention_id: str | None = None,
    ) -> AttentionRecord:
        """Store one request; ``attention_id`` (from :func:`call_attention_id`) makes a replay
        of the same call return its stored item, open or resolved, once it is durable.

        ``title`` holds the one-line ask; ``default`` names one of ``options`` and is stored as
        its index; ``recommendation`` is free-text advice. ``legacy`` accepts a call made with
        the old title/recommendation names: the title folds to one line and why keeps its old bound.
        """
        require_closed_variant("attention.kind", kind)
        if kind != "decision" and not feature_enabled(
            self.writer_epoch, StorageFeature.ATTENTION_KINDS
        ):
            required_epoch = FEATURE_EPOCHS[StorageFeature.ATTENTION_KINDS]
            raise ValueError(
                "non-decision attention kinds require the one-way shared cutover: "
                f"zeta storage-format advance --expected-epoch {self.writer_epoch} "
                f"--target-epoch {required_epoch}"
            )
        if kind != "decision" and (options or recommendation is not None or default is not None):
            raise ValueError(
                "non-decision attention kinds cannot have options, a default, or a recommendation"
            )
        ask = _one_line(_single_line(title) if legacy and isinstance(title, str) else title, "ask")
        why = why.strip() if isinstance(why, str) else ""
        why_limit = _LEGACY_MAX_WHY_CHARS if legacy else MAX_WHY_CHARS
        if not why or len(why) > why_limit:
            raise ValueError(f"why must be nonempty and at most {why_limit} characters")
        options = tuple(item.strip() if isinstance(item, str) else "" for item in options)
        if len(options) > 20 or any(not item or len(item) > 2_000 for item in options):
            raise ValueError("options must be 1 to 20 nonempty texts of at most 2000 characters")
        if recommendation is not None:
            recommendation = recommendation.strip() if isinstance(recommendation, str) else ""
            if not recommendation or len(recommendation) > _MAX_RECOMMENDATION_CHARS:
                raise ValueError(
                    f"recommendation must be nonempty and at most {_MAX_RECOMMENDATION_CHARS} characters"
                )
        default_index = None
        if default is not None:
            selected = default.strip() if isinstance(default, str) else None
            if selected not in options:
                raise ValueError("default must equal one of the options")
            if not feature_enabled(self.writer_epoch, StorageFeature.ATTENTION_DEFAULT):
                raise ValueError(
                    "a default needs a newer storage epoch; omit default, or run "
                    f"zeta storage-format advance --expected-epoch {self.writer_epoch} "
                    f"--target-epoch {FEATURE_EPOCHS[StorageFeature.ATTENTION_DEFAULT]}"
                )
            default_index = options.index(selected)
        if attention_id is not None:
            _check_id(attention_id)
        record = AttentionRecord(
            id=attention_id or uuid.uuid4().hex,
            created_at=_now(),
            session_id=session_id,
            project_id=project_id,
            entry_id=entry_id,
            entry_seq=entry_seq,
            lane=lane,
            title=ask,
            why=why,
            options=options,
            recommendation=recommendation,
            status="open",
            kind=kind,
            default=default_index,
        )
        self._check_epoch(record)
        _require_reply_room(record)
        with self._resolution_lock(create=True) as attention_fd:
            if attention_id is not None:
                try:
                    existing = self._read_at(attention_fd, attention_id)
                except FileNotFoundError:
                    pass
                else:
                    # an earlier run may have failed after its rename: sync before reporting
                    _sync_record(attention_fd, attention_id)
                    return existing
            self._write_at(attention_fd, record)
        return record

    def _broken(
        self,
        path: Path,
        reason: AttentionReason,
        raw: bytes = b"",
        *,
        record_id: str | None = None,
    ) -> Broken:
        return Broken(
            path.stem if record_id is None else record_id,
            self._relative_path(path),
            reason,
            "manual repair",
            raw,
        )

    def record_state(self, attention_id: str) -> RecordState:
        if not _is_hex_id(attention_id):
            raise ValueError("invalid attention id")
        path = self.directory / f"{attention_id}.json"
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return Missing()
        except OSError:
            return self._broken(path, "unreadable")
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                os.close(fd)
                return self._broken(path, "unreadable")
            with os.fdopen(fd, "rb") as stream:
                raw = stream.read(_MAX_RECORD_BYTES + 1)
        except OSError:
            return self._broken(path, "unreadable")
        try:
            if len(raw) > _MAX_RECORD_BYTES:
                raise ValueError("too large")
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise TypeError("not an object")
            record = AttentionRecord.from_dict(value)
            if record.id != attention_id:
                raise LookupError("id mismatch")
            return Loaded(record)
        except json.JSONDecodeError:
            reason = "invalid_json"
        except TypeError:
            reason = "invalid_schema"
        except LookupError:
            reason = "id_mismatch"
        except ValueError as exc:
            reason = "too_large" if str(exc) == "too large" else "invalid_schema"
        return self._broken(path, reason, raw)

    def _check_epoch(self, record: AttentionRecord) -> None:
        # Only a writer at the feature epoch stores these keys, so a home below
        # it never holds them; readers need no epoch.
        if record.has_message_reply_keys and not feature_enabled(
            self.writer_epoch, StorageFeature.ATTENTION_MESSAGE_REPLY
        ):
            raise ValueError("attention reply origin needs a newer storage epoch")
        if record.default is not None and not feature_enabled(
            self.writer_epoch, StorageFeature.ATTENTION_DEFAULT
        ):
            raise ValueError("an attention default needs a newer storage epoch")

    def _relative_path(self, path: Path) -> str:
        return path.relative_to(self.session_dir).as_posix()

    def get(self, attention_id: str) -> AttentionRecord:
        state = self.record_state(attention_id)
        if isinstance(state, Loaded):
            return state.value
        if isinstance(state, Missing):
            raise FileNotFoundError(attention_id)
        raise ValueError(f"broken attention record: {state.reason}")

    def release_fork(self, attention_id: str, fork_session_id: str) -> None:
        """clear an open record's binding to `fork_session_id`, if it still has it."""
        with self._resolution_lock() as attention_fd:
            try:
                record = self._read_at(attention_fd, attention_id)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                return
            if record.status != "resolved" and record.fork_session_id == fork_session_id:
                self._write_at(attention_fd, replace(record, fork_session_id=None))

    def bind_fork(self, expected: AttentionRecord, fork_session_id: str) -> None:
        """bind `fork_session_id` to the record only if it still equals `expected` and is open."""
        with self._resolution_lock() as attention_fd:
            current = self._read_at(attention_fd, expected.id)
            if current != expected or current.status == "resolved":
                raise ValueError("source changed during fork allocation")
            self._write_at(attention_fd, replace(current, fork_session_id=fork_session_id))

    def drop_fork_link(self, attention_id: str, fork_session_ids: set[str]) -> None:
        """clear the record's fork binding, resolved or not, if it names one of `fork_session_ids`."""
        with self._resolution_lock() as attention_fd:
            record = self._read_at(attention_fd, attention_id)
            if record.fork_session_id in fork_session_ids:
                self._write_at(attention_fd, replace(record, fork_session_id=None))

    @contextmanager
    def _resolution_lock(self, *, create: bool = False) -> Iterator[int]:
        with (
            session_directory(self.session_dir.parent, self.session_dir.name) as (
                _,
                session_fd,
            ),
            child_directory(session_fd, "attention", create=create) as attention_fd,
        ):
            if create:
                os.fsync(session_fd)  # the attention directory entry itself
            fcntl.flock(attention_fd, fcntl.LOCK_EX)
            try:
                lock_fd = open_session_file(
                    attention_fd, ".resolution.lock", os.O_RDWR | os.O_CREAT
                )
            finally:
                fcntl.flock(attention_fd, fcntl.LOCK_UN)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                yield attention_fd
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)

    def list(self) -> tuple[AttentionRecord | Broken, ...]:
        return tuple(
            sorted(
                self.records(),
                key=lambda item: (
                    item.created_at if isinstance(item, AttentionRecord) else item.path
                ),
            )
        )

    def record_file_state(self, name: str) -> RecordState:
        """Read a known .json filename, preserving invalid names and missing slots."""
        attention_id = name.removesuffix(".json")
        if not _is_hex_id(attention_id):
            return self._broken(
                self.directory / name, "invalid_name", record_id=_safe_broken_id(name),
            )
        return self.record_state(attention_id)

    def records(self) -> Iterator[AttentionRecord | Broken]:
        """Yield every stored record, or a broken one, in directory order."""
        try:
            paths = tuple(self.directory.iterdir())
        except (FileNotFoundError, NotADirectoryError, PermissionError):
            return
        for path in paths:
            if path.suffix != ".json":
                continue
            state = self.record_file_state(path.name)
            if isinstance(state, Loaded):
                yield state.value
            elif isinstance(state, Broken):
                yield state

    def replace(
        self, record: AttentionRecord, *, create_directory: bool = False
    ) -> None:
        self._check_epoch(record)
        with (
            session_directory(self.session_dir.parent, record.session_id) as (
                _,
                session_fd,
            ),
            child_directory(
                session_fd, "attention", create=create_directory
            ) as attention_fd,
        ):
            self._write_at(attention_fd, record)

    @staticmethod
    def _read_at(attention_fd: int, attention_id: str) -> AttentionRecord:
        _check_id(attention_id)
        value = read_bounded_session_json(attention_fd, f"{attention_id}.json")
        if not isinstance(value, dict):
            raise TypeError("attention record must be a JSON object")
        return AttentionRecord.from_dict(value)

    @staticmethod
    def _write_at(attention_fd: int, record: AttentionRecord) -> None:
        data = encode_record(record)
        write_session_file(attention_fd, f"{record.id}.json", data)


def _sync_record(attention_fd: int, attention_id: str) -> None:
    fd = os.open(f"{attention_id}.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=attention_fd)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.fsync(attention_fd)


def encode_record(record: AttentionRecord) -> bytes:
    """The exact stored bytes; refuse a record the reader would reject as too large or different."""
    data = (json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":")) + "\n").encode()
    if len(data) > _MAX_RECORD_BYTES:
        raise ValueError(f"attention record is too large: {len(data)} bytes, limit {_MAX_RECORD_BYTES}")
    if AttentionRecord.from_dict(json.loads(data)) != record:
        raise ValueError("attention record does not survive a stored round trip")
    return data


def _state_attention_files(session_dir: Path) -> tuple[Path, ...]:
    directory = session_dir / "attention"
    if session_dir.is_symlink() or directory.is_symlink():
        raise ValueError("unsafe attention directory")
    return tuple(sorted(directory.glob("*.json")))


def state_attention_slots(session_dir: Path) -> Iterator[str]:
    """Yield ids of regular attention slots without opening any record body."""
    for path in _state_attention_files(session_dir):
        try:
            _check_id(path.stem)
            if stat.S_ISREG(path.lstat().st_mode):
                yield path.stem
        except (ValueError, FileNotFoundError):
            continue


def state_attention_rows(session_dir: Path, observed_epoch: int, *, card: bool = False) -> list[dict[str, Any]]:
    store = AttentionStore(session_dir, writer_epoch=observed_epoch)
    rows = []
    for path in _state_attention_files(session_dir):
        _check_id(path.stem)
        state = store.record_state(path.stem)
        if isinstance(state, Missing):
            continue
        if isinstance(state, Broken) or state.value.session_id != session_dir.name:
            raise ValueError("invalid attention record")
        rows.append(state.value.state_row(card=card))
    return rows


def state_attention_page(session_dir, observed_epoch, start, limit, *, fits, shape, card=False):
    """Page one session's attention using its updated time and id."""
    from .read_page import Key, descending_page

    return descending_page(
        state_attention_rows(session_dir, observed_epoch, card=card),
        (Key("updated_ns", int, True), Key("attention_id", str, True)),
        start, limit, fits=fits, shape=shape, total=1000,
    )


def state_attention_generation(session_dir: Path) -> object:
    from .state_snapshot import stamps

    return stamps((session_dir / "attention", *_state_attention_files(session_dir)))


def _attention_sessions(sessions_dir: Path) -> tuple[Path, ...]:
    if sessions_dir.is_symlink():
        raise ValueError("unsafe sessions directory")
    return tuple(path for path in sorted(sessions_dir.glob("*")) if is_attention_id(path.name))


def is_attention_id(value: str) -> bool:
    return len(value) == 32 and all(character in "0123456789abcdef" for character in value)


def state_attention_home_generation(sessions_dir: Path, *, include_owner: bool = False) -> object:
    from .state_snapshot import stamps

    sessions = _attention_sessions(sessions_dir)
    owner_paths = (path / "meta.json" for path in sessions) if include_owner else ()
    return stamps((sessions_dir, *owner_paths)), tuple(state_attention_generation(path) for path in sessions)


def state_attention_home_rows(
    sessions_dir: Path, epoch: int, project_id: str | None, status: str | None, *, card: bool = False,
):
    return [
        row for path in _attention_sessions(sessions_dir) for row in state_attention_rows(path, epoch, card=card)
        if (project_id is None or row["project_id"] == project_id)
        and (status is None or row["status"] == status)
    ]


def state_attention_detail(
    sessions_dir: Path, epoch: int, project_id: str, attention_id: str,
) -> dict[str, Any] | None:
    """One item of a project with the text the decisions view shows, or None when absent.

    An item of another project is absent too; a broken slot with that id is invalid state.
    """
    from .state_snapshot import BODY_BYTES, clip

    _check_id(attention_id)
    for session_dir in _attention_sessions(sessions_dir):
        if session_dir.is_symlink() or (session_dir / "attention").is_symlink():
            raise ValueError("unsafe attention directory")
        state = AttentionStore(session_dir, writer_epoch=epoch).record_state(attention_id)
        if isinstance(state, Missing):
            continue
        if isinstance(state, Broken) or state.value.session_id != session_dir.name:
            raise ValueError("invalid attention record")
        record = state.value
        if record.project_id != project_id:
            return None
        why, cut = clip(record.why, BODY_BYTES)
        options = [clip(option, BODY_BYTES) for option in record.options]
        recommendation = None if record.recommendation is None else clip(record.recommendation, BODY_BYTES)
        decision = None if record.decision is None else clip(record.decision, BODY_BYTES)
        return {
            "attention": record.state_row(), "why": why, "options": [text for text, _ in options],
            "recommendation": None if recommendation is None else recommendation[0],
            "decision": None if decision is None else decision[0],
            "truncated": (
                cut
                or any(part for _, part in options)
                or bool(recommendation and recommendation[1])
                or bool(decision and decision[1])
            ),
        }
    return None


def remove_fork_session_links(
    sessions_root: Path,
    session_ids: tuple[str, ...],
    *,
    writer_epoch: int,
    charge: Callable[[], None],
) -> None:
    """Durably clear attention records bound to quarantined fork sessions."""
    remove_ids = set(session_ids)
    if not remove_ids:
        return
    try:
        entries = sorted(Path(sessions_root).iterdir(), key=lambda path: path.name)
    except FileNotFoundError:
        return
    for session_dir in entries:
        charge()
        if (
            len(session_dir.name) != 32
            or any(character not in "0123456789abcdef" for character in session_dir.name)
        ):
            continue
        info = session_dir.lstat()
        if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
            raise ValueError("unsafe session directory during attention cleanup")
        store = AttentionStore(session_dir, writer_epoch=writer_epoch)
        _remove_store_fork_links(store, remove_ids, charge)


def _remove_store_fork_links(store, remove_ids, charge) -> None:
    for record in store.list():
        charge()
        if isinstance(record, Broken):
            raise TypeError(f"broken attention record: {record.reason}")
        if record.fork_session_id in remove_ids:
            store.drop_fork_link(record.id, remove_ids)


def _check_id(attention_id: str) -> None:
    if not is_attention_id(attention_id):
        raise ValueError("invalid attention id")


def _read_bounded_json_fd(fd: int) -> dict[str, Any] | list[Any]:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("attention record must be a regular, unshared file")
    with os.fdopen(os.dup(fd), "rb") as stream:
        data = stream.read(_MAX_RECORD_BYTES + 1)
    if len(data) > _MAX_RECORD_BYTES:
        raise ValueError("attention record is too large")
    return _decode_attention_json(data)


def _decode_attention_json(data: bytes) -> dict[str, Any] | list[Any]:
    value = json.loads(data)
    if not isinstance(value, (dict, list)):
        raise TypeError("attention record must be a JSON object or array")
    return value


def _bounded_json(path: Path) -> dict[str, Any] | list[Any]:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        return _read_bounded_json_fd(fd)
    finally:
        os.close(fd)


def read_bounded_session_json(
    directory_fd: int, name: str
) -> dict[str, Any] | list[Any]:
    """Read one bounded session JSON file through an already-verified directory."""
    try:
        data = read_session_file(directory_fd, name, limit=_MAX_RECORD_BYTES)
    except SessionFileTooLarge as exc:
        raise ValueError("attention record is too large") from exc
    return _decode_attention_json(data)
