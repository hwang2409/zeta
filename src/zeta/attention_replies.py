"""Durable, batched terminal transitions for attention records."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import secrets
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from .attention_records import (
    MAX_UNVERIFIED_REPLIES,
    AttentionRecord,
    AttentionStore,
    Broken,
    Missing,
    ResolvedBy,
    UnverifiedReply,
    VerifiedResolution,
    broken_record_refusal,
    observed_epoch_for_session,
)
from .authority import Admission, AuthorityRefusal, AuthorityRequest
from .authority import wire as w
from .authority.store import attention_reserved, security_event
from .project_inbox import AGENT_ORIGIN, USER_ORIGIN, ProjectInbox
from .project_inbox_replies import ReplyCandidate
from .runtime.project_registry_state import (
    ProjectRegistryState,
    available_project_registry,
)
from .state_snapshot import timestamp_ns
from .storage_format import StorageFeature, feature_enabled, storage_upgrade

_MAX_REPLY_BYTES = 32_000

ReplyStatus = Literal[
    "applied", "duplicate", "conflict", "already-resolved", "broken"
]


@dataclass(frozen=True, slots=True)
class ReplyItemOutcome:
    attention_id: str
    status: ReplyStatus
    # The repair refusal for a "broken" item; batch surfaces show it.
    detail: str | None = None
    # The item's own inbox message, on a sent or already-resolved reply.
    message_id: str | None = None


@dataclass(frozen=True, slots=True)
class ReplyOutcome:
    """Complete result of one public attention-reply operation."""

    items: tuple[ReplyItemOutcome, ...] = ()
    staged: tuple[tuple[str, str], ...] = ()

    @property
    def already_resolved(self) -> bool:
        return bool(self.items) and all(
            item.status == "already-resolved" for item in self.items
        )


MessageReplyStatus = Literal[
    "applied", "unverified", "duplicate", "already-resolved", "refused", "ignored"
]


@dataclass(frozen=True, slots=True)
class MessageReplyOutcome:
    """What one inbox message that names an item did to it.

    `applied` and `unverified` wrote the record. `already-resolved` and `refused`
    are user messages that changed nothing; the rest are silent.
    """

    status: MessageReplyStatus
    title: str = ""
    reason: str = ""
    admission: Admission | None = None


def resolved_outcome(record: AttentionRecord, candidate: ReplyCandidate) -> MessageReplyOutcome:
    """Classify a message naming an already-resolved item; it never writes."""
    known = {item.message_id for item in record.unverified_replies}
    if record.resolved_by is not None:
        known.add(record.resolved_by.message_id)
    if candidate.message_id in known:
        return MessageReplyOutcome("duplicate", record.title)
    return MessageReplyOutcome("ignored", record.title)


class ReplyConflict(ValueError):
    """A terminal conflict between an existing and requested reply."""


class TerminalReplyConflict(ReplyConflict):
    def __init__(self, record: AttentionRecord) -> None:
        super().__init__("attention item is already resolved with a different reply")
        self.record = record


@dataclass(slots=True)
class _AttentionEffect:
    replies: AttentionReplies
    candidate: ReplyCandidate
    request: AuthorityRequest
    title: str = ""
    status: MessageReplyStatus = "applied"
    kind = "attention"

    def effect_id(self, receipt_id: str) -> str:
        return self.candidate.in_reply_to

    @contextmanager
    def prepare(self, admission: Admission):
        replies, candidate = self.replies, self.candidate
        # Do not run journal replay while holding authority. A staged intent is
        # owned by the local decisions UI and narrows any new mesh transition.
        with replies._lock():
            epoch = observed_epoch_for_session(replies.session_dir)
            w.require(feature_enabled(epoch, StorageFeature.VERIFIED_ATTENTION_REPLY), "feature_disabled")
            store = AttentionStore(replies.session_dir, writer_epoch=epoch)
            state = store.record_state(candidate.in_reply_to)
            if isinstance(state, (Missing, Broken)):
                self._refuse("attention_unavailable", admission)
            record = state.value
            if (record.session_id != replies.source_session_id
                    or record.project_id != self.request.target.project_id):
                self._refuse("target_mismatch", admission)
            self.title = record.title
            provenance = ResolvedBy(candidate.message_id, candidate.from_project, candidate.from_session,
                                    VerifiedResolution(admission.receipt_id, admission.principal,
                                                       admission.authority, admission.issuer_key_id,
                                                       admission.policy_revision))
            w.require(len(self.request.payload) <= 65_536, "invalid_payload")
            message = w.exact(w.decode(self.request.payload),
                              "id from to_project to_session kind title body in_reply_to")
            body = message["body"]
            if (message["id"] != candidate.message_id
                    or message["from"] != {"project": candidate.from_project, "session": candidate.from_session}
                    or message["in_reply_to"] != record.id or message["to_project"] != record.project_id
                    or message["to_session"] != candidate.to_session or message["kind"] != "reply"
                    or self.request.payload != w.canonical(message)):
                raise AuthorityRefusal("payload_mismatch")
            if type(body) is not str or not body.strip() or len(body.encode()) > _MAX_REPLY_BYTES:
                raise AuthorityRefusal("invalid_payload")
            if record.status == "resolved":
                if admission.effect is None:
                    raise AuthorityRefusal("attention_resolved")
                if record.resolved_by != provenance or record.decision != replies._validate_reply(body):
                    self._refuse("effect_conflict", admission)
                self.status = "duplicate"
                yield lambda: None
                return
            if admission.effect is None:
                if attention_reserved(replies.home, record.id):
                    raise AuthorityRefusal("attention_reserved")
                if (any(item == record.id for item, _ in replies._staged_locked())
                        or any(replies.attention_dir.glob("sending-*-*"))):
                    raise AuthorityRefusal("attention_staged")
            yield lambda: store.replace(replace(
                record, status="resolved", resolved_at=_now(), decision=replies._validate_reply(body),
                resolved_by=provenance,
            ))

    @staticmethod
    def _refuse(reason: str, admission: Admission) -> None:
        if admission.effect is not None:
            security_event()
            raise AuthorityRefusal("effect_conflict")
        raise AuthorityRefusal(reason)


class AttentionReplies:
    """The only owner of terminal attention transitions for one source session."""

    def __init__(
        self,
        home: Path,
        source_session_id: str,
        *,
        registry_state: ProjectRegistryState | None = None,
        on_inbox_visible: Callable[[], None] | None = None,
        origin: str = USER_ORIGIN,
    ) -> None:
        self.home = Path(home)
        self.source_session_id = source_session_id
        self.session_dir = self.home / "sessions" / source_session_id
        self.attention_dir = self.session_dir / "attention"
        self.staged_dir = self.attention_dir / "staged"
        self.registry_state = registry_state
        self.on_inbox_visible = on_inbox_visible
        self.origin = origin

    @contextmanager
    def _lock(self) -> Iterator[None]:
        self.attention_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(
            self.attention_dir / ".resolution.lock", os.O_RDWR | os.O_CREAT, 0o600
        )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    @contextmanager
    def _operation(self) -> Iterator[ReplyOutcome]:
        with self._lock():
            try:
                yield self._recover_locked()
            except ReplyConflict:
                raise
            except Exception as exc:
                raise RuntimeError(str(exc)) from exc

    def recover(self) -> ReplyOutcome:
        with self._operation() as recovered:
            return recovered

    def resolve_local(self, attention_id: str, reply: str) -> ReplyOutcome:
        attention_id = self._validate_attention_id(attention_id)
        reply = self._validate_reply(reply)
        with self._operation() as recovered:
            self._reject_staged(attention_id, recovered)
            record = self._record(attention_id)
            self._check_session(record)
            if record.status == "resolved":
                if record.decision != reply:
                    raise TerminalReplyConflict(record)
                return self._outcome(
                    recovered,
                    items=(ReplyItemOutcome(attention_id, "already-resolved"),),
                )
            self._check_mesh_reservation(record.id)
            AttentionStore(self.session_dir, writer_epoch=observed_epoch_for_session(self.session_dir)).replace(
                replace(record, status="resolved", resolved_at=_now(), decision=reply)
            )
            return self._outcome(
                recovered, items=(ReplyItemOutcome(attention_id, "applied"),)
            )

    def record_message_reply(
        self, candidate: ReplyCandidate, request: AuthorityRequest | None = None,
    ) -> MessageReplyOutcome:
        """Only a verified exact attention reply may close an item from inbox."""
        attention_id = self._validate_attention_id(candidate.in_reply_to)
        if request is not None:
            try:
                w.require(request.policy.home == self.home.absolute(), "target_mismatch")
                w.require(request.capability == "attention.reply", "capability_mismatch")
                w.require(request.target.attention_id == attention_id
                          and request.target.session_id in (None, self.source_session_id)
                          and candidate.to_session in (None, self.source_session_id), "target_mismatch")
                effect = _AttentionEffect(self, candidate, request)
                admitted = request.policy.admit(request.envelope, request.payload, request.target, request.facts,
                                                capability="attention.reply", effect=effect)
                if admitted.result == "permit":
                    return MessageReplyOutcome(effect.status, effect.title, admission=admitted)
            except AuthorityRefusal as exc:
                if exc.code in {"operation_conflict", "effect_conflict"}:
                    raise
        with self._operation():
            epoch = observed_epoch_for_session(self.session_dir)
            store = AttentionStore(self.session_dir, writer_epoch=epoch)
            state = store.record_state(attention_id)
            if isinstance(state, Missing):
                return MessageReplyOutcome("ignored")
            if isinstance(state, Broken):
                return self._refusal(candidate, "", broken_record_refusal(state))
            record = state.value
            if record.session_id != self.source_session_id:
                return MessageReplyOutcome("ignored")
            if record.status == "resolved":
                return resolved_outcome(record, candidate)
            if not feature_enabled(epoch, StorageFeature.ATTENTION_MESSAGE_REPLY):
                upgrade = storage_upgrade(epoch)
                command = upgrade.command if upgrade is not None else "zeta storage-format advance"
                return self._refusal(
                    candidate, record.title, f"this zeta home is at storage epoch {epoch}; run: {command}"
                )
            return self._record_unverified(store, record, candidate)

    @staticmethod
    def _record_unverified(
        store: AttentionStore, record: AttentionRecord, candidate: ReplyCandidate
    ) -> MessageReplyOutcome:
        if any(item.message_id == candidate.message_id for item in record.unverified_replies):
            return MessageReplyOutcome("duplicate", record.title)
        entry = UnverifiedReply(
            candidate.message_id, candidate.via, candidate.from_project, candidate.from_session,
            candidate.created_at,
        )
        # Keep the newest by arrival, as the inbox orders candidates; a reply older
        # than every kept one was evicted before (a restart sees it again).
        kept = tuple(sorted(
            (*record.unverified_replies, entry),
            key=lambda item: (timestamp_ns(item.received_at), item.message_id),
        ))[-MAX_UNVERIFIED_REPLIES:]
        if entry not in kept:
            return MessageReplyOutcome("duplicate", record.title)
        store.replace(replace(record, unverified_replies=kept))
        return MessageReplyOutcome("unverified", record.title)

    @staticmethod
    def _refusal(candidate: ReplyCandidate, title: str, reason: str) -> MessageReplyOutcome:
        if not candidate.is_user:
            return MessageReplyOutcome("ignored", title)
        return MessageReplyOutcome("refused", title, reason)

    def _recover_locked(self) -> ReplyOutcome:
        recovered: list[ReplyItemOutcome] = []
        journals = sorted(self.attention_dir.glob("sending-*-*"))
        recoverable = []
        for journal in journals:
            if self._validate_journal(journal) is not None:
                # A broken record can become readable later, so retain its journal.
                continue
            recoverable.append(journal)
        for journal in recoverable:
            if self._try_send_journal(journal) is not None:
                continue
            recovered.extend(
                ReplyItemOutcome(item_id, "applied", message_id=_item_message_id(item_id, reply))
                for item_id, reply in self._journal_pairs(journal)
            )
            self._finish_journal_locked(journal)
        for path in self.attention_dir.glob("done-*"):
            if path.is_dir():
                self._cleanup(path)
                self._sync_directory()
        for path in self.attention_dir.glob(".batch-*"):
            if path.is_dir():
                self._cleanup(path)
                self._sync_directory()
        staged = []
        if self.staged_dir.is_dir():
            for path in sorted(self.staged_dir.iterdir()):
                if path.name.startswith("."):
                    path.unlink()
                    self._sync_directory(self.staged_dir)
                elif path.is_file():
                    staged.append((path.name, path.read_text(encoding="utf-8")))
        return ReplyOutcome(items=tuple(recovered), staged=tuple(staged))

    def staged(self) -> tuple[tuple[str, str], ...]:
        """Read the staged replies without recovery or any other write."""
        if not self.staged_dir.is_dir():
            return ()
        with self._lock():
            return self._staged_locked()

    def stage(
        self,
        attention_id: str,
        reply: str,
        *,
        flush_ids: set[str] | None = None,
        from_session: str | None = None,
    ) -> ReplyOutcome:
        attention_id = self._validate_attention_id(attention_id)
        reply = self._validate_reply(reply)
        flush_ids = self._validate_flush_ids(flush_ids)
        if flush_ids is not None or from_session is not None:
            from_session = self._validate_from_session(from_session)
        with self._operation():
            record = self._record(attention_id)
            self._check_session(record)
            if record.status == "resolved":
                if record.decision != reply:
                    self._raise_conflict(
                        "attention item is already resolved with a different reply"
                    )
                staged_path = self.staged_dir / attention_id
                if staged_path.exists():
                    if staged_path.read_text(encoding="utf-8") != reply:
                        self._raise_staged_conflict(attention_id)
                    staged_path.unlink()
                    self._sync_directory(self.staged_dir)
                return ReplyOutcome(
                    items=(ReplyItemOutcome(attention_id, "already-resolved"),),
                    staged=self._staged_locked(),
                )
            self.staged_dir.mkdir(parents=True, exist_ok=True)
            path = self.staged_dir / attention_id
            status: ReplyStatus = "applied"
            if path.exists():
                if path.read_text(encoding="utf-8") != reply:
                    self._raise_staged_conflict(attention_id)
                status = "duplicate"
            else:
                tmp = self.staged_dir / f".{attention_id}.{secrets.token_hex(8)}"
                tmp.write_text(reply, encoding="utf-8")
                os.chmod(tmp, 0o600)
                self._sync_file(tmp)
                os.replace(tmp, path)
                self._sync_directory(self.staged_dir)
            staged = self._staged_locked()
            if flush_ids is not None and flush_ids <= {
                item_id for item_id, _ in staged
            }:
                sent = self._send_staged_locked(staged, from_session)
                return replace(
                    sent,
                    items=(
                        ReplyItemOutcome(attention_id, status),
                        *(item for item in sent.items if item.status == "broken"),
                    ),
                )
            return ReplyOutcome(
                items=(ReplyItemOutcome(attention_id, status),),
                staged=staged,
            )

    def flush(self, from_session: str) -> ReplyOutcome:
        from_session = self._validate_from_session(from_session)
        with self._operation() as recovered:
            return self._send_staged_locked(recovered.staged, from_session)

    def _send_staged_locked(
        self, staged: tuple[tuple[str, str], ...], from_session: str
    ) -> ReplyOutcome:
        """Send staged replies, one message per item; keep broken ones staged."""
        outcomes, open_pairs = self._triage(list(staged))
        for item in outcomes:
            if item.status == "already-resolved":
                (self.staged_dir / item.attention_id).unlink()
                self._sync_directory(self.staged_dir)
        if not open_pairs:
            return ReplyOutcome(items=outcomes, staged=self._staged_locked())
        keep_broken = any(item.status == "broken" for item in outcomes)
        # Moving the staged directory would carry broken replies into the
        # journal, so copy the sendable ones and remove them after the send.
        # A crash before that removal leaves resolved staged replies, which the
        # next flush drops as already resolved.
        journal = self._prepare_locked(
            open_pairs,
            source=None if keep_broken else self.staged_dir,
            from_session=from_session,
        )
        self._send_journal(journal)
        self._finish_journal_locked(journal)
        if keep_broken:
            for item_id, _reply in open_pairs:
                (self.staged_dir / item_id).unlink()
            self._sync_directory(self.staged_dir)
        return ReplyOutcome(items=outcomes, staged=self._staged_locked())

    def _triage(
        self, pairs: list[tuple[str, str]]
    ) -> tuple[tuple[ReplyItemOutcome, ...], list[tuple[str, str]]]:
        """Classify batch items; broken records are reported, never sent."""
        outcomes: list[ReplyItemOutcome] = []
        open_pairs: list[tuple[str, str]] = []
        for item_id, reply in pairs:
            record = self._record_state(item_id)
            if isinstance(record, Broken):
                outcomes.append(
                    ReplyItemOutcome(item_id, "broken", broken_record_refusal(record))
                )
                continue
            self._check_session(record)
            if record.status == "resolved":
                if record.decision != reply:
                    self._raise_conflict(
                        "attention item is already resolved with a different reply"
                    )
                status: ReplyStatus = "already-resolved"
            else:
                status = "applied"
                open_pairs.append((item_id, reply))
            outcomes.append(
                ReplyItemOutcome(item_id, status, message_id=_item_message_id(item_id, reply))
            )
        return tuple(outcomes), open_pairs

    def reply(self, attention_id: str, reply: str, from_session: str) -> ReplyOutcome:
        attention_id = self._validate_attention_id(attention_id)
        reply = self._validate_reply(reply)
        from_session = self._validate_from_session(from_session)
        with self._operation() as recovered:
            self._reject_staged(attention_id, recovered)
            record = self._record(attention_id)
            self._check_session(record)
            message_id = _item_message_id(attention_id, reply)
            if record.status == "resolved":
                if record.decision != reply:
                    raise TerminalReplyConflict(record)
                return self._outcome(
                    recovered,
                    items=(
                        ReplyItemOutcome(attention_id, "already-resolved", message_id=message_id),
                    ),
                )
            journal = self._prepare_locked(
                [(attention_id, reply)], from_session=from_session
            )
            self._send_journal(journal)
            self._finish_journal_locked(journal)
            return ReplyOutcome(
                items=(ReplyItemOutcome(attention_id, "applied", message_id=message_id),),
            )

    def dismiss(self, attention_id: str) -> ReplyOutcome:
        attention_id = self._validate_attention_id(attention_id)
        with self._operation() as recovered:
            self._reject_staged(attention_id, recovered)
            record = self._record(attention_id)
            self._check_session(record)
            if record.status == "resolved":
                return self._outcome(
                    recovered,
                    items=(ReplyItemOutcome(attention_id, "already-resolved"),),
                )
            if record.kind == "decision":
                self._raise_conflict("decision attention items require a reply")
            self._check_mesh_reservation(record.id)
            AttentionStore(self.session_dir, writer_epoch=observed_epoch_for_session(self.session_dir)).replace(
                replace(record, status="resolved", resolved_at=_now(), decision=None)
            )
            return self._outcome(
                recovered, items=(ReplyItemOutcome(attention_id, "applied"),)
            )

    def stage_and_flush(
        self, replies: list[tuple[str, str]], from_session: str
    ) -> ReplyOutcome:
        pairs = self._validate_batch(replies)
        from_session = self._validate_from_session(from_session)
        with self._operation() as recovered:
            staged = dict(recovered.staged)
            conflicting = tuple(item_id for item_id, _ in pairs if item_id in staged)
            if conflicting:
                self._raise_staged_conflict(conflicting[0])
            outcomes, open_pairs = self._triage(pairs)
            if not open_pairs:
                return self._outcome(recovered, items=outcomes)
            journal = self._prepare_locked(open_pairs, from_session=from_session)
            self._send_journal(journal)
            self._finish_journal_locked(journal)
            return ReplyOutcome(items=outcomes, staged=recovered.staged)

    def _finish_journal_locked(self, journal: Path) -> None:
        done = journal.with_name(journal.name.replace("sending-", "done-", 1))
        os.replace(journal, done)
        self._sync_directory()
        self._cleanup(done)
        self._sync_directory()

    def _staged_locked(self) -> tuple[tuple[str, str], ...]:
        if not self.staged_dir.is_dir():
            return ()
        return tuple(
            (path.name, path.read_text(encoding="utf-8"))
            for path in sorted(self.staged_dir.iterdir())
            if path.is_file() and not path.name.startswith(".")
        )

    def _reject_staged(self, attention_id: str, recovered: ReplyOutcome) -> None:
        if any(item_id == attention_id for item_id, _ in recovered.staged):
            self._raise_staged_conflict(attention_id)

    def _raise_staged_conflict(self, attention_id: str) -> None:
        self._raise_conflict(
            f"attention {attention_id} has a staged reply in a TUI decisions popup; "
            "finish or exit that popup before acting on it here"
        )

    @staticmethod
    def _raise_conflict(message: str) -> None:
        raise ReplyConflict(message)

    @staticmethod
    def _outcome(
        recovered: ReplyOutcome,
        *,
        items: tuple[ReplyItemOutcome, ...] = (),
    ) -> ReplyOutcome:
        return ReplyOutcome(items=items, staged=recovered.staged)

    def _record(self, attention_id: str) -> AttentionRecord:
        state = self._record_state(attention_id)
        if isinstance(state, Broken):
            raise ReplyConflict(broken_record_refusal(state))
        return state

    def _record_state(self, attention_id: str) -> AttentionRecord | Broken:
        state = AttentionStore(self.session_dir, writer_epoch=observed_epoch_for_session(self.session_dir)).record_state(attention_id)
        if isinstance(state, Missing):
            raise FileNotFoundError(attention_id)
        return state if isinstance(state, Broken) else state.value

    def _check_session(self, record: AttentionRecord) -> None:
        if record.session_id != self.source_session_id:
            raise ValueError("attention record does not belong to this session")

    def _check_mesh_reservation(self, attention_id: str) -> None:
        if (feature_enabled(observed_epoch_for_session(self.session_dir), StorageFeature.MESH_AUTHORITY)
                and attention_reserved(self.home, attention_id)):
            raise ReplyConflict("attention_reserved")

    def _check_open(self, record: AttentionRecord) -> None:
        self._check_session(record)
        if record.status == "resolved":
            raise ValueError("attention item is already resolved")

    @staticmethod
    def _validate_attention_id(attention_id: object) -> str:
        if (
            not isinstance(attention_id, str)
            or len(attention_id) != 32
            or any(character not in "0123456789abcdef" for character in attention_id)
        ):
            raise ValueError("invalid attention id")
        return attention_id

    @staticmethod
    def _validate_reply(reply: object) -> str:
        if (
            not isinstance(reply, str)
            or not reply.strip()
            or len(reply.encode()) > _MAX_REPLY_BYTES
        ):
            raise ValueError("reply must be nonempty and within the size limit")
        return reply.strip()

    @staticmethod
    def _validate_from_session(from_session: object) -> str:
        if not isinstance(from_session, str) or not from_session:
            raise ValueError("from_session must be nonempty")
        return from_session

    @classmethod
    def _validate_flush_ids(cls, flush_ids: object) -> set[str] | None:
        if flush_ids is None:
            return None
        if not isinstance(flush_ids, set):
            raise TypeError("flush_ids must be a set of attention ids")
        return {cls._validate_attention_id(item_id) for item_id in flush_ids}

    @classmethod
    def _validate_batch(cls, replies: object) -> list[tuple[str, str]]:
        if not isinstance(replies, list):
            raise TypeError("replies must be a list of attention id and reply pairs")
        pairs: list[tuple[str, str]] = []
        for item in replies:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError(
                    "replies must be a list of attention id and reply pairs"
                )
            pairs.append(
                (cls._validate_attention_id(item[0]), cls._validate_reply(item[1]))
            )
        if len({item_id for item_id, _reply in pairs}) != len(pairs):
            raise ValueError("replies must contain unique attention ids")
        return pairs

    def _prepare_locked(
        self,
        pairs: list[tuple[str, str]],
        *,
        from_session: str,
        source: Path | None = None,
    ) -> Path:
        for item_id, reply in pairs:
            self._check_open(self._record(item_id))
            self._check_mesh_reservation(item_id)
        sequence = 0
        for path in self.attention_dir.glob("sending-*"):
            try:
                sequence = max(sequence, int(path.name.split("-", 2)[1]))
            except (ValueError, IndexError):
                raise ValueError("invalid attention journal sequence")
        for path in self.attention_dir.glob("done-*"):
            try:
                sequence = max(sequence, int(path.name.split("-", 2)[1]))
            except (ValueError, IndexError):
                raise ValueError("invalid attention journal sequence")
        if not pairs:
            raise ValueError("attention batch must not be empty")
        journal_key = hashlib.sha256(
            json.dumps(sorted(pairs), separators=(",", ":")).encode()
        ).hexdigest()[:32]
        if source is None:
            source = self.attention_dir / f".batch-{secrets.token_hex(8)}"
            source.mkdir(mode=0o700)
            for item_id, reply in pairs:
                path = source / item_id
                path.write_text(reply, encoding="utf-8")
                os.chmod(path, 0o600)
                self._sync_file(path)
        for name, value in ((".sender", from_session), (".origin", self.origin)):
            path = source / name
            path.write_text(value, encoding="utf-8")
            os.chmod(path, 0o600)
            self._sync_file(path)
        self._sync_directory(source)
        journal = self.attention_dir / f"sending-{sequence + 1:020d}-{journal_key}"
        os.replace(source, journal)
        self._sync_directory()
        return journal

    @staticmethod
    def _sync_file(path: Path) -> None:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _sync_directory(self, directory: Path | None = None) -> None:
        directory = directory or self.attention_dir
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _journal_pairs(self, journal: Path) -> list[tuple[str, str]]:
        return [
            (path.name, path.read_text(encoding="utf-8"))
            for path in sorted(journal.iterdir())
            if not path.name.startswith(".")
        ]

    def _validate_journal(self, journal: Path) -> Broken | None:
        pairs = self._journal_pairs(journal)
        if not pairs:
            raise ValueError("attention journal is empty")
        store = AttentionStore(self.session_dir, writer_epoch=observed_epoch_for_session(self.session_dir))
        for item_id, reply in pairs:
            state = store.record_state(item_id)
            if isinstance(state, Broken):
                return state
            if isinstance(state, Missing):
                raise FileNotFoundError(item_id)
            record = state.value
            if record.status == "resolved" and record.decision != reply:
                raise ValueError(
                    "attention journal conflicts with an already resolved reply"
                )
            if record.status not in {"open", "resolved"}:
                raise ValueError(
                    "attention journal contains an invalid terminal record"
                )
        return None

    def _send_journal(self, journal: Path) -> None:
        broken = self._try_send_journal(journal)
        if broken is not None:
            raise ReplyConflict(broken_record_refusal(broken))

    def _try_send_journal(self, journal: Path) -> Broken | None:
        broken = self._validate_journal(journal)
        if broken is not None:
            return broken
        pairs = self._journal_pairs(journal)
        if not pairs:
            raise ValueError("attention journal is empty")
        state = self.registry_state or available_project_registry(
            self.home / "projects"
        )
        if state.registry is None:
            raise ValueError("project registry is unavailable")
        records = [self._record(item_id) for item_id, _ in pairs]
        if any(record.project_id is None for record in records):
            raise ValueError("attention record has no project")
        sender = (journal / ".sender").read_text(encoding="utf-8")
        # The journal, not the recovering instance, owns the origin; a journal
        # from a build that did not record it resends with the least authority.
        try:
            origin = (journal / ".origin").read_text(encoding="utf-8")
        except FileNotFoundError:
            origin = AGENT_ORIGIN
        inbox = ProjectInbox(
            state.registry,
            sessions_root=self.home / "sessions",
        )
        preamble = (
            f"User relayed from session {sender}. Check whether the situation has changed before acting."
            if origin == USER_ORIGIN
            else f"Agent-authored attention decision from session {sender}. Check whether the situation has changed before acting."
        )
        # One message per item, so each names the one item it answers.
        for record, (_, reply) in zip(records, pairs):
            label = "Decision" if record.kind == "decision" else "Reply"
            inbox.send(
                from_project=record.project_id,
                from_session=sender,
                to_project=record.project_id,
                to_session=record.session_id,
                kind="reply",
                title=f"{label}: {record.title}",
                body=preamble + "\n\n" + _reply_section(record, reply),
                in_reply_to=record.id,
                message_id=_item_message_id(record.id, reply),
                on_visible=self.on_inbox_visible,
                _origin=origin,
            )
            current = self._record(record.id)
            if current.status == "open":
                self._check_mesh_reservation(current.id)
                epoch = observed_epoch_for_session(self.session_dir)
                resolved_by = (
                    ResolvedBy(_item_message_id(record.id, reply), record.project_id, sender)
                    if feature_enabled(epoch, StorageFeature.ATTENTION_MESSAGE_REPLY)
                    else None
                )
                AttentionStore(self.session_dir, writer_epoch=epoch).replace(
                    replace(
                        current,
                        status="resolved",
                        resolved_at=_now(),
                        decision=reply,
                        resolved_by=resolved_by,
                    )
                )
        return None

    @staticmethod
    def _cleanup(path: Path) -> None:
        for child in path.iterdir():
            child.unlink()
        path.rmdir()


def _item_message_id(attention_id: str, reply: str) -> str:
    """The inbox id of one item's reply; the prefix keeps it apart from an older batch id."""
    return hashlib.sha256(
        json.dumps(["in_reply_to_v1", attention_id, reply], separators=(",", ":")).encode()
    ).hexdigest()[:32]


def _reply_section(record: AttentionRecord, reply: str) -> str:
    label = "Decision" if record.kind == "decision" else "Reply"
    return (
        f"Question: {record.title} (id {record.id}, asked {record.created_at})\n"
        f"{label}: {reply}"
    )


def _now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
