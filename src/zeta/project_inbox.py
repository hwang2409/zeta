"""Private file-based inboxes between projects in one Zeta home."""

from __future__ import annotations

import codecs
import datetime as dt
import hashlib
import json
import logging
import os
import re
import shlex
import stat
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Literal, TypedDict

from .core.session_files import (
    SessionError,
    SessionFileTooLarge,
    atomic_publish_file,
    child_directory,
    open_session_file,
    read_session_file,
    reference_publication,
    write_session_file_if_absent,
)
from .project_errors import ProjectNotFoundError, ProjectRegistryBusyError
from .project_inbox_provenance import (
    decorate,
    delegation_enabled,
    is_trusted,
    read_delegations,
)
from .project_inbox_sent import SentLedgerOutcome, SentMessageTracker
from .project_inbox_sent.delivery import SentDelivery
from .project_inbox_sent.generation import InboxGeneration
from .project_inbox_sent.scanner import ProjectInboxScanner  # noqa: F401
from .project_registry import Project, ProjectRegistry, ProjectRegistryError
from .protocol.terminal_error import read_provider_cause
from .relay.message import REPLY_CAUSE_FIELD, address_project
from .session_liveness import session_is_live
from .state_snapshot import timestamp_ns
from .storage_format import (
    CLOSED_VARIANTS,
    FEATURE_EPOCHS,
    StorageFeature,
    feature_enabled,
    mapping_mutations,
    open_writer,
    require_closed_variant,
)

SCHEMA_VERSION = 1
BODY_SPILL_BYTES = 64 * 1024
DONE_HISTORY_LIMIT = 100
SENT_PAGE_LIMIT = 100
_SENT_TRACKING_FILE = "project-inbox-sent.json"
SENT_STATUS_EVENT = "project_inbox_sent_status"
KINDS = frozenset(str(value) for value in CLOSED_VARIANTS["inbox.kind"])
# An operator-retired row is terminal without a consumer: it stays in done as the
# replay fence for its id, so a retry with the same id is never delivered again.
DISPOSITIONS = frozenset(str(value) for value in CLOSED_VARIANTS["inbox.disposition"])
AGENT_ORIGIN = "agent"
USER_ORIGIN = "user"
LEGACY_LOCAL_ORIGIN = "local"
RELAY_ORIGIN = "relay"
_ID = re.compile(r"[0-9a-f]{32}\Z")
_MAX_FILE_BYTES = 10 * 1024 * 1024
_MAX_JSON_DEPTH = 64
_MAX_JSON_NODES = 100_000
_MAX_INVALID_REASON_BYTES = 512
_MAX_INVALID_REPORTS_PER_STATUS = 100
_MAX_LOGGED_INVALID = 1_000
_WAKE_CLAIM_SECONDS = 10
_SNAPSHOT_ATTEMPTS = 3
_LOG = logging.getLogger(__name__)
_LOGGED_INVALID: OrderedDict[
    tuple[str, int, int, str, str, str, int, int, int], None
] = OrderedDict()


class InboxError(ValueError):
    """An inbox operation or stored message was rejected."""


class InboxConflictError(InboxError):
    """A message id already exists at the recipient with different content."""


class InboxBusyError(InboxError):
    """A storage lock was held past the wait deadline; the caller may retry."""

    kind = "inbox_busy"
    retryable = True


class InboxInvalidError(InboxError):
    """A send was rejected by validation; resending the same input fails again."""


class InboxDeliveryPendingError(InboxError):
    """The message is saved as a durable intent and is re-published later; do not resend."""


class InboxDeliveryRetiredError(InboxError):
    """The id names a row the operator retired; this send was not delivered."""

    def __init__(self, message_id: str, disposition: str) -> None:
        self.message_id = message_id
        self.disposition = disposition
        super().__init__(f"not delivered: inbox delivery was {retired_label(disposition)}")


def retired_label(disposition: str) -> str:
    return "discarded" if disposition == "discarded" else "retired"


def disposition(record: Mapping[str, Any]) -> str | None:
    """The operator disposition of a retired row, or None for an ordinary row."""
    value = record.get("disposition")
    return value if isinstance(value, str) else None


class InboxReplyCloseError(InboxError):
    """The reply was delivered; only auto-close failed. Do not resend."""

    def __init__(self, message_id: str, *, pending: bool) -> None:
        self.message_id = message_id
        self.pending = pending
        super().__init__(
            "inbox close pending; it will be retried automatically. Do not resend."
            if pending else
            "inbox close failed; check the original before closing it manually. Do not resend."
        )


class _InboxNotFound(FileNotFoundError):
    """The optional top-level inbox directory does not exist."""


def _now() -> str:
    return (
        dt.datetime.now(dt.UTC)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _text(value: object, field: str, *, empty: bool = False) -> str:
    if not isinstance(value, str) or (not empty and not value) or "\x00" in value:
        raise InboxError(
            f"{field} must be a valid {'possibly empty ' if empty else ''}string"
        )
    return value


def _reply_id(message_id: str) -> str:
    return hashlib.sha256(f"project-inbox-reply:{message_id}".encode()).hexdigest()[:32]


def is_message_id(value: object) -> bool:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _id(value: object, field: str = "message id") -> str:
    if not isinstance(value, str) or not is_message_id(value):
        raise InboxError(f"invalid {field}")
    return value


def _bounded_error(message: str) -> InboxError:
    payload = message.encode("utf-8", errors="replace")
    if len(payload) > _MAX_INVALID_REASON_BYTES:
        message = payload[:_MAX_INVALID_REASON_BYTES].decode("utf-8", errors="ignore")
    return InboxError(message)


@contextmanager
def _storage_errors() -> Iterator[None]:
    try:
        yield
    except InboxError:
        raise
    except ProjectRegistryBusyError as exc:
        raise InboxBusyError("inbox is busy; retry") from exc
    except (OSError, ProjectRegistryError, SessionError) as exc:
        raise InboxError("inbox storage is unsafe or unavailable") from exc


def _validate_json_shape(value: object) -> None:
    stack = [(value, 0)]
    nodes = 0
    while stack:
        current, depth = stack.pop()
        nodes += 1
        if nodes > _MAX_JSON_NODES:
            raise InboxError("inbox message structure is too large")
        if not isinstance(current, (dict, list)):
            continue
        if depth > _MAX_JSON_DEPTH:
            raise InboxError("inbox message nesting is too deep")
        children = current.values() if isinstance(current, dict) else current
        for child in children:
            stack.append((child, depth + 1))


def _validate_inbox_fields(value: dict[str, Any]) -> None:
    origin = _text(value.setdefault("origin", LEGACY_LOCAL_ORIGIN), "message origin")
    if value.get("to_session") is not None:
        _id(value["to_session"], "target session")
    sender = value["from"]
    if not isinstance(sender, dict) or not all(
        field in sender for field in ("project", "session")
    ):
        raise InboxError("invalid message sender")
    _text(sender.get("project"), "sender project")
    _id(sender.get("session"), "sender session")
    if origin == RELAY_ORIGIN:
        if _id(value.get("relay_message_id"), "relay message id") != value["id"]:
            raise InboxError("relay message id does not match inbox id")
        if address_project(sender["project"]) is None:
            raise InboxError("invalid relay sender address")
    elif "relay_message_id" in value:
        raise InboxError("relay message id requires relay origin")
    if REPLY_CAUSE_FIELD in value and (
        origin != RELAY_ORIGIN or read_provider_cause(value[REPLY_CAUSE_FIELD]) is None
    ):
        raise InboxError("invalid relay reply cause")
    _text(value.get("to_project"), "target project")
    kind = value.get("kind")
    if not isinstance(kind, str) or kind not in KINDS:
        raise InboxError("invalid message kind")
    _text(value.get("title"), "title")
    _text(value.get("created_at"), "created_at")
    if "claimer_session" in value:
        _id(value["claimer_session"], "claimer session")
    for field in ("claimed_at", "recovery_note", "outcome", "done_at", "retire_reason"):
        if field in value:
            _text(value[field], field)
    if "disposition" in value:
        try:
            require_closed_variant("inbox.disposition", value["disposition"])
        except ValueError as exc:
            raise InboxError("invalid inbox disposition") from exc
        if "done_at" not in value or "retire_reason" not in value or "claimer_session" in value:
            raise InboxError("invalid retired inbox record")
    if "reply" in value and value["reply"] is not None:
        _text(value["reply"], "reply", empty=True)
    if "reply_id" in value and value["reply_id"] is not None:
        _id(value["reply_id"], "reply id")
    if value.get("in_reply_to") is not None:
        _id(value["in_reply_to"], "in_reply_to")


def _spilled_body(bodies_fd: int, message_id: str, *, resolve: bool = True, cap: int | None = None) -> tuple[str, bool]:
    name = f"{message_id}.txt"
    if resolve and cap is None:
        return read_session_file(bodies_fd, name).decode("utf-8"), False
    with os.fdopen(open_session_file(bodies_fd, name, os.O_RDONLY), "rb") as stream:
        if not resolve:
            return "", False
        assert cap is not None
        data = stream.read(cap + 1)
    truncated = len(data) > cap
    return codecs.getincrementaldecoder("utf-8")().decode(data[:cap], final=not truncated), truncated


def _validate_inbox_body(value, message_id, bodies_fd, resolve_body) -> None:
    body = value["body"]
    if not isinstance(body, dict):
        _text(body, "body", empty=True)
        return
    if body != {"file": f"bodies/{message_id}.txt"} or bodies_fd is None:
        raise InboxError("invalid body reference")
    try:
        text, _ = _spilled_body(bodies_fd, message_id, resolve=resolve_body)
        if resolve_body:
            value["body"] = text
    except (OSError, SessionError, UnicodeDecodeError) as exc:
        raise InboxError("unsafe or missing message body") from exc


def validate_inbox_record(
    value: object,
    name: str,
    *,
    bodies_fd: int | None = None,
    resolve_body: bool = False,
) -> dict[str, Any]:
    """Validate one stored inbox record without changing inbox state."""
    _validate_json_shape(value)
    if not isinstance(value, dict):
        raise InboxError(f"unknown inbox schema: {name}")
    value = dict(value)
    try:
        require_closed_variant("inbox.schema_version", value.get("schema_version"))
    except ValueError as exc:
        raise InboxError(f"unknown inbox schema: {name}") from exc
    message_id = _id(value.get("id"))
    if name != f"{message_id}.json":
        raise InboxError("message id does not match filename")
    required = {
        "schema_version", "id", "from", "to_project", "kind", "title",
        "body", "in_reply_to", "created_at",
    }
    if not required.issubset(value):
        raise InboxError(f"invalid inbox message fields: {name}")
    _validate_inbox_fields(value)
    _validate_inbox_body(value, message_id, bodies_fd, resolve_body)
    return value


def _remove_terminal_body(bodies_fd: int, message_id: str) -> None:
    body_name = f"{message_id}.txt"
    try:
        body_info = os.stat(body_name, dir_fd=bodies_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(body_info.st_mode) or body_info.st_nlink != 1:
        raise InboxError("unsafe done history body")
    os.unlink(body_name, dir_fd=bodies_fd)


def _logical_buckets(result: dict[str, list[dict[str, Any]]]) -> None:
    """A retired row whose move to done was interrupted is already logically done."""
    staged = [record for record in result["new"] if disposition(record) is not None]
    if staged:
        result["new"] = [record for record in result["new"] if disposition(record) is None]
        result["done"].extend(staged)


class InboxSender(TypedDict):
    project: str
    session: str


class InboxMessageSender(TypedDict):
    message_id: str
    sender: InboxSender


class ProjectInbox:
    """Own inbox storage, validation, claiming, completion, and stale recovery."""

    def __init__(
        self,
        registry: ProjectRegistry,
        *,
        sessions_root: Path,
        sent_tracker: SentMessageTracker | None = None,
        receipts: Iterable[tuple[str, str]] = (),
    ):
        self.registry = registry
        self.sessions_root = Path(sessions_root)
        self.sent_tracker = sent_tracker
        self.receipts = tuple(receipts)
        # The feature switch follows the home's observed epoch, so no caller can
        # select an epoch different from the registry (and then silently lose
        # generation-gated delivery).
        self.observed_epoch = registry.observed_storage_epoch
        self.generation = InboxGeneration(
            registry,
            feature_enabled(self.observed_epoch, StorageFeature.INBOX_DURABLE_INTENT),
        )
        self.delivery = SentDelivery(self)

    @property
    def generation_enabled(self) -> bool:
        return self.generation.enabled

    def command(self, project: str, args: str, *, from_session: str | None = None) -> str:
        body = None
        if args.startswith("send ") and " -- " in args:
            prefix, body = args.split(" -- ", 1)
            parts = shlex.split(prefix)
        else:
            parts = shlex.split(args)
        if not parts:
            with _storage_errors():
                project_id = self.registry.select_project_read_only(project).project_id
            return json.dumps(self.snapshot(project_id), indent=2, sort_keys=True)
        if parts[0] == "send":
            in_reply_to = None
            if parts[1:2] == ["--in-reply-to"] and len(parts) > 2:
                in_reply_to = _id(parts[2], "in_reply_to")
                del parts[1:3]
            if body is None or from_session is None or len(parts) != 4:
                raise InboxError(
                    "usage: /inbox send [--in-reply-to <reply-target-id>] <recipient-project> <kind> <title> -- <body>"
                )
            to_session = None
            if in_reply_to is not None:
                from .attention_decisions import live_item_owner

                # Address only a live owner, so only it wakes; otherwise any session may claim the reply.
                to_session = live_item_owner(
                    self.sessions_root.parent, self._resolve_project(parts[1]).project_id, in_reply_to
                )
            try:
                message_id = self.send_user(
                    from_project=project,
                    from_session=from_session,
                    to_project=parts[1],
                    kind=parts[2],
                    title=parts[3],
                    body=body,
                    in_reply_to=in_reply_to,
                    to_session=to_session,
                )
            except InboxReplyCloseError as exc:
                return f"inbox message sent: {exc.message_id}\n{exc}"
            return f"inbox message sent: {message_id}"
        if parts[0] not in {"delegate", "revoke", "delegations"}:
            raise InboxError("usage: /inbox [send|delegate|revoke|delegations]")
        if parts[0] == "delegations":
            if len(parts) != 1:
                raise InboxError("usage: /inbox delegations")
            rows = [
                {"from_project": source, "kind": kind}
                for source, kind in sorted(self._delegations(self._resolve_project(project).project_id))
            ]
            return json.dumps({"delegations": rows}, indent=2, sort_keys=True)
        if len(parts) != 3:
            raise InboxError(f"usage: /inbox {parts[0]} <sender-project> <kind>")
        self.set_delegation(
            project,
            parts[1],
            parts[2],
            enabled=parts[0] == "delegate",
        )
        return f"inbox delegation {parts[0]}d: {parts[1]} {parts[2]}"

    def known_projects(self) -> list[dict[str, str]]:
        return [
            {"id": project.project_id, "name": project.name, "scope": project.scope}
            for project in self.registry.list_projects()
        ]

    def _delegations(self, project_id: str) -> set[tuple[str, str]]:
        return read_delegations(self.registry.root / project_id / "inbox" / "delegations.json")

    def decorate(self, project_id: str, record: dict[str, Any]) -> dict[str, Any]:
        return decorate(self.registry, project_id, record, self._delegations(project_id), self.sessions_root)

    def send(
        self,
        *,
        from_project: str,
        from_session: str,
        to_project: str,
        kind: str,
        title: str,
        body: str,
        in_reply_to: str | None = None,
        message_id: str | None = None,
        to_session: str | None = None,
        on_visible: Callable[[], None] | None = None,
        _origin: str = AGENT_ORIGIN,
    ) -> str:
        message_id, _outcome = self.delivery.deliver_tracked(
            on_visible=on_visible,
            origin=_origin,
            from_project=from_project,
            from_session=from_session,
            to_project=to_project,
            kind=kind,
            title=title,
            body=body,
            in_reply_to=in_reply_to,
            message_id=message_id,
            to_session=to_session,
        )
        return message_id

    def set_delegation(self, recipient: str, sender: str, kind: str, *, enabled: bool) -> None:
        with open_writer(self.registry.root.parent) as lease, self.registry._lease_context(lease):
            if not feature_enabled(lease.observed_epoch, StorageFeature.INBOX_DELEGATION):
                raise InboxError(
                    "inbox delegations require stored-format epoch "
                    f"{FEATURE_EPOCHS[StorageFeature.INBOX_DELEGATION]}"
                )
            return self._set_delegation(recipient, sender, kind, enabled=enabled)

    def _set_delegation(self, recipient: str, sender: str, kind: str, *, enabled: bool) -> None:
        recipient_project = self._resolve_project(recipient).project_id
        sender_project = self._resolve_project(sender).project_id
        try:
            require_closed_variant("inbox.kind", kind)
        except ValueError as exc:
            raise InboxError(f"unknown message kind: {kind}") from exc
        with self._lock(recipient_project, exclusive=True) as project_fd:
            current = self._delegations(recipient_project)
            key = (sender_project, kind)
            if enabled:
                current.add(key)
            else:
                current.discard(key)
            rows = [
                {"from_project": source, "kind": message_kind}
                for source, message_kind in sorted(current)
            ]
            payload = json.dumps(
                {"schema_version": 1, "delegations": rows},
                separators=(",", ":"),
                sort_keys=True,
            ).encode()
            inbox_fd = os.open(
                "inbox", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=project_fd
            )
            try:
                atomic_publish_file(inbox_fd, "delegations.json", payload, sync_directory=True)
            finally:
                os.close(inbox_fd)

    def send_agent(self, **kwargs: Any) -> str:
        return self.send(**kwargs, _origin=AGENT_ORIGIN)

    def send_user(self, **kwargs: Any) -> str:
        return self.send(**kwargs, _origin=USER_ORIGIN)

    def send_agent_with_outcome(self, **kwargs: Any) -> tuple[str, SentLedgerOutcome[None]]:
        return self.send_with_outcome(**kwargs, _origin=AGENT_ORIGIN)

    def send_user_with_outcome(self, **kwargs: Any) -> tuple[str, SentLedgerOutcome[None]]:
        return self.send_with_outcome(**kwargs, _origin=USER_ORIGIN)

    def send_with_outcome(
        self,
        *,
        from_project: str,
        from_session: str,
        to_project: str,
        kind: str,
        title: str,
        body: str,
        in_reply_to: str | None = None,
        message_id: str | None = None,
        to_session: str | None = None,
        _origin: str = AGENT_ORIGIN,
    ) -> tuple[str, SentLedgerOutcome[None]]:
        return self.delivery.deliver_tracked(
            origin=_origin,
            from_project=from_project,
            from_session=from_session,
            to_project=to_project,
            kind=kind,
            title=title,
            body=body,
            in_reply_to=in_reply_to,
            message_id=message_id,
            to_session=to_session,
        )

    def _outgoing(
        self,
        *,
        from_project: str,
        from_session: str,
        to_project: str,
        kind: str,
        title: str,
        body: str,
        in_reply_to: str | None = None,
        message_id: str | None = None,
        to_session: str | None = None,
        origin: str = AGENT_ORIGIN,
    ) -> tuple[str, str, str, str | None, str, dict[str, Any]]:
        try:
            if origin not in {AGENT_ORIGIN, USER_ORIGIN, LEGACY_LOCAL_ORIGIN}:
                raise InboxError("invalid outgoing message origin")
            sender = self._resolve_project(from_project)
            target = self._resolve_project(to_project)
            session = _id(from_session, "session id")
            try:
                require_closed_variant("inbox.kind", kind)
            except ValueError as exc:
                raise InboxError(f"unknown message kind: {kind}") from exc
            title = _text(title, "title")
            body = _text(body, "body", empty=True)
            if in_reply_to is not None:
                in_reply_to = _id(in_reply_to, "in_reply_to")
            message_id = _id(message_id or uuid.uuid4().hex)
            if to_session is not None:
                to_session = _id(to_session, "target session id")
        except InboxError as exc:
            raise InboxInvalidError(str(exc)) from exc
        record: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "id": message_id,
            "from": {"project": sender.project_id, "session": session},
            "to_project": target.project_id,
            "to_session": to_session,
            "kind": kind,
            "title": title,
            "body": body,
            "in_reply_to": in_reply_to,
            "created_at": _now(),
        }
        record.update({"origin": origin}) if delegation_enabled(self.registry) else None
        return session, target.project_id, message_id, to_session, body, record

    def publish_relay_information(
        self,
        record: dict[str, Any],
        *,
        recipient_project: str,
        recipient_session: str,
    ) -> Literal["imported", "duplicate", "retired"]:
        """Validate and import one relay message for the locally joined session."""
        recipient_session = _id(recipient_session, "target session")
        with _storage_errors(), reference_publication(
            self.registry.root.parent,
            self.registry._storage_lease,
            referenced_ids=(recipient_session,),
        ), self._directories(recipient_project, create=True) as dirs:
            from .relay.inbox_record import local_relay_record

            local = local_relay_record(
                record, recipient_project=recipient_project, recipient_session=recipient_session,
                store_cause=feature_enabled(self.observed_epoch, StorageFeature.REPLY_CAUSE),
            )
            return self._publish_outgoing(dirs, local["id"], local["body"], local)

    def _publish_outgoing(
        self,
        dirs: tuple[int, int, int, int, int, int],
        message_id: str,
        body: str,
        record: dict[str, Any],
    ) -> Literal["imported", "duplicate", "retired"]:
        """Publish one message; the caller already holds the target inbox authority.

        ``retired`` means the operator retired this exact message: it is not delivered
        again, and the caller must not wake anyone for it.
        """
        new_fd, claimed_fd, done_fd, bodies_fd, _wake_fd, inbox_fd = dirs
        name = f"{message_id}.json"
        states = (new_fd, claimed_fd, done_fd)
        for directory_fd in states:
            try:
                existing = self._read_record(directory_fd, name, bodies_fd)
            except FileNotFoundError:
                continue
            self._check_duplicate(existing, record)
            # The file was synced before it became visible. The rename may
            # still be uncommitted, and the row could have moved since its
            # first publish. Sync the destination before any possible sources.
            sources = tuple(fd for fd in states if fd != directory_fd)
            for fd in (bodies_fd, directory_fd, *sources, inbox_fd):
                os.fsync(fd)
            return "retired" if disposition(existing) is not None else "duplicate"
        body_bytes = body.encode("utf-8")
        if len(body_bytes) > BODY_SPILL_BYTES:
            body_name = f"{message_id}.txt"
            self._publish_once(bodies_fd, body_name, body_bytes)
            record["body"] = {"file": f"bodies/{body_name}"}
        self.generation.advance(inbox_fd)
        if not self.generation.enabled:
            os.fsync(inbox_fd)  # Persist the new/bodies entries without a generation write.
        self._publish_record(new_fd, name, record)
        return "imported"

    def _retired_match(
        self, dirs: tuple[int, int, int, int, int, int], message_id: str, record: dict[str, Any],
    ) -> str | None:
        """The disposition when ``message_id`` names a retired row with this content.

        A different message under the same id still raises the conflict error.
        """
        name = f"{message_id}.json"
        for directory_fd in dirs[:3]:
            try:
                existing = self._read_record(directory_fd, name, dirs[3])
            except FileNotFoundError:
                continue
            value = disposition(existing)
            if value is not None:
                self._check_duplicate(existing, record)
            return value
        return None

    @staticmethod
    def _check_duplicate(existing: dict[str, Any], expected: dict[str, Any]) -> None:
        fields = (
            "schema_version", "id", "from", "to_project", "to_session", "kind",
            "title", "body", "in_reply_to", "relay_message_id",
        )
        origin = expected.get("origin", LEGACY_LOCAL_ORIGIN)
        if origin == RELAY_ORIGIN:
            fields += ("created_at",)
        if existing["origin"] != origin or any(existing.get(key) != expected.get(key) for key in fields):
            raise InboxConflictError("message id already exists with different content")

    def list(
        self, project: str, *, session_id: str | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        target = self._resolve_project(project)
        invalid: list[dict[str, str]] = []
        with self._directories(target.project_id, create=True) as dirs:
            self._recover_stale(
                *dirs[:3], bodies_fd=dirs[3], inbox_fd=dirs[5], invalid=invalid
            )
            result = {
                "new": self._read_directory(
                    dirs[0], dirs[3], status="new", invalid=invalid
                ),
                "claimed": self._read_directory(
                    dirs[1], dirs[3], status="claimed", invalid=invalid
                ),
                "done": self._read_directory(
                    dirs[2], dirs[3], status="done", invalid=invalid
                ),
                "invalid": invalid,
            }
        _logical_buckets(result)
        if session_id is not None:
            session_id = _id(session_id, "session id")
            for status in ("new", "claimed", "done"):
                result[status] = [
                    record
                    for record in result[status]
                    if record.get("to_session") in {None, session_id}
                ]
        result["done"].sort(key=lambda item: item.get("done_at", ""), reverse=True)
        delegations = self._delegations(target.project_id)
        for status in ("new", "claimed", "done"):
            result[status] = [
                decorate(self.registry, target.project_id, item, delegations, self.sessions_root)
                for item in result[status]
            ]
        return result

    def sent(
        self,
        project: str,
        *,
        session_id: str,
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Return one bounded page resolved from this sender session's tracked IDs."""
        source = self._resolve_project(project)
        session_id = _id(session_id, "session id")
        if type(offset) is not int or offset < 0:
            raise InboxError("offset must be a nonnegative integer")
        if type(limit) is not int or not 1 <= limit <= SENT_PAGE_LIMIT:
            raise InboxError(f"limit must be an integer from 1 to {SENT_PAGE_LIMIT}")

        outcome = self.delivery.tracker_for(session_id).sent_view(
            self, source.project_id, self._receipts_for_session(session_id)
        )
        sent = outcome.result
        page = sent[offset : offset + limit]
        next_offset = offset + len(page)
        return {
            "messages": page,
            "offset": offset,
            "limit": limit,
            "next_offset": next_offset if next_offset < len(sent) else None,
            "total": len(sent),
            "truncated": False,
            **outcome.health.as_dict(),
        }

    def _receipts_for_session(self, session_id: str) -> tuple[tuple[str, str], ...]:
        return self.receipts

    def snapshot(
        self, project_id: str, *, bodies: bool = True
    ) -> dict[str, list[dict[str, Any]]]:
        """Read ``list()``'s view of one canonical project without creating storage.

        No lock, inbox directory, or session metadata lock is created, and no claim
        is recovered. The read retries while the inbox changes, like the serve state
        readers, and reports busy instead of a torn view.
        """
        with _storage_errors():
            for _ in range(_SNAPSHOT_ATTEMPTS):
                before = self._inbox_stamp(project_id)
                try:
                    result = self._snapshot_once(project_id, bodies=bodies)
                except (InboxError, OSError):
                    if self._inbox_stamp(project_id) == before:
                        raise
                    continue
                if self._inbox_stamp(project_id) == before:
                    break
            else:
                raise InboxBusyError("inbox changed during read; retry")
        return result

    def _inbox_stamp(self, project_id: str) -> object:
        """What a snapshot depends on. Unlike ``state_generation`` it ignores the
        project directory's own mtime, which other domains' lock and link files
        change all the time while a session runs."""
        from .state_snapshot import stamps

        project = self.registry.root / project_id
        inbox = project / "inbox"
        try:
            identity = os.stat(project, follow_symlinks=False).st_ino
        except FileNotFoundError:
            identity = None
        return (
            self.generation.project_generation(project_id),
            identity,
            stamps([project / "project.json", inbox, inbox / "delegations.json",
                    *(inbox / status for status in ("new", "claimed", "done", "bodies"))]),
        )

    def _snapshot_once(self, project_id: str, *, bodies: bool) -> dict[str, list[dict[str, Any]]]:
        invalid: list[dict[str, str]] = []
        with self.registry.state_project_fd(project_id) as project_fd:
            try:
                with self._directory_handles(project_fd, create=False) as dirs:
                    result = {
                        status: self._read_directory(
                            dirs[index], dirs[3], status=status, invalid=invalid,
                            resolve_body=bodies,
                        )
                        for index, status in enumerate(("new", "claimed", "done"))
                    }
            except _InboxNotFound:
                return {"new": [], "claimed": [], "done": [], "invalid": []}
        _logical_buckets(result)
        result["done"].sort(key=lambda item: item.get("done_at", ""), reverse=True)
        delegations = self._delegations(project_id)
        for status in ("new", "claimed", "done"):
            result[status] = [
                decorate(self.registry, project_id, item, delegations, self.sessions_root, snapshot=True)
                for item in result[status]
            ]
        result["invalid"] = invalid
        return result

    def state_generation(self, project_id: str) -> object:
        from .state_snapshot import stamps

        project = self.registry.root / project_id
        inbox = project / "inbox"
        return (
            self.generation.project_generation(project_id),
            stamps([project, project / "project.json", inbox, inbox / "delegations.json",
                    *(inbox / status for status in ("new", "claimed", "done", "bodies"))]),
        )

    def state_rows(
        self, project_id: str, *, status: str | None = None, message_id: str | None = None,
        reply_cause: bool = False,
    ) -> list[dict[str, Any]] | dict[str, Any] | None:
        """Read metadata or one explicit body without claim recovery or locks."""
        from .state_snapshot import BODY_BYTES, clip

        if message_id is not None:
            _id(message_id)
        try:
            with self.registry.state_project_fd(project_id) as fd, self._directory_handles(fd, create=False) as dirs:
                delegations = self._delegations(project_id)
                rows = []
                for index, state in enumerate(("new", "claimed", "done")):
                    if status is not None and state != status:
                        continue
                    names = os.listdir(dirs[index]) if message_id is None else [f"{message_id}.json"]
                    for name in names:
                        if not name.endswith(".json"):
                            continue
                        try:
                            record = self._read_record(dirs[index], name, dirs[3], resolve_body=False)
                        except FileNotFoundError:
                            continue
                        if record["to_project"] != project_id:
                            raise InboxError("inbox recipient does not match project")
                        body = record["body"]
                        decorated = decorate(
                            self.registry, project_id, record, delegations, self.sessions_root, snapshot=True
                        )
                        if disposition(record) is not None and state == status == "new":
                            continue  # an interrupted retirement is logically done
                        row = {
                            "message_id": record["id"], "project_id": project_id,
                            "kind": record["kind"],
                            "status": "done" if disposition(record) is not None else state,
                            "sender": record["from"]["project"], "summary": clip(record["title"], 512)[0],
                            "created_ns": timestamp_ns(record["created_at"]),
                            "updated_ns": timestamp_ns(record.get("done_at", record.get("claimed_at", record["created_at"]))),
                            "trusted_assignment": is_trusted(decorated),
                            "has_body": bool(body),
                        }
                        if record["origin"] == RELAY_ORIGIN:
                            row.update(origin=RELAY_ORIGIN, relay_message_id=record["relay_message_id"])
                        if reply_cause and REPLY_CAUSE_FIELD in record:
                            row[REPLY_CAUSE_FIELD] = record[REPLY_CAUSE_FIELD]
                        if message_id is not None:
                            if isinstance(body, dict):
                                body, truncated = _spilled_body(dirs[3], message_id, cap=BODY_BYTES)
                            else:
                                body, truncated = clip(body, BODY_BYTES)
                            return {"message": row, "body": body, "truncated": truncated}
                        rows.append(row)
                return rows if message_id is None else None
        except _InboxNotFound:
            return [] if message_id is None else None

    def message(
        self, project: str, message_id: str, *, resolve_body: bool = True
    ) -> tuple[str, dict[str, Any]] | None:
        """Find one message of a project id in new, claimed, or done; None once it is gone."""
        return self.messages(project, (message_id,), resolve_body=resolve_body).get(message_id)

    def messages(
        self, project: str, message_ids: Iterable[str], *, resolve_body: bool = True
    ) -> dict[str, tuple[str, dict[str, Any]]]:
        """Find messages of a project id in new, claimed, or done under one read lock.

        Ids that are gone are absent from the result.
        """
        names = {message_id: f"{_id(message_id)}.json" for message_id in message_ids}
        found: dict[str, tuple[str, dict[str, Any]]] = {}
        with _storage_errors(), self._lock(project, exclusive=False) as project_fd:
            try:
                with self._directory_handles(project_fd, create=False) as dirs:
                    for message_id, name in names.items():
                        for index, status in enumerate(("new", "claimed", "done")):
                            try:
                                record = self._read_record(
                                    dirs[index], name, dirs[3], resolve_body=resolve_body
                                )
                            except FileNotFoundError:
                                continue
                            found[message_id] = (
                                "done" if disposition(record) is not None else status, record
                            )
                            break
            except _InboxNotFound:
                pass
        return found

    def _read_tracked_message(
        self,
        source_project: str,
        source_session: str,
        target_project: str,
        message_id: str,
    ) -> tuple[str, dict[str, Any]] | None:
        found = self.message(target_project, message_id, resolve_body=False)
        if found is not None and found[1].get("from") != {
            "project": source_project,
            "session": source_session,
        }:
            raise InboxError("tracked sent message has another sender")
        return found

    def new_ids(
        self, project: str, *, session_id: str | None = None
    ) -> tuple[str, ...]:
        from .project_inbox_replies import poll_snapshot

        return tuple(
            message["message_id"]
            for message in poll_snapshot(self, project, session_id=session_id).messages
        )

    def claim_wake(self, project: str, message_ids: tuple[str, ...]) -> bool:
        """Atomically claim one short-lived model wake for an inbox change."""
        target = self._resolve_project(project)
        if not message_ids:
            return False
        digest = hashlib.sha256("\n".join(message_ids).encode()).hexdigest()
        name = f"{digest}.wake"
        now_ns = time.time_ns()
        self._ensure_directories(target.project_id)
        with self._directories(target.project_id, create=True) as dirs:
            wake_fd = dirs[4]
            for existing in os.listdir(wake_fd):
                info = os.stat(existing, dir_fd=wake_fd, follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise InboxError("unsafe inbox wake claim")
                if now_ns - info.st_mtime_ns > _WAKE_CLAIM_SECONDS * 1_000_000_000:
                    os.unlink(existing, dir_fd=wake_fd)
            try:
                fd = open_session_file(
                    wake_fd, name, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                )
            except FileExistsError:
                return False
            self.generation.advance(dirs[5])
            with os.fdopen(fd, "wb") as stream:
                stream.write(b"wake\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.fsync(wake_fd)
            return True

    def claim(
        self, project: str, message_id: str, session_id: str
    ) -> dict[str, Any] | None:
        target = self._resolve_project(project)
        message_id = _id(message_id)
        session_id = _id(session_id, "session id")
        name = f"{message_id}.json"
        with reference_publication(
            self.registry.root.parent,
            self.registry._storage_lease,
            referenced_ids=(session_id,),
        ), self._directories(target.project_id, create=True) as dirs:
            new_fd, claimed_fd, _done_fd, bodies_fd = dirs[:4]
            try:
                record = self._read_record(new_fd, name, bodies_fd, resolve_body=False)
            except FileNotFoundError:
                return None
            except InboxError as exc:
                self._report_invalid([], new_fd, "new", name, exc)
                return None
            if disposition(record) is not None:
                return None  # retired; its move to done was interrupted
            # claiming only acknowledges a message; the result keeps its
            # authority, so claimed information is still never an assignment.
            target_session = record.get("to_session")
            if target_session is not None and target_session != session_id:
                raise InboxError("message is addressed to another session")
            try:
                self.generation.advance(dirs[5])
                os.rename(name, name, src_dir_fd=new_fd, dst_dir_fd=claimed_fd)
            except OSError as exc:
                if exc.errno in {2, 17}:
                    return None
                raise InboxError("could not claim message") from exc
            record["claimer_session"] = session_id
            record["claimed_at"] = _now()
            self._publish_record(claimed_fd, name, record)
            os.fsync(new_fd)
            return self.decorate(
                target.project_id, self._read_record(claimed_fd, name, bodies_fd)
            )

    def _select_terminal_records(self, project_id, remove_ids, charge):
        selected = []
        with self._held_directories(project_id) as dirs:
            _new_fd, _claimed_fd, done_fd, bodies_fd = dirs[:4]
            for name in sorted(os.listdir(done_fd)):
                charge()
                if not name.endswith(".json"):
                    raise InboxError(f"unexpected inbox file: {name}")
                record = self._read_record(
                    done_fd, name, bodies_fd, resolve_body=False
                )
                sender = record["from"]
                assert isinstance(sender, dict)
                if disposition(record) is None and (
                    sender["session"] in remove_ids
                    or record.get("to_session") in remove_ids
                    or record.get("claimer_session") in remove_ids
                ):
                    selected.append(record)
        return selected

    def _remove_sender_history(self, selected, charge) -> None:
        by_sender: dict[str, list[str]] = {}
        for record in selected:
            sender = record["from"]
            assert isinstance(sender, dict)
            by_sender.setdefault(str(sender["session"]), []).append(record["id"])
        for sender_id, message_ids in by_sender.items():
            charge()
            tracker = SentMessageTracker(
                self.sessions_root,
                sender_id,
                observed_epoch=self.observed_epoch,
            )
            if tracker.path.exists():
                tracker.remove_terminal(
                    message_ids,
                    _storage_lease=self.registry._storage_lease,
                )

    def _delete_terminal_records(self, project_id, selected, charge) -> None:
        with self._held_directories(project_id) as dirs:
            _new_fd, _claimed_fd, done_fd, bodies_fd = dirs[:4]
            for selected_record in selected:
                charge()
                name = f"{selected_record['id']}.json"
                record = self._read_record(
                    done_fd, name, bodies_fd, resolve_body=False
                )
                if record != selected_record:
                    raise InboxError("terminal inbox record changed during cleanup")
                os.unlink(name, dir_fd=done_fd)
                _remove_terminal_body(bodies_fd, selected_record["id"])
            os.fsync(done_fd)
            os.fsync(bodies_fd)

    def remove_terminal_session_references(
        self,
        project_ids: tuple[str, ...],
        session_ids: tuple[str, ...],
        *,
        charge: Callable[[], None],
    ) -> None:
        """Durably remove terminal rows and their external sender history."""
        remove_ids = set(session_ids)
        if any(
            not isinstance(session_id, str)
            or not session_id
            or len(session_id) > 4_096
            or "/" in session_id
            or "\x00" in session_id
            for session_id in remove_ids
        ):
            raise InboxError("invalid retention session id")
        if not remove_ids:
            return
        for project_id in project_ids:
            charge()
            selected = self._select_terminal_records(project_id, remove_ids, charge)
            self._remove_sender_history(selected, charge)
            if selected:
                self._delete_terminal_records(project_id, selected, charge)

    def done(
        self,
        project: str,
        message_id: str,
        session_id: str,
        outcome: str,
        *,
        reply: str | None = None,
    ) -> dict[str, Any]:
        message, _sent_outcome = self.done_with_outcome(
            project, message_id, session_id, outcome, reply=reply
        )
        return message

    def done_with_outcome(
        self,
        project: str,
        message_id: str,
        session_id: str,
        outcome: str,
        *,
        reply: str | None = None,
    ) -> tuple[dict[str, Any], SentLedgerOutcome[None] | None]:
        target = self._resolve_project(project)
        message_id = _id(message_id)
        session_id = _id(session_id, "session id")
        outcome = _text(outcome, "outcome")
        if reply is not None:
            reply = _text(reply, "reply", empty=True)
        name = f"{message_id}.json"
        reply_id = _reply_id(message_id) if reply is not None else None
        with self._directories(target.project_id, create=True) as dirs:
            _new_fd, claimed_fd, done_fd, bodies_fd = dirs[:4]
            already_done = False
            try:
                record = self._read_record(
                    claimed_fd, name, bodies_fd, resolve_body=False
                )
            except FileNotFoundError:
                try:
                    record = self._read_record(
                        done_fd, name, bodies_fd, resolve_body=False
                    )
                except FileNotFoundError as exc:
                    raise InboxError("claimed message was not found") from exc
                already_done = True
            if record.get("claimer_session") != session_id:
                raise InboxError("message is claimed by another session")
            if record["origin"] == RELAY_ORIGIN and reply is not None:
                raise InboxError("answer with the relay tool's send (in_reply_to); complete the inbox record without reply")
            if already_done:
                if (
                    record.get("outcome") != outcome
                    or record.get("reply") != reply
                    or record.get("reply_id") != reply_id
                ):
                    raise InboxError("completed message has different result")
            else:
                record["outcome"] = outcome
                record["reply"] = reply
                record["reply_id"] = reply_id
                record["done_at"] = _now()
                self.generation.advance(dirs[5])
                self._publish_record(claimed_fd, name, record)
                try:
                    os.rename(name, name, src_dir_fd=claimed_fd, dst_dir_fd=done_fd)
                except OSError as exc:
                    raise InboxError("could not complete message") from exc
                os.fsync(done_fd)
                os.fsync(claimed_fd)
                self._prune_done(done_fd, bodies_fd)
            completed = self.decorate(
                target.project_id, self._read_record(done_fd, name, bodies_fd)
            )
        sent_outcome = None
        if reply is not None:
            sender = record["from"]
            assert isinstance(sender, dict)
            _reply_id_value, sent_outcome = self.send_agent_with_outcome(
                from_project=target.project_id,
                from_session=session_id,
                to_project=str(sender["project"]),
                kind="reply",
                title=f"Re: {record['title']}",
                body=reply,
                in_reply_to=message_id,
                message_id=reply_id,
            )
        return completed, sent_outcome

    def claim_resident_replies(
        self, project_id: str, session_id: str, outcomes: Mapping[str, str],
    ) -> frozenset[str]:
        """Claim durable terminal intents; return IDs with an exact existing done record."""
        session_id = _id(session_id, "session id")
        with reference_publication(
            self.registry.root.parent,
            self.registry._storage_lease,
            referenced_ids=(session_id,),
        ), self._directories(project_id, create=True) as dirs:
            records = self._resident_reply_records(dirs, session_id, outcomes)
            pending = {
                name: dict(record, claimer_session=session_id, claimed_at=_now())
                for name, (status, record) in records.items() if status == "new"
            }
            if pending:
                self.generation.advance(dirs[5])
                self._publish_and_move(dirs[0], dirs[1], pending)
            return frozenset(name[:-5] for name, (status, _) in records.items() if status == "done")

    def complete_resident_replies(
        self, project_id: str, session_id: str, outcomes: Mapping[str, str],
    ) -> None:
        """Make a bounded batch of accepted relay replies durable before ledger retirement."""
        session_id = _id(session_id, "session id")
        with self._directories(project_id, create=True) as dirs:
            records = self._resident_reply_records(dirs, session_id, outcomes)
            if any(status == "new" for status, _ in records.values()):
                raise InboxError("accepted resident reply has no claimed or done record")
            pending = {
                name: dict(record, outcome=outcomes[name[:-5]], reply=None, reply_id=None, done_at=_now())
                for name, (status, record) in records.items() if status == "claimed"
            }
            _, claimed_fd, done_fd, bodies_fd = dirs[:4]
            if pending:
                self.generation.advance(dirs[5])
                self._publish_and_move(claimed_fd, done_fd, pending)
            else:
                # An earlier batch might have stopped between rename and fsync.
                os.fsync(done_fd)
                os.fsync(claimed_fd)
            # This chunk can restart with every member still in the ledger.
            # Never prune its proof, even if a clock change aged a done row.
            self._prune_done(done_fd, bodies_fd, keep=set(records))

    def _resident_reply_records(
        self, dirs: tuple[int, int, int, int, int, int], session_id: str, outcomes: Mapping[str, str],
    ) -> dict[str, tuple[str, dict[str, Any]]]:
        if not 0 < len(outcomes) <= DONE_HISTORY_LIMIT:
            raise ValueError("resident reply batch exceeds inbox history capacity")
        records = {}
        for aid, outcome in outcomes.items():
            name = f"{_id(aid)}.json"
            for fd, status in zip(dirs[:3], ("new", "claimed", "done"), strict=True):
                try:
                    record = self._read_record(fd, name, dirs[3], resolve_body=False)
                except FileNotFoundError:
                    continue
                if record["origin"] != RELAY_ORIGIN or record.get("to_session") != session_id:
                    raise InboxError("resident reply has conflicting origin or target")
                if status != "new" and record.get("claimer_session") != session_id:
                    raise InboxError("resident reply has conflicting claimer")
                if status == "done" and (
                    record.get("outcome") != outcome
                    or record.get("reply") is not None
                    or record.get("reply_id") is not None
                ):
                    raise InboxError("resident reply has conflicting completed result")
                records[name] = (status, record)
                break
            else:
                raise InboxError("resident reply is missing from inbox")
        return records

    def _publish_and_move(
        self, src_fd: int, dst_fd: int, records: Mapping[str, dict[str, Any]],
    ) -> None:
        for name, record in records.items():
            self._publish_record(src_fd, name, record, sync_directory=False)
        # Each replacement fsyncs its file. Make all source entries durable
        # before moving them, and persist the destination before the removals.
        os.fsync(src_fd)
        for name in records:
            os.rename(name, name, src_dir_fd=src_fd, dst_dir_fd=dst_fd)
        os.fsync(dst_fd)
        os.fsync(src_fd)

    def _resolve_project(self, value: str) -> Project:
        _text(value, "project")
        try:
            return self.registry.show_project(value)
        except ProjectNotFoundError:
            matches = [
                project
                for project in self.registry.list_projects()
                if project.name == value
            ]
            if len(matches) != 1:
                raise InboxError(f"project not found: {value}") from None
            return matches[0]

    def _ensure_directories(self, project_id: str) -> None:
        inbox = self.registry.root / project_id / "inbox"
        if all(
            (inbox / name).is_dir()
            for name in ("new", "claimed", "done", "bodies", "wake")
        ):
            return
        with self._directories(project_id, create=True):
            pass

    @contextmanager
    def _directory_handles(
        self, project_fd: int, *, create: bool
    ) -> Iterator[tuple[int, int, int, int, int, int]]:
        with ExitStack() as stack:
            project_fd = os.dup(project_fd)
            stack.callback(os.close, project_fd)
            try:
                inbox_fd = stack.enter_context(
                    child_directory(project_fd, "inbox", create=create)
                )
            except FileNotFoundError as exc:
                if create:
                    raise
                raise _InboxNotFound from exc
            try:
                fds = tuple(
                    stack.enter_context(child_directory(inbox_fd, name, create=create))
                    for name in ("new", "claimed", "done", "bodies", "wake")
                )
            except FileNotFoundError as exc:
                # A lock or delegations written before the first message hold no rows.
                if create or not set(os.listdir(inbox_fd)) <= {".lock", "delegations.json"}:
                    raise
                raise _InboxNotFound from exc
            yield (*fds, inbox_fd)  # type: ignore[misc]

    @contextmanager
    def _lock(self, project_id: str, *, exclusive: bool) -> Iterator[int]:
        with self.registry._project_lock(
            project_id, "inbox", exclusive=exclusive
        ) as project_fd:
            yield project_fd

    @contextmanager
    def _directories(
        self, project_id: str, *, create: bool
    ) -> Iterator[tuple[int, int, int, int, int, int]]:
        if not create:
            raise AssertionError(
                "read operations must use the registry read transaction"
            )
        with _storage_errors(), self._held_directories(project_id) as fds:
            yield fds

    @contextmanager
    def _held_directories(
        self, project_id: str
    ) -> Iterator[tuple[int, int, int, int, int, int]]:
        """Hold the exclusive inbox authority; only acquisition errors are translated."""
        with ExitStack() as stack:
            with _storage_errors():
                project_fd = stack.enter_context(self._lock(project_id, exclusive=True))
                fds = stack.enter_context(
                    self._directory_handles(project_fd, create=True)
                )
            yield fds

    def _publish_record(
        self,
        directory_fd: int,
        name: str,
        record: dict[str, Any],
        *,
        delete: Iterable[str] = (),
        sync_directory: bool = True,
    ) -> None:
        self.registry._writer_lease().publish_json(
            directory_fd,
            name,
            mapping_mutations(record, delete=delete),
            lambda fd, filename, data: atomic_publish_file(
                fd, filename, data, sync_directory=sync_directory
            ),
        )

    @staticmethod
    def _publish_once(directory_fd: int, name: str, data: bytes) -> None:
        if write_session_file_if_absent(directory_fd, name, data):
            return
        if read_session_file(directory_fd, name) != data:
            raise InboxError("existing inbox file has different content")
        # The link can be visible after its directory sync failed.
        os.fsync(directory_fd)

    def _read_record(
        self,
        directory_fd: int,
        name: str,
        bodies_fd: int,
        *,
        resolve_body: bool = True,
    ) -> dict[str, Any]:
        """Load one record while containing every file-specific failure."""
        try:
            return self._load_record(
                directory_fd, name, bodies_fd, resolve_body=resolve_body
            )
        except FileNotFoundError:
            raise
        except Exception as exc:
            if isinstance(exc, InboxError):
                error = _bounded_error(str(exc))
            else:
                error = _bounded_error(f"malformed inbox message: {name}")
            raise error from exc

    def _load_record(
        self,
        directory_fd: int,
        name: str,
        bodies_fd: int,
        *,
        resolve_body: bool,
    ) -> dict[str, Any]:
        try:
            data = read_session_file(directory_fd, name, limit=_MAX_FILE_BYTES)
        except SessionFileTooLarge as exc:
            raise InboxError(f"inbox message is too large: {name}") from exc
        return validate_inbox_record(
            json.loads(data), name, bodies_fd=bodies_fd, resolve_body=resolve_body
        )

    def _read_directory(
        self,
        directory_fd: int,
        bodies_fd: int,
        *,
        status: str,
        invalid: list[dict[str, str]],
        resolve_body: bool = True,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        records = []
        names = os.listdir(directory_fd)
        if limit is not None:
            names.sort(
                key=lambda name: (
                    os.stat(
                        name, dir_fd=directory_fd, follow_symlinks=False
                    ).st_mtime_ns
                ),
                reverse=True,
            )
            names = names[:limit]
        else:
            names.sort()
        for name in names:
            try:
                if not name.endswith(".json"):
                    raise InboxError(f"unexpected inbox file: {name}")
                record = self._read_record(
                    directory_fd, name, bodies_fd, resolve_body=resolve_body
                )
            except InboxError as exc:
                self._report_invalid(invalid, directory_fd, status, name, exc)
                continue
            records.append(record)
        return records

    def _report_invalid(
        self,
        invalid: list[dict[str, str]],
        directory_fd: int,
        status: str,
        name: str,
        error: InboxError,
    ) -> None:
        reason = str(error)
        entry = {"filename": name, "reason": reason, "status": status}
        if (
            entry not in invalid
            and sum(item["status"] == status for item in invalid)
            < _MAX_INVALID_REPORTS_PER_STATUS
        ):
            invalid.append(entry)

        directory = os.fstat(directory_fd)
        try:
            file_state = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            file_identity = (
                file_state.st_ino,
                file_state.st_size,
                file_state.st_mtime_ns,
            )
        except OSError:
            file_identity = (0, 0, 0)
        log_key = (
            os.fspath(self.registry.root),
            directory.st_dev,
            directory.st_ino,
            status,
            name,
            reason,
            *file_identity,
        )
        if log_key in _LOGGED_INVALID:
            _LOGGED_INVALID.move_to_end(log_key)
            return
        _LOGGED_INVALID[log_key] = None
        if len(_LOGGED_INVALID) > _MAX_LOGGED_INVALID:
            _LOGGED_INVALID.popitem(last=False)
        _LOG.warning(
            "Skipping invalid project inbox message %s/%s: %s",
            status,
            name,
            reason,
        )

    def _session_alive(self, session_id: str) -> bool:
        return session_is_live(self.sessions_root / session_id)

    def _recover_stale(
        self,
        new_fd: int,
        claimed_fd: int,
        done_fd: int,
        *,
        bodies_fd: int,
        inbox_fd: int,
        invalid: list[dict[str, str]],
    ) -> None:
        del done_fd
        for name in list(os.listdir(claimed_fd)):
            try:
                record = self._read_record(
                    claimed_fd, name, bodies_fd, resolve_body=False
                )
            except InboxError as exc:
                self._report_invalid(invalid, claimed_fd, "claimed", name, exc)
                continue
            claimer = record.get("claimer_session")
            if isinstance(claimer, str) and self._session_alive(claimer):
                continue
            self.generation.advance(inbox_fd)
            record.pop("claimer_session", None)
            claimed_at = record.pop("claimed_at", None)
            record["recovery_note"] = (
                f"Returned from stale claim{f' made at {claimed_at}' if claimed_at else ''}."
            )
            self._publish_record(
                claimed_fd,
                name,
                record,
                delete=("claimer_session", "claimed_at"),
            )
            os.rename(name, name, src_dir_fd=claimed_fd, dst_dir_fd=new_fd)
            os.fsync(new_fd)

    def _prune_done(
        self, done_fd: int, bodies_fd: int, *, keep: set[str] | None = None,
    ) -> None:
        invalid: list[dict[str, str]] = []
        valid_names = []
        for name in os.listdir(done_fd):
            if not name.endswith(".json"):
                continue
            try:
                record = self._read_record(done_fd, name, bodies_fd, resolve_body=False)
            except InboxError as exc:
                self._report_invalid(invalid, done_fd, "done", name, exc)
                continue
            if disposition(record) is None:  # a retired row is a fence, never history
                valid_names.append(name)
        names = sorted(
            valid_names,
            key=lambda name: (
                keep is not None and name in keep,
                os.stat(name, dir_fd=done_fd, follow_symlinks=False).st_mtime_ns,
            ),
            reverse=True,
        )
        for name in names[DONE_HISTORY_LIMIT:]:
            info = os.stat(name, dir_fd=done_fd, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise InboxError("unsafe done history file")
            os.unlink(name, dir_fd=done_fd)
            body_name = f"{name.removesuffix('.json')}.txt"
            try:
                body_info = os.stat(body_name, dir_fd=bodies_fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(body_info.st_mode) or body_info.st_nlink != 1:
                raise InboxError("unsafe done history body")
            os.unlink(body_name, dir_fd=bodies_fd)
