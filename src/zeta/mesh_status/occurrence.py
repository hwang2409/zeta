"""Closed turn binding and terminal records in the session transcript."""

import re
from dataclasses import dataclass

from ..authority import wire as w
from .wake_facts import RequestWake

ROW = "wake_occurrence"
_TURN_ID = re.compile(r"[0-9a-f]{32}").fullmatch
STATES = {"completed": "completed", "user_stop": "cancelled", "error": "failed", "disconnect": "failed"}


@dataclass(frozen=True, slots=True)
class TurnBinding:
    turn_id: str
    source: str | None
    notify: bool = False

    def record(self):
        return {"op": "begin", "turn_id": self.turn_id} | RequestWake(self.source, self.notify).record()


@dataclass(frozen=True, slots=True)
class RetryBatch:
    origin: str
    ids: tuple[str, ...]
    state: str


def validate(row):
    w.require(type(row) is dict and type(row.get("turn_id")) is str and _TURN_ID(row["turn_id"]) is not None)
    op = w.enum(row.get("op"), ("begin", "terminal", "settle"))
    if op == "begin":
        w.exact(row, "op turn_id request_source notify_on_complete")
        RequestWake(row["request_source"], row["notify_on_complete"])
    elif op == "terminal":
        w.exact(row, "op turn_id state")
        w.enum(row["state"], set(STATES.values()))
    else:
        w.exact(row, "op turn_id kind id outcome")
        w.enum(row["kind"], ("child", "notification"))
        w.require(type(row["id"]) is str and 0 < len(row["id"].encode()) <= 256)
        w.enum(row["outcome"], ("completed", "failed", "cancelled", "superseded"))
    w.require(len(w.canonical(row)) <= 1024)


def child_origin(value, child_id):
    row = w.exact(value, "origin_turn_id transfer")
    origin = row["origin_turn_id"]
    w.require(type(origin) is str and _TURN_ID(origin) is not None)
    w.require(type(child_id) is str and 0 < len(child_id.encode()) <= 256)
    if row["transfer"] is not None:
        transfer = w.exact(row["transfer"], "state to_session_id")
        w.require(transfer["state"] == "transferred")
        w.oid(transfer["to_session_id"])
    w.require(len(w.canonical(row)) <= 640)
    return row


def notification_record(row):
    w.exact(row, "origin_turn_id notification_id retry_state")
    origin = row["origin_turn_id"]
    w.require(type(origin) is str and _TURN_ID(origin) is not None)
    w.oid(row["notification_id"])
    w.enum(row["retry_state"], ("reserved", "runnable", "waiting", "completed", "failed", "cancelled", "transferred"))


def notification_reservations(turn_id, ids, fold):
    w.require(fold.wake_binding is not None and turn_id == fold.wake_binding["turn_id"], "occurrence_conflict")
    records = [{"origin_turn_id": turn_id, "notification_id": key, "retry_state": "reserved"}
               for key in sorted(set(ids)) if key not in fold.wake_notifications]
    w.require(len(fold.wake_notifications) + len(records) <= 32, "occurrence_capacity")
    validate_notifications(records)
    return records


def validate_notifications(records):
    w.sequence(records, notification_record, 32, order=lambda row: row["notification_id"])
    w.require(len(w.canonical(records)) <= 16 * 1024)


NOTIFICATION_NEXT = {
    "reserved": frozenset({"runnable", "waiting", "cancelled", "transferred"}),
    "runnable": frozenset({"waiting", "completed", "failed", "cancelled", "transferred"}),
    "waiting": frozenset({"runnable", "failed", "cancelled", "transferred"}),
}


def notification_transition(previous, record):
    w.require(previous["origin_turn_id"] == record["origin_turn_id"], "occurrence_conflict")
    state = previous["retry_state"]
    w.require(state == record["retry_state"] or record["retry_state"] in NOTIFICATION_NEXT.get(state, ()),
              "occurrence_conflict")


def retry_state_only(metadata):
    identity = metadata.get("zeta.step_delivery")
    return type(identity) is dict and len(identity) == 1 and "wake_retry" in identity


def validate_retry_state_metadata(metadata):
    from ..storage_format import reject_unknown_keys

    reject_unknown_keys(metadata, "wake_retry_message_metadata")
    w.require(retry_state_only(metadata), "invalid_wake_retry_record")
    records = metadata["zeta.step_delivery"]["wake_retry"]
    validate_notifications(records)
    w.require(bool(records), "invalid_wake_retry_record")


def settlement(turn_id, kind, identity, outcome):
    row = {"op": "settle", "turn_id": turn_id, "kind": kind, "id": identity, "outcome": outcome}
    validate(row)
    return row


def child_state(owner_dir, marker_key, marker):
    """Read durable lifecycle evidence; never apply the live/orphan projection."""
    from pathlib import Path

    from ..core.agent_state import (
        LoadedAgentLifecycle,
        MissingAgentLifecycle,
        _parse_agent_state,
        read_agent_lifecycle_state,
    )
    from ..core.checkpoints import load_session_json
    from ..core.child_runs import child_run_path
    from ..core.session_files import read_session_file, session_root

    identity = marker.get("child_instance_id", marker_key)
    try:
        path = child_run_path(owner_dir, identity)
        w.require(path == Path(marker["child_session_path"]), "wake_source_unavailable")
        with session_root(path) as fd:
            evidence = read_agent_lifecycle_state(fd, path / "agent_lifecycle.json")
            if isinstance(evidence, MissingAgentLifecycle):
                try:
                    data = load_session_json(read_session_file(fd, "session_state.json", limit=2 * 1024 * 1024))
                except FileNotFoundError:
                    return "never_started"
                state = _parse_agent_state(data, path / "session_state.json")
                if cancelled := state["agent_canceled"]:
                    w.require(cancelled["tool_call_id"] == marker["tool_call"]["id"], "wake_source_unavailable")
                    return "cancelled"
    except FileNotFoundError:
        return "never_started"
    except (OSError, ValueError) as exc:
        raise w.AuthorityRefusal("wake_source_unavailable") from exc
    if isinstance(evidence, MissingAgentLifecycle):
        return "never_started"
    w.require(isinstance(evidence, LoadedAgentLifecycle) and evidence.value.get("handle") == identity,
              "wake_source_unavailable")
    return {"completed": "completed", "failed": "failed", "canceled": "cancelled"}.get(evidence.value["state"], "live")


def child_owners(store):
    """Read the reachable owner graph under the occurrence fence, not past runs."""
    from contextlib import ExitStack
    from pathlib import Path

    from ..core.agent_state import _parse_agent_state
    from ..core.checkpoints import load_session_json
    from ..core.child_runs import child_run_path
    from ..core.session_files import child_directory, read_session_file, session_root

    root = store.session_dir
    while root.parent.name == "agents":
        root = root.parent.parent
    queue, visited, owners = [root], set(), {}
    with session_root(root) as root_fd:
        while queue:
            path = queue.pop()
            if path in visited:
                continue
            visited.add(path)
            w.require(len(visited) <= 65, "wake_source_unavailable")
            try:
                with ExitStack() as stack:
                    fd = root_fd
                    for name in path.relative_to(root).parts:
                        fd = stack.enter_context(child_directory(fd, name))
                    data = load_session_json(read_session_file(fd, "session_state.json", limit=2 * 1024 * 1024))
            except FileNotFoundError:
                continue
            w.require(type(data) is dict, "wake_source_unavailable")
            markers = _parse_agent_state(data, path / "session_state.json")["agent_children"]
            for key, marker in markers.items():
                identity = marker.get("child_instance_id", key)
                w.require(identity == key and "wake_origin" in marker, "wake_source_unavailable")
                child_path = child_run_path(path, identity)
                w.require(child_path == Path(marker["child_session_path"]), "wake_source_unavailable")
                owners.setdefault(identity, []).append((path, marker))
                w.require(len(owners) <= 32 and len(owners[identity]) <= 2, "occurrence_capacity")
                queue.append(child_path)
                # An adopted run still lives below its original parent, even
                # after that parent's own marker has been settled and removed.
                parent = child_path.parent.parent
                while parent != path:
                    queue.append(parent)
                    parent = parent.parent.parent
    return owners


def owner_session_id(path):
    segments = []
    while path.parent.name == "agents":
        segments.append(path.name)
        path = path.parent.parent
    return ":".join((path.name, *reversed(segments)))


def child_transfer(marker):
    return (marker.get("wake_origin") or {}).get("transfer")


def split_child_copies(owners):
    """Validate the owner graph and identify exact target-copy prefixes."""
    for identity, copies in owners.items():
        if len(copies) == 1:
            w.require(child_transfer(copies[0][1]) is None, "wake_source_unavailable")
            continue
        (target, new), (source, old) = sorted(copies, key=lambda item: len(item[0].parts))
        w.require(source != target and source.is_relative_to(target) and child_transfer(new) is None,
                  "wake_source_unavailable")
        w.require(old["wake_origin"]["origin_turn_id"] == new["wake_origin"]["origin_turn_id"]
                  and old["child_session_path"] == new["child_session_path"]
                  and old["tool_call"]["id"] == new["tool_call"]["id"], "wake_source_unavailable")
        receipt = child_transfer(old)
        if receipt is None:
            yield identity, source, target
        else:
            w.require(receipt == {"state": "transferred", "to_session_id": owner_session_id(target)},
                      "wake_source_unavailable")


def child_pending(store, turn_id):
    pending = False
    for identity, owners in child_owners(store).items():
        authoritative = [(path, row) for path, row in owners if row["wake_origin"]["transfer"] is None]
        w.require(len(authoritative) == 1, "wake_source_unavailable")
        target, marker = authoritative[0]
        origin = marker["wake_origin"]["origin_turn_id"]
        for path, row in owners:
            if path == target:
                continue
            receipt = row["wake_origin"]["transfer"]
            w.require(receipt == {"state": "transferred", "to_session_id": owner_session_id(target)}
                      and path.is_relative_to(target) and row["wake_origin"]["origin_turn_id"] == origin
                      and row["child_session_path"] == marker["child_session_path"], "wake_source_unavailable")
        if origin == turn_id:
            state = child_state(target, identity, marker)
            w.require(state in {"never_started", "live"}, "wake_source_unavailable")
            pending = True
    return pending
