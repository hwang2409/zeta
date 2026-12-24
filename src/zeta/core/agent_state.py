"""Durable agent-lifecycle markers for the session state file."""

from __future__ import annotations

import copy
import math
import os
import time
import warnings
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..agent.receipt import valid_killed_task_fields
from ..agent.resume_descriptor import validate_child_resume
from ..core.child_lifecycle import resolve_recorded_child_model, valid_provider_switch
from ..protocol.terminal_error import TerminalError, read_terminal_error
from ..protocol.types import ToolCall
from ..storage_format import (
    CLOSED_VARIANTS,
    DeleteValue,
    Mutation,
    SetValue,
    StorageFeature,
    feature_enabled,
    mapping_mutations,
    reject_unknown_keys,
)
from .agent_progress import (
    live_agent_lifecycle,
    post_child_progress,
    publish_live_agent_lifecycle,
    remove_live_agent_lifecycle,
)
from .checkpoints import ConversationIntegrityError, _now, load_session_json
from .delivery_tool_policy import DELIVERY_POLICY_BOUNDS
from .session_files import (
    child_directory,
    read_session_file,
    write_session_file,
    write_session_file_if_absent,
)

if TYPE_CHECKING:
    from ..accounts.status import AccountStatus

_AGENT_STATES = CLOSED_VARIANTS["child_lifecycle.state"]
_SUSPENSION_FIELDS = (
    "retry_state", "retry_started_at", "retry_deadline_at", "retry_probe_at", "retry_step", "next_retry_at", "suspended_at", "suspension_reason", "resume_mode", "recovery_blocked",
)
_TERMINAL_AGENT_STATES = {"completed", "canceled", "failed"}


@dataclass(frozen=True, slots=True)
class MissingAgentLifecycle:
    path: Path


@dataclass(frozen=True, slots=True)
class LoadedAgentLifecycle:
    value: dict[str, Any]


@dataclass(frozen=True, slots=True)
class BrokenAgentLifecycle:
    path: Path
    reason: str
    recoverability: Literal["preserve"] = "preserve"
    preserved: bool = True


AgentLifecycleRead = MissingAgentLifecycle | LoadedAgentLifecycle | BrokenAgentLifecycle


def _validate_provider_retry(lifecycle: dict[str, Any]) -> None:
    retrying = lifecycle.get("retry_state")
    if lifecycle.get("suspension_reason") == "provider_unavailable" and retrying not in {"retrying", "stopped"}:
        raise ValueError("invalid provider retry state")
    if retrying is not None and (lifecycle["state"] != "suspended" or lifecycle.get("suspension_reason") != "provider_unavailable"):
        raise ValueError("provider retry state outside provider suspension")
    if ("next_retry_at" in lifecycle) != (retrying == "retrying"):
        raise ValueError("invalid provider retry time")
    if retrying is not None or "retry_started_at" in lifecycle or "retry_deadline_at" in lifecycle:
        for key in ("retry_started_at", "retry_deadline_at", "retry_probe_at", *(("next_retry_at",) if retrying == "retrying" else ())):
            timestamp = lifecycle.get(key)
            if type(timestamp) is not str or len(timestamp) > 40 or datetime.fromisoformat(timestamp).utcoffset() != timedelta(0):
                raise ValueError("invalid UTC provider retry timestamp")
        step = lifecycle.get("retry_step")
        if type(step) is not int or not 0 <= step <= 6:
            raise ValueError("invalid provider retry step")


def _validate_provider_switch(lifecycle: dict[str, Any]) -> None:
    if "provider_switch" not in lifecycle:
        return
    if not valid_provider_switch(lifecycle["provider_switch"]):
        raise ValueError("invalid provider switch")


def _validate_worktree_text(
    value: object, field: str, max_bytes: int, *, require_trimmed: bool = False
) -> None:
    if type(value) is not str or not value or "\x00" in value:
        raise ValueError(f"invalid child worktree {field}")
    if require_trimmed and (not value.strip() or value != value.strip()):
        raise ValueError(f"invalid child worktree {field}")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeError:
        raise ValueError(f"invalid child worktree {field}") from None
    if size > max_bytes:
        raise ValueError(f"invalid child worktree {field}")


def _validate_worktree(lifecycle: dict[str, Any]) -> None:
    if "worktree" not in lifecycle:
        return
    worktree = lifecycle["worktree"]
    if type(worktree) is not dict:
        raise ValueError("invalid child worktree")
    reject_unknown_keys(worktree, "agent_lifecycle.worktree")
    _validate_worktree_text(worktree.get("name"), "name", 255)
    _validate_worktree_text(worktree.get("path"), "path", 4096)
    _validate_worktree_text(worktree.get("branch"), "branch", 1024)
    if "base" in worktree:
        _validate_worktree_text(worktree["base"], "base", 1024, require_trimmed=True)
    if "base_sha" in worktree:
        sha = worktree["base_sha"]
        if (
            type(sha) is not str
            or len(sha) not in (40, 64)
            or any(ch not in "0123456789abcdef" for ch in sha)
        ):
            raise ValueError("invalid child worktree base_sha")
    if "state" in worktree:
        _validate_worktree_text(worktree["state"], "state", 512)


def _clear_terminal_suspension(lifecycle: dict[str, Any], replacement_step: str | None) -> None:
    if replacement_step is not None and lifecycle.get("suspension_reason") == "provider_unavailable":
        lifecycle["current_step"] = replacement_step
    for key in _SUSPENSION_FIELDS:
        lifecycle.pop(key, None)


def _apply_provider_retry(lifecycle: dict[str, Any], retry: dict[str, str | int] | None) -> None:
    if retry is None:
        for key in ("retry_started_at", "retry_deadline_at", "retry_probe_at", "retry_step"):
            lifecycle.pop(key, None)
        return
    if "retry_started_at" not in lifecycle:
        lifecycle["suspension_episode"] = lifecycle.get("suspension_episode", 0) + 1
    lifecycle.update(retry)
    lifecycle.update(state="suspended", suspended_at=_now(), suspension_reason="provider_unavailable", resume_mode="active")
    if "next_retry_at" not in retry:
        lifecycle.pop("next_retry_at", None)
    lifecycle["current_step"] = "suspended: provider unavailable"
    if lifecycle["retry_state"] == "retrying":
        lifecycle["current_step"] += ", retrying"


def _validate_status_lifecycle(value: object) -> dict[str, Any]:
    if type(value) is not dict:
        raise ValueError("lifecycle data is not an object")
    lifecycle = value
    resolve_recorded_child_model(lifecycle)
    state = lifecycle.get("state")
    finished_at = lifecycle.get("finished_at")
    if state not in _AGENT_STATES:
        raise ValueError("invalid child metadata state")
    for field in ("started_at", "finished_at"):
        timestamp = lifecycle.get(field)
        if timestamp is None and field == "finished_at":
            continue
        if type(timestamp) is not str:
            raise ValueError("invalid child timestamps")
        try:
            datetime.fromisoformat(timestamp)
        except ValueError as exc:
            raise ValueError("invalid child timestamps") from exc
    episode = lifecycle.get("suspension_episode")
    if "suspension_episode" in lifecycle and (type(episode) is not int or episode < 1):
        raise ValueError("invalid suspension episode")
    if "last_activated_episode" in lifecycle:
        activated = lifecycle["last_activated_episode"]
        if type(activated) is not int or episode is None or not 1 <= activated <= episode:
            raise ValueError("invalid activated episode")
    if state == "suspended":
        suspended_at = lifecycle.get("suspended_at")
        if (
            episode is None
            or lifecycle.get("resume_mode") not in ("idle", "active")
            or lifecycle.get("suspension_reason") not in ("normal_exit", "owner_lost", "provider_unavailable")
            or type(suspended_at) is not str or len(suspended_at) > 40
        ):
            raise ValueError("invalid child suspension")
        datetime.fromisoformat(suspended_at)
    _validate_provider_retry(lifecycle)
    _validate_provider_switch(lifecycle)
    _validate_worktree(lifecycle)
    blocked = lifecycle.get("recovery_blocked")
    if "recovery_blocked" in lifecycle and (state != "suspended" or type(blocked) is not str or not 0 < len(blocked) <= 160):
        raise ValueError("invalid child recovery reason")
    if state in _TERMINAL_AGENT_STATES and finished_at is None:
        raise ValueError("terminal state has no finished_at")
    if state not in _TERMINAL_AGENT_STATES and finished_at is not None:
        raise ValueError("non-terminal state has finished_at")
    for field, minimum in (("turns_used", 0), ("tool_calls", 0), ("depth", 1)):
        field_value = lifecycle.get(field, 0 if field != "depth" else None)
        if type(field_value) is not int or field_value < minimum:
            raise ValueError(f"invalid child metadata {field}")
    for field in ("current_step", "agent_type"):
        if type(lifecycle.get(field)) is not str:
            raise ValueError(f"invalid child metadata {field}")
    for field in ("handle", "description"):
        if field in lifecycle and type(lifecycle[field]) is not str:
            raise ValueError(f"invalid child metadata {field}")
    elapsed = lifecycle.get("elapsed", 0.0)
    if type(elapsed) not in {int, float} or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("invalid child metadata elapsed")
    if "final_result" in lifecycle and type(lifecycle["final_result"]) is not str:
        raise ValueError("invalid child final_result")
    if "terminal_error" in lifecycle and (
        state != "failed" or read_terminal_error(lifecycle["terminal_error"]) is None
    ):
        raise ValueError("invalid child terminal_error")
    return lifecycle


def read_agent_lifecycle_state(directory_fd: int, path: Path) -> AgentLifecycleRead:
    """Read one lifecycle without collapsing missing or broken evidence."""

    try:
        raw = read_session_file(directory_fd, "agent_lifecycle.json")
    except FileNotFoundError:
        return MissingAgentLifecycle(path)
    except OSError:
        return BrokenAgentLifecycle(path, "could not read child state")
    try:
        value = load_session_json(raw)
    except (ConversationIntegrityError, TypeError, ValueError):
        return BrokenAgentLifecycle(path, "invalid lifecycle json")
    try:
        return LoadedAgentLifecycle(_validate_status_lifecycle(value))
    except (TypeError, ValueError) as exc:
        reason = str(exc).strip() or "invalid child lifecycle"
        return BrokenAgentLifecycle(path, reason)


def _session_state_mutations(
    state: dict[str, Any], deleted_children: tuple[str, ...]
) -> tuple[Mutation, ...]:
    children = state.pop("agent_children", {})
    mutations = list(
        mapping_mutations(
            state,
            delete=(
                key
                for key in (
                    "todo_items",
                    "todo_dismissed",
                    "agent_counter",
                    "agent_parent",
                    "agent_canceled",
                )
                if key not in state
            ),
        )
    )
    mutations.extend(
        SetValue(("agent_children", child_id), marker)
        for child_id, marker in children.items()
    )
    mutations.extend(
        DeleteValue(("agent_children", child_id)) for child_id in deleted_children
    )
    return tuple(mutations)


def _validate_lifecycle_start(
    *,
    handle: str,
    started_at: str,
    depth: int,
    agent_type: str,
    description: str,
    selected_accounts: dict[str, str] | None,
) -> None:
    if (
        not handle
        or not started_at
        or type(depth) is not int
        or depth < 1
        or not agent_type
        or not description
    ):
        raise ValueError("invalid agent lifecycle metadata")
    if selected_accounts is not None and (
        type(selected_accounts) is not dict
        or any(
            type(provider) is not str or type(account) is not str
            for provider, account in selected_accounts.items()
        )
    ):
        raise ValueError("invalid agent account pins")


def _lifecycle_elapsed(
    lifecycle: dict[str, Any], *, finished_at: str | None = None
) -> float:
    started_monotonic = lifecycle.get("started_monotonic")
    if (
        type(started_monotonic) in {int, float}
        and lifecycle.get("monotonic_pid") == os.getpid()
    ):
        return max(0.0, time.monotonic() - started_monotonic)
    stored_elapsed = lifecycle.get("elapsed")
    if type(stored_elapsed) in {int, float}:
        return max(0.0, float(stored_elapsed))
    started_at = lifecycle.get("started_at")
    ended_at = finished_at or lifecycle.get("finished_at") or _now()
    if type(started_at) is not str or type(ended_at) is not str:
        return 0.0
    try:
        return max(
            0.0,
            (
                datetime.fromisoformat(ended_at) - datetime.fromisoformat(started_at)
            ).total_seconds(),
        )
    except ValueError:
        return 0.0


def _agent_type_metadata(agent_type: str | None) -> dict[str, str]:
    return {} if agent_type is None else {"agent_type": agent_type}


def _agent_child_registration_values(
    marker: dict[str, Any],
) -> tuple[ToolCall, dict[str, Any]]:
    """Decode a stored child marker for registration in another store."""

    turns_used = marker.get("turns_used", 0)
    return ToolCall.from_dict(marker["tool_call"]), {
        "child_session_path": marker["child_session_path"],
        "description": marker["description"],
        "agent_type": marker.get("agent_type"),
        "background": marker.get("background", False),
        "child_instance_id": marker.get("child_instance_id"),
        "accepts_follow_ups": marker.get("accepts_follow_ups", False) is True,
        "explicit_finish": marker.get("explicit_finish", False) is True,
        "turns_used": turns_used if type(turns_used) is int else 0,
        "resume": marker.get("resume"),
        "wake_origin": marker.get("wake_origin"),
    }


def drop_invalid_killed_task_metadata(
    lifecycle: dict[str, Any], lifecycle_path: Path
) -> dict[str, Any]:
    """Keep a terminal lifecycle usable while dropping corrupt provenance."""

    if not valid_killed_task_fields(lifecycle):
        warnings.warn(
            "agent lifecycle has invalid killed task metadata; "
            f"dropping it: {lifecycle_path}",
            RuntimeWarning,
            stacklevel=2,
        )
        for field in (
            "killed_task_ids",
            "killed_task_count",
            "killed_task_ids_truncated",
        ):
            lifecycle.pop(field, None)
    if (
        "final_result_is_receipt" in lifecycle
        and type(lifecycle["final_result_is_receipt"]) is not bool
    ):
        warnings.warn(
            "agent lifecycle has invalid receipt marker; "
            f"dropping it: {lifecycle_path}",
            RuntimeWarning,
            stacklevel=2,
        )
        lifecycle.pop("final_result_is_receipt")
    return lifecycle


def _same_json(left: object, right: object) -> bool:
    """Return whether two parsed JSON values are equal with the same JSON types.

    Plain ``==`` treats ``true``, ``1`` and ``1.0`` as equal, which would let an
    external type change skip marker validation.
    """

    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(
            _same_json(value, right[key]) for key, value in left.items()
        )
    if type(left) is list:
        return len(left) == len(right) and all(
            _same_json(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def _validate_child_marker(call_id: object, marker: object, state_path: Path) -> None:
    if (
        type(call_id) is not str
        or not call_id
        or type(marker) is not dict
        or type(marker.get("tool_call")) is not dict
        or type(marker.get("child_session_path")) is not str
        or not marker["child_session_path"]
        or type(marker.get("description")) is not str
        or not marker["description"]
        or (
            "agent_type" in marker
            and (type(marker["agent_type"]) is not str or not marker["agent_type"])
        )
        or (
            "turns_used" in marker
            and (type(marker["turns_used"]) is not int or marker["turns_used"] < 0)
        )
        or ("background" in marker and type(marker["background"]) is not bool)
        or (
            "child_instance_id" in marker
            and (
                type(marker["child_instance_id"]) is not str
                or not marker["child_instance_id"]
            )
        )
    ):
        raise ConversationIntegrityError(
            f"session state child marker is invalid: {state_path}"
        )
    try:
        ToolCall.from_dict(marker["tool_call"])
        if "wake_origin" in marker:
            from ..mesh_status.occurrence import child_origin

            child_origin(marker["wake_origin"], marker.get("child_instance_id", call_id))
        if "resume" in marker:
            validate_child_resume(marker["resume"])
    except ValueError as exc:
        raise ConversationIntegrityError(
            f"session state child tool call is invalid: {state_path}"
        ) from exc


def _parse_agent_state(
    value: dict[str, Any],
    state_path: Path,
    known_markers: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate and return the agent-lifecycle fields of a session state dict.

    Child markers are never mutated in place, so the returned map shares them with
    ``value``. A marker equal (with the same JSON types) to the one in
    ``known_markers`` (already validated) is not validated again; the known object
    is reused.
    """

    agent_counter = value.get("agent_counter", 0)
    if type(agent_counter) is not int or agent_counter < 0:
        raise ConversationIntegrityError(
            f"session state agent counter is invalid: {state_path}"
        )
    agent_children = value.get("agent_children", {})
    if type(agent_children) is not dict:
        raise ConversationIntegrityError(
            f"session state child markers are invalid: {state_path}"
        )
    children: dict[str, dict[str, Any]] = {}
    for call_id, marker in agent_children.items():
        known = None if known_markers is None else known_markers.get(call_id)
        if known is not None and _same_json(known, marker):
            children[call_id] = known
            continue
        _validate_child_marker(call_id, marker, state_path)
        children[call_id] = marker
    agent_parent = value.get("agent_parent")
    if agent_parent is not None and (
        type(agent_parent) is not dict
        or type(agent_parent.get("tool_call_id")) is not str
        or not agent_parent["tool_call_id"]
        or (
            "agent_type" in agent_parent
            and (
                type(agent_parent["agent_type"]) is not str
                or not agent_parent["agent_type"]
            )
        )
        or ("status" in agent_parent and agent_parent["status"] != "finished")
    ):
        raise ConversationIntegrityError(
            f"session state parent marker is invalid: {state_path}"
        )
    agent_canceled = value.get("agent_canceled")
    if agent_canceled is not None and (
        type(agent_canceled) is not dict
        or type(agent_canceled.get("tool_call_id")) is not str
        or not agent_canceled["tool_call_id"]
        or agent_canceled.get("content") != "tool execution canceled"
        or (
            "agent_type" in agent_canceled
            and (
                type(agent_canceled["agent_type"]) is not str
                or not agent_canceled["agent_type"]
            )
        )
    ):
        raise ConversationIntegrityError(
            f"session state canceled marker is invalid: {state_path}"
        )
    return {
        "agent_counter": agent_counter,
        "agent_children": children,
        "agent_parent": copy.deepcopy(agent_parent),
        "agent_canceled": copy.deepcopy(agent_canceled),
    }


def _apply_agent_state(
    state: dict[str, Any],
    *,
    agent_counter: int,
    agent_children: dict[str, dict[str, Any]],
    agent_parent: dict[str, Any] | None,
    agent_canceled: dict[str, Any] | None,
) -> None:
    """Add the nonempty agent-lifecycle fields into a session state dict.

    ``agent_children`` holds only the markers to publish; the writer copies values.
    """

    if agent_counter:
        state["agent_counter"] = agent_counter
    if agent_children:
        state["agent_children"] = agent_children
    if agent_parent is not None:
        state["agent_parent"] = copy.deepcopy(agent_parent)
    if agent_canceled is not None:
        state["agent_canceled"] = copy.deepcopy(agent_canceled)


class AgentStateMixin:
    """Public agent-lifecycle methods layered onto ConversationStore."""

    def _sanitize_lifecycle(self, lifecycle: dict[str, Any]) -> dict[str, Any]:
        return drop_invalid_killed_task_metadata(lifecycle, self.agent_lifecycle_path)

    def allocate_agent_index(self) -> int:
        """Reserve the next child-agent directory number; the next state write persists it."""

        with self._append_lock():
            self._load_session_state_file()
            candidate = self._agent_counter + 1
            with child_directory(self.directory_fd, "agents", create=True) as agents_fd:
                # The directory is the reservation, so the counter need not be durable yet.
                while True:
                    try:
                        os.mkdir(str(candidate), mode=0o700, dir_fd=agents_fd)
                    except FileExistsError:
                        candidate += 1
                    else:
                        break
            self._agent_counter = candidate
            return candidate

    def register_agent_child(
        self,
        tool_call: ToolCall,
        *,
        child_session_path: str,
        description: str,
        agent_type: str | None = None,
        background: bool = False,
        child_instance_id: str | None = None,
        accepts_follow_ups: bool = False,
        explicit_finish: bool = False,
        turns_used: int = 0,
        resume: dict[str, Any] | None = None,
        wake_origin: dict[str, Any] | None = None,
    ) -> None:
        """Persist a running child marker before the child starts."""

        if (
            not child_session_path
            or not description
            or agent_type == ""
            or type(turns_used) is not int
            or turns_used < 0
        ):
            raise ValueError("child marker fields must be valid")
        if resume is not None:
            if not self.child_recovery_enabled or not background:
                raise ValueError("child recovery is unavailable for this marker")
            if "delivery_tool_policy" in resume and not self.child_delivery_policy_enabled:
                raise ValueError("child delivery tool policy requires a newer storage epoch")
            if DELIVERY_POLICY_BOUNDS in resume and not self.deferred_delivery_policy_enabled:
                raise ValueError("deferred delivery policy requires a newer storage epoch")
            validate_child_resume(resume)
        fence = nullcontext()
        if wake_origin is not None:
            from ..mesh_status import store as status_store
            from ..mesh_status.occurrence import child_origin, child_owners

            child_origin(wake_origin, child_instance_id or tool_call.id)
            lease = self._storage_lease
            fence = status_store.authority_fence(lease.home, lease.observed_epoch, pinned_fd=lease.directory_fd)
        with fence:
            if wake_origin is not None:
                from ..authority import wire as w
                from .child_runs import child_run_path

                key = child_instance_id or tool_call.id
                w.require(child_run_path(self.session_dir, key) == Path(child_session_path), "wake_source_unavailable")
                owned = child_owners(self)
                w.require(key in owned or len(owned) < 32, "occurrence_capacity")
                for _, prior in owned.get(key, ()):
                    w.require(prior["wake_origin"]["origin_turn_id"] == wake_origin["origin_turn_id"],
                              "occurrence_conflict")
            self._register_agent_child_locked(
                tool_call, child_session_path, description, agent_type, background,
                child_instance_id, accepts_follow_ups, explicit_finish, turns_used, resume, wake_origin,
            )

    def _register_agent_child_locked(
        self, tool_call, child_session_path, description, agent_type, background,
        child_instance_id, accepts_follow_ups, explicit_finish, turns_used, resume, wake_origin,
    ):
        with self._append_lock():
            self._load()
            self._load_session_state_file()
            marker = {
                "tool_call": tool_call.to_dict(),
                "child_session_path": child_session_path,
                "description": description,
                "turns_used": turns_used,
            }
            if background:
                marker["background"] = True
            if resume is not None:
                marker["resume"] = copy.deepcopy(resume)
            if accepts_follow_ups:
                marker["accepts_follow_ups"] = True
            if explicit_finish:
                marker["explicit_finish"] = True
            if child_instance_id is not None:
                marker["child_instance_id"] = child_instance_id
            marker.update(_agent_type_metadata(agent_type))
            if wake_origin is not None:
                from ..authority import wire as w

                key = child_instance_id or tool_call.id
                prior = self._child_markers.get(key)
                w.require(prior is None or prior.get("wake_origin") == wake_origin, "occurrence_conflict")
                marker["wake_origin"] = copy.deepcopy(wake_origin)
            self._child_markers.put(child_instance_id or tool_call.id, marker)
            self._write_session_state(self.bash_cwd, self._todo_items)

    @property
    def deferred_delivery_policy_enabled(self) -> bool:
        return feature_enabled(self._storage_lease.observed_epoch, StorageFeature.DELIVERY_TOOL_POLICY_DEFERRED)

    @property
    def child_delivery_policy_enabled(self) -> bool:
        return feature_enabled(self._storage_lease.observed_epoch, StorageFeature.DELIVERY_TOOL_POLICY_CHILD)

    @property
    def child_recovery_enabled(self) -> bool:
        return feature_enabled(self._storage_lease.observed_epoch, StorageFeature.CHILD_RECOVERY)

    @property
    def child_question_hold_enabled(self) -> bool:
        return feature_enabled(self._storage_lease.observed_epoch, StorageFeature.CHILD_QUESTION_HOLD)

    @property
    def provider_recovery_enabled(self) -> bool:
        return feature_enabled(self._storage_lease.observed_epoch, StorageFeature.PROVIDER_RECOVERY)

    @property
    def external_child_process_enabled(self) -> bool:
        return feature_enabled(self._storage_lease.observed_epoch, StorageFeature.EXTERNAL_CHILD_PROCESS)

    @property
    def tool_timing_enabled(self) -> bool:
        return feature_enabled(self._storage_lease.observed_epoch, StorageFeature.TOOL_TIMING)

    def checkpoint_external_child(self, run_id: str, checkpoint: dict[str, Any]) -> None:
        with self._append_lock():
            self._load_session_state_file()
            marker = self._child_markers.get(run_id)
            if marker is None or "harness" not in marker.get("resume", {}):
                raise ValueError("external child is no longer registered")
            saved = marker["resume"]
            process = checkpoint.get("process")
            if process is not None and (
                saved["harness"] != process["harness"] or saved["process"] is not None or process["run_id"] != run_id
            ):
                raise ValueError("external process does not match the child descriptor")
            candidate = {**saved, **checkpoint}
            validate_child_resume(candidate)
            self._child_markers.put(run_id, {**marker, "resume": candidate})
            self._write_session_state(self.bash_cwd, self._todo_items)

    def select_child_accounts(self, marker_key: str, pins: dict[str, str]) -> None:
        with self._append_lock():
            self._load_session_state_file()
            marker = self._child_markers.get(marker_key)
            if marker is None:
                raise KeyError(marker_key)
            descriptor = marker["resume"]
            if descriptor["account_pins"] == "selected":
                if descriptor["selected_accounts"] != pins:
                    raise ValueError("child accounts are already pinned")
                return
            candidate = {**descriptor, "account_pins": "selected", "selected_accounts": pins}
            validate_child_resume(candidate)
            self._child_markers.put(marker_key, {**marker, "resume": candidate})
            self._write_session_state(self.bash_cwd, self._todo_items)

    def switch_child_model(
        self, marker_key: str, *, expected: tuple[str, str], provider: str, model: str, pins: dict[str, str],
    ) -> None:
        """Move a recoverable marker to its provider-switch target; the one post-spawn model change."""
        with self._append_lock():
            self._load_session_state_file()
            marker = self._child_markers.get(marker_key)
            if marker is None:
                raise KeyError(marker_key)
            descriptor = marker["resume"]
            current = (descriptor["provider"], descriptor["model"])
            if current == (provider, model) and descriptor["selected_accounts"] == pins:
                return  # a replay of the committed switch
            if current != expected:
                raise ValueError("child model changed before the provider switch")
            candidate = {
                **descriptor, "provider": provider, "model": model,
                "account_pins": "selected", "selected_accounts": pins,
            }
            validate_child_resume(candidate)
            self._child_markers.put(marker_key, {**marker, "resume": candidate})
            self._write_session_state(self.bash_cwd, self._todo_items)

    def agent_children(self) -> dict[str, dict[str, Any]]:
        """Return a detached copy of the markers for children that did not finish."""

        return self._child_markers.snapshot()

    def update_agent_child_turns(self, marker_key: str, turns_used: int) -> None:
        """Update completed turns in the process-local child marker."""

        if type(turns_used) is not int or turns_used < 0:
            raise ValueError("child turns must be a nonnegative integer")
        self._child_markers.note_turns(marker_key, turns_used)

    def persist_agent_child_turns(self, marker_key: str, turns: int) -> None:
        with self._append_lock():
            self._load_session_state_file()
            marker = self._child_markers.get(marker_key)
            if marker is not None and "resume" in marker and turns > marker["turns_used"]:
                self._child_markers.put(marker_key, {**marker, "turns_used": turns})
                self._write_session_state(self.bash_cwd, self._todo_items)

    def transfer_agent_child(self, target, marker_key: str) -> str | None:
        from ..authority import wire as w
        from ..mesh_status import store as status_store
        from ..mesh_status.occurrence import child_origin, owner_session_id

        lease = self._storage_lease
        source_dir, target_dir = os.fstat(self.directory_fd), os.fstat(target.directory_fd)
        w.require(lease.home == target._storage_lease.home and
                  (source_dir.st_dev, source_dir.st_ino) != (target_dir.st_dev, target_dir.st_ino),
                  "wake_source_unavailable")
        with status_store.authority_fence(lease.home, lease.observed_epoch, pinned_fd=lease.directory_fd):
            with self._append_lock():
                self._load_session_state_file()
                marker = self._child_markers.get(marker_key)
                w.require(marker is not None and "wake_origin" in marker, "wake_source_unavailable")
                child_id = marker.get("child_instance_id", marker_key)
                origin = marker["wake_origin"]
                receipt = {"state": "transferred", "to_session_id": owner_session_id(target.session_dir)}
                w.require(origin["transfer"] in (None, receipt), "wake_source_unavailable")
                moved = origin | {"transfer": receipt}
                child_origin(moved, child_id)
            tool_call, values = _agent_child_registration_values(marker)
            values["wake_origin"] = origin | {"transfer": None}
            if origin["transfer"] is None:
                target.register_agent_child(tool_call, **values)
            else:
                with target._append_lock():
                    target._load_session_state_file()
                    copy_marker = target._child_markers.get(child_id)
                    w.require(copy_marker is not None and copy_marker.get("wake_origin") == values["wake_origin"]
                              and copy_marker["child_session_path"] == marker["child_session_path"],
                              "wake_source_unavailable")
                return child_id
            with self._append_lock():
                self._load_session_state_file()
                latest = self._child_markers.get(marker_key)
                w.require(latest is not None and latest.get("wake_origin") == origin, "wake_source_unavailable")
                self._child_markers.put(marker_key, latest | {"wake_origin": moved})
                self._write_session_state(self.bash_cwd, self._todo_items)
            return child_id

    def _finish_agent_child_unlocked(self, marker_key: str) -> bool:
        self._load_session_state_file()
        marker = self._child_markers.get(marker_key)
        if marker is None:
            return False
        if "wake_origin" in marker:
            from ..authority import wire as w
            from ..mesh_status import store as status_store

            w.require(status_store.held(self._storage_lease.home), "status_lock_order")
            if marker["wake_origin"]["transfer"] is not None:
                # A transferred marker is a durable receipt, not a runnable owner.
                return False
            from ..mesh_status.occurrence import child_state, settlement

            outcome = child_state(self.session_dir, marker_key, marker)
            w.require(outcome in {"completed", "failed", "cancelled"}, "wake_source_unavailable")
            row = settlement(marker["wake_origin"]["origin_turn_id"], "child",
                             marker.get("child_instance_id", marker_key), outcome)
            self._append_many_unlocked([("wake_occurrence", row)])
        self._child_markers.delete(marker_key)
        self._write_session_state(self.bash_cwd, self._todo_items)
        return True

    def finish_agent_child(self, marker_key: str) -> None:
        """Remove a child marker after its parent result is durable."""
        from ..mesh_status import store as status_store

        lease = self._storage_lease
        with (status_store.authority_fence(lease.home, lease.observed_epoch, pinned_fd=lease.directory_fd),
              self._append_lock()):
            self._load()
            self._finish_agent_child_unlocked(marker_key)

    def mark_agent_parent(
        self,
        parent_tool_call_id: str,
        *,
        agent_type: str | None = None,
    ) -> None:
        """Persist the parent call id in a child session before execution."""

        if not parent_tool_call_id or agent_type == "":
            raise ValueError("parent tool call id must be nonempty")
        with self._append_lock():
            self._load()
            self._load_session_state_file()
            self._agent_parent = {"tool_call_id": parent_tool_call_id}
            self._agent_parent.update(_agent_type_metadata(agent_type))
            self._agent_canceled = None
            self._write_session_state(self.bash_cwd, self._todo_items)

    def finish_agent_parent(self) -> None:
        """Remove the child marker after child execution finishes."""

        with self._append_lock():
            self._load()
            self._load_session_state_file()
            if self._agent_parent is None:
                return
            if "agent_type" in self._agent_parent:
                self._agent_parent["status"] = "finished"
            else:
                self._agent_parent = None
            self._write_session_state(self.bash_cwd, self._todo_items)

    def mark_agent_canceled(self, parent_tool_call_id: str, *, current_step: str | None = None) -> None:
        """Persist a child cancellation and its terminal lifecycle."""

        if not parent_tool_call_id:
            raise ValueError("parent tool call id must be nonempty")
        with self._append_lock():
            self._load()
            self._load_session_state_with_live_lifecycle()
            agent_type = self.agent_type()
            self._agent_parent = None
            self._agent_canceled = {
                "tool_call_id": parent_tool_call_id,
                "content": "tool execution canceled",
            }
            self._agent_canceled.update(_agent_type_metadata(agent_type))
            lifecycle_was_running = (
                self._agent_lifecycle is not None
                and self._agent_lifecycle.get("finished_at") is None
            )
            if lifecycle_was_running:
                _clear_terminal_suspension(self._agent_lifecycle, current_step)
                self._agent_lifecycle["state"] = "canceled"
                self._agent_lifecycle["finished_at"] = _now()
                self._agent_lifecycle["final_result"] = "tool execution canceled"
                self._agent_lifecycle["elapsed"] = _lifecycle_elapsed(
                    self._agent_lifecycle
                )
            self._write_session_state(self.bash_cwd, self._todo_items)
            if lifecycle_was_running:
                self._write_agent_lifecycle()
                remove_live_agent_lifecycle(self.agent_lifecycle_path)

    def agent_type(self) -> str | None:
        """Return the child type from its agent marker."""

        marker = self._agent_parent or self._agent_canceled
        if marker is None:
            return None
        agent_type = marker.get("agent_type")
        return agent_type if type(agent_type) is str and agent_type else None

    def agent_canceled(self) -> dict[str, Any] | None:
        """Return the durable cancellation marker, if one exists."""

        return copy.deepcopy(self._agent_canceled)

    def agent_lifecycle(self) -> dict[str, Any] | None:
        """Return a detached snapshot of this child lifecycle."""

        return copy.deepcopy(self._agent_lifecycle)

    def agent_handle(self) -> str | None:
        """Return this child's stable handle, if it has one."""

        lifecycle = self._agent_lifecycle
        handle = lifecycle.get("handle") if lifecycle is not None else None
        return handle if type(handle) is str else None

    def start_agent_lifecycle(
        self,
        *,
        handle: str,
        started_at: str,
        depth: int,
        agent_type: str,
        description: str,
        cwd: str | None = None,
        selected_accounts: dict[str, str] | None = None,
        harness: str | None = None,
        model: str,
    ) -> None:
        """Persist initial status, then publish it as the first progress fact."""

        self.record_agent_lifecycle_start(
            handle=handle,
            started_at=started_at,
            depth=depth,
            agent_type=agent_type,
            description=description,
            cwd=cwd,
            selected_accounts=selected_accounts,
            harness=harness,
            model=model,
        )
        self.announce_agent_lifecycle_start()

    def record_agent_lifecycle_start(
        self,
        *,
        handle: str,
        started_at: str,
        depth: int,
        agent_type: str,
        description: str,
        cwd: str | None = None,
        selected_accounts: dict[str, str] | None = None,
        harness: str | None = None,
        model: str,
        provider_switch: dict[str, str] | None = None,
        worktree: dict[str, str] | None = None,
    ) -> None:
        """Persist initial status, with the child's identity, and publish nothing."""

        _validate_lifecycle_start(
            handle=handle,
            started_at=started_at,
            depth=depth,
            agent_type=agent_type,
            description=description,
            selected_accounts=selected_accounts,
        )
        identity = {"model": model, **({"harness": harness} if harness is not None else {})}
        resolve_recorded_child_model(identity)
        stored_worktree: dict[str, str] | None = None
        if worktree is not None:
            stored_worktree = dict(worktree)
            if not feature_enabled(
                self._storage_lease.observed_epoch,
                StorageFeature.IDEMPOTENT_CHILD_RUN_SPAWN,
            ):
                stored_worktree.pop("base", None)
                stored_worktree.pop("base_sha", None)
            _validate_worktree({"worktree": stored_worktree})
        with self._append_lock():
            self._load()
            self._load_session_state()
            self._agent_lifecycle = {
                "handle": handle,
                "state": "running",
                "started_at": started_at,
                "last_progress_at": started_at,
                "finished_at": None,
                "elapsed": 0.0,
                "started_monotonic": time.monotonic(),
                "monotonic_pid": os.getpid(),
                "turns_used": 0,
                "tool_calls": 0,
                "current_step": "starting",
                "depth": depth,
                "agent_type": agent_type,
                "description": description,
                "cwd": cwd if cwd else self.cwd,
                **identity,
                **(
                    {"selected_accounts": selected_accounts}
                    if selected_accounts
                    else {}
                ),
                **({"provider_switch": provider_switch} if provider_switch is not None else {}),
                **({"worktree": stored_worktree} if stored_worktree is not None else {}),
            }
            self._write_agent_lifecycle()

    def announce_agent_lifecycle_start(
        self, publish_start: Callable[[dict[str, Any]], None] | None = None
    ) -> None:
        """Publish the recorded start, then its first progress fact."""

        with self._append_lock():
            lifecycle = self._agent_lifecycle
            assert lifecycle is not None
            publish_live_agent_lifecycle(self.agent_lifecycle_path, lifecycle)
            if publish_start is not None:
                publish_start(lifecycle)
            post_child_progress(self, lifecycle)

    def record_agent_provider_switch(
        self, *, model: str, selected_accounts: dict[str, str], record: dict[str, str | None] | None,
        current_step: str | None = None,
    ) -> None:
        """Durably record this child's provider switch or account move (``record`` None), then publish its row."""
        resolve_recorded_child_model({"model": model})
        if record is not None:
            _validate_provider_switch({"provider_switch": record})
        with self._append_lock():
            self._load_session_state_with_live_lifecycle()
            lifecycle = self._agent_lifecycle
            if lifecycle is None or lifecycle.get("finished_at") is not None:
                return
            lifecycle.update(model=model, selected_accounts=selected_accounts)
            if record is not None:
                lifecycle["provider_switch"] = record
            if current_step is not None:
                lifecycle["current_step"] = current_step
            self._write_agent_lifecycle()
            publish_live_agent_lifecycle(self.agent_lifecycle_path, lifecycle)
            post_child_progress(self, lifecycle)

    def record_agent_worktree_state(self, state: str) -> None:
        """Durably record what became of the child's own worktree (`removed` or `kept: <reason>`)."""
        if not state:
            raise ValueError("agent worktree state must be nonempty")
        with self._append_lock():
            self._load_session_state_with_live_lifecycle()
            lifecycle = self._agent_lifecycle
            if lifecycle is None or type(lifecycle.get("worktree")) is not dict:
                return
            lifecycle["worktree"] = {**lifecycle["worktree"], "state": state}
            self._write_agent_lifecycle()
            publish_live_agent_lifecycle(self.agent_lifecycle_path, lifecycle)

    def update_agent_lifecycle(
        self,
        *,
        current_step: str | None = None,
        account_status: AccountStatus | None = None,
        turns_used: int | None = None,
        tool_calls: int | None = None,
        state: str | None = None,
        idle_since: str | None = None,
        progress: bool = False,
    ) -> None:
        """Update live progress and the account snapshot; ``tool_calls`` adds to its total.

        ``last_progress_at`` moves only on semantic progress: a finished turn, a
        tool call start (or ``progress`` for its end), or a state change. Step text
        alone (holds, stalls, countdowns) and account snapshots are not progress.
        """

        if current_step is not None and not current_step:
            raise ValueError("agent lifecycle step must be nonempty")
        if turns_used is not None and (type(turns_used) is not int or turns_used < 0):
            raise ValueError("agent lifecycle turns must be nonnegative")
        if tool_calls is not None and (type(tool_calls) is not int or tool_calls < 0):
            raise ValueError("agent lifecycle tool calls must be nonnegative")
        if state is not None and state not in {"running", "idle", "finishing"}:
            raise ValueError("agent lifecycle live state is invalid")
        if idle_since is not None and not isinstance(idle_since, str):
            raise ValueError("agent lifecycle idle timestamp is invalid")
        # A finished lifecycle is final: a late turn-end or progress write must not reopen or republish it.
        if self._agent_lifecycle is None or self._agent_lifecycle.get("finished_at") is not None:
            return
        before = (
            self._agent_lifecycle.get("current_step"),
            self._agent_lifecycle.get("state"),
            self._agent_lifecycle.get("account_status"),
        )
        progress = progress or bool(tool_calls) or (
            turns_used is not None and turns_used != self._agent_lifecycle.get("turns_used")
        ) or (state is not None and state != before[1])
        if account_status is not None:
            self._agent_lifecycle["account_status"] = account_status
        if current_step is not None:
            self._agent_lifecycle["current_step"] = current_step
        if turns_used is not None:
            self._agent_lifecycle["turns_used"] = turns_used
        if tool_calls is not None:
            self._agent_lifecycle["tool_calls"] += tool_calls
        if state is not None:
            self._agent_lifecycle["state"] = state
        if idle_since is not None:
            self._agent_lifecycle["idle_since"] = idle_since
        if progress:
            # In memory only: the next turn, state, or periodic lifecycle save persists it.
            self._agent_lifecycle["last_progress_at"] = _now()
        self._agent_lifecycle["elapsed"] = _lifecycle_elapsed(self._agent_lifecycle)
        publish_live_agent_lifecycle(self.agent_lifecycle_path, self._agent_lifecycle)
        # Only semantic changes, not turns or elapsed, publish progress.
        if before != (
            self._agent_lifecycle.get("current_step"),
            self._agent_lifecycle.get("state"),
            self._agent_lifecycle.get("account_status"),
        ):
            post_child_progress(self, self._agent_lifecycle)

    def persist_child_activity(self, *, state: str | None, turns: int | None, current_step: str | None = None) -> None:
        with self._append_lock():
            self._load_session_state_with_live_lifecycle()
            if self._agent_lifecycle is None or self._agent_lifecycle["state"] not in {"running", "idle", "finishing"}:
                return
            if (state, turns, current_step) == (None, None, None) and self._agent_lifecycle["state"] != "running":
                return  # a progress save queued behind a rest must not write the rested state
            self.update_agent_lifecycle(
                state=state, turns_used=turns,
                current_step=current_step or {"idle": "idle, waiting for follow-up", "running": "running follow-up"}.get(state),
                idle_since=_now() if state == "idle" else None,
            )
            self._write_agent_lifecycle()

    def transition_agent_suspension(
        self, *, reason: str | None = None, activate: int | None = None, blocked: str | None = None,
        provider_retry: dict[str, str | int] | None = None, retry_progress: bool = False,
        retry_schedule: tuple[str, int] | None = None,
        activation_stopped: Callable[[], bool] | None = None,
    ) -> dict[str, Any] | None:
        if not self.child_recovery_enabled:
            raise ValueError("child recovery is unavailable at this epoch")
        with self._append_lock():
            self._load_session_state_with_live_lifecycle()
            lifecycle = self._agent_lifecycle
            if lifecycle is None or lifecycle.get("finished_at") is not None:
                return None
            if provider_retry is not None or retry_progress:
                if not self.provider_recovery_enabled:
                    raise ValueError("provider recovery is unavailable at this epoch")
                _apply_provider_retry(lifecycle, None if retry_progress else provider_retry)
            elif reason is not None and lifecycle["state"] != "suspended":
                lifecycle.update(
                    state="suspended", current_step="suspended", suspended_at=(now := _now()), last_progress_at=now,
                    suspension_reason=reason, suspension_episode=lifecycle.get("suspension_episode", 0) + ("retry_started_at" not in lifecycle),
                    resume_mode="idle" if lifecycle["state"] == "idle" else "active",
                    # Bank this episode's time; a later process cannot read this monotonic clock.
                    elapsed=_lifecycle_elapsed(lifecycle),
                )
            elif activate is not None:
                if lifecycle["state"] != "suspended" or activate != lifecycle["suspension_episode"]:
                    return None
                # Once admitted under the append lock, this write owns activation.
                if activation_stopped is not None and activation_stopped():
                    return None
                if self.provider_recovery_enabled:
                    lifecycle["last_activated_episode"] = activate
                # Rebase the clock so elapsed keeps every earlier episode's banked time.
                elapsed = _lifecycle_elapsed(lifecycle)
                lifecycle.update(elapsed=elapsed, started_monotonic=time.monotonic() - elapsed, monotonic_pid=os.getpid())
                lifecycle["state"] = "idle" if lifecycle["resume_mode"] == "idle" else "running"
                lifecycle["last_progress_at"] = _now()
                lifecycle["current_step"] = "idle, waiting for follow-up" if lifecycle["state"] == "idle" else "recovering interrupted work"
                if retry_schedule is not None:
                    lifecycle["retry_probe_at"], lifecycle["retry_step"] = retry_schedule
                for key in ("recovery_blocked", "suspended_at", "suspension_reason", "resume_mode", "retry_state", "next_retry_at"):
                    lifecycle.pop(key, None)
            elif lifecycle["state"] == "suspended" and blocked is not None:
                lifecycle["recovery_blocked"] = blocked[:160]
                lifecycle["current_step"] = f"recovery blocked: {blocked[:160]}"
            else:
                return copy.deepcopy(lifecycle)
            _validate_status_lifecycle(lifecycle)
            self._write_agent_lifecycle()
            if lifecycle["state"] == "suspended":
                remove_live_agent_lifecycle(self.agent_lifecycle_path)
            else:
                publish_live_agent_lifecycle(self.agent_lifecycle_path, lifecycle)
            post_child_progress(self, lifecycle)
            return copy.deepcopy(lifecycle)

    def finish_agent_lifecycle(
        self,
        state: str,
        *,
        final_result: str,
        turns_used: int | None = None,
        finished_at: str | None = None,
        killed_task_ids: list[str] | None = None,
        killed_task_count: int | None = None,
        killed_task_ids_truncated: bool | None = None,
        canonical_receipt: bool = False,
        current_step: str | None = None,
        terminal_error: TerminalError | None = None,
    ) -> None:
        """Persist a terminal child state and its final result text."""

        if state not in {"completed", "canceled", "failed"} or not final_result:
            raise ValueError("invalid terminal agent lifecycle")
        if terminal_error is not None and (state != "failed" or read_terminal_error(terminal_error) is None):
            raise ValueError("invalid child terminal_error")
        if turns_used is not None and (type(turns_used) is not int or turns_used < 0):
            raise ValueError("agent lifecycle turns must be nonnegative")
        killed_task_fields = {
            "killed_task_ids": killed_task_ids,
            "killed_task_count": killed_task_count,
            "killed_task_ids_truncated": killed_task_ids_truncated,
        }
        if not valid_killed_task_fields(killed_task_fields):
            raise ValueError("invalid killed task fields")
        with self._append_lock():
            self._load()
            self._load_session_state_with_live_lifecycle()
            if self._agent_lifecycle is None:
                return
            if self._agent_lifecycle.get("finished_at") is not None:
                return
            persisted_killed_task_fields = {
                key: self._agent_lifecycle.get(key) for key in killed_task_fields
            }
            persisted_killed_task_fields.update(
                {
                    key: value
                    for key, value in killed_task_fields.items()
                    if value is not None
                }
            )
            if not valid_killed_task_fields(persisted_killed_task_fields):
                raise ValueError("invalid killed task fields")
            resolved_finished_at = finished_at or _now()
            self._agent_lifecycle["state"] = state
            _clear_terminal_suspension(self._agent_lifecycle, current_step)
            self._agent_lifecycle["finished_at"] = resolved_finished_at
            self._agent_lifecycle["final_result"] = final_result
            if terminal_error is not None:
                self._agent_lifecycle["terminal_error"] = terminal_error
            if canonical_receipt:
                self._agent_lifecycle["final_result_is_receipt"] = True
            if turns_used is not None:
                self._agent_lifecycle["turns_used"] = turns_used
            if killed_task_ids is not None:
                self._agent_lifecycle["killed_task_ids"] = list(killed_task_ids)
            if killed_task_count is not None:
                self._agent_lifecycle["killed_task_count"] = killed_task_count
            if killed_task_ids_truncated is not None:
                self._agent_lifecycle["killed_task_ids_truncated"] = (
                    killed_task_ids_truncated
                )
            self._agent_lifecycle["elapsed"] = _lifecycle_elapsed(
                self._agent_lifecycle,
                finished_at=resolved_finished_at,
            )
            self._write_agent_lifecycle()
            remove_live_agent_lifecycle(self.agent_lifecycle_path)

    def update_agent_lifecycle_result(
        self,
        final_result: str,
        *,
        turns_used: int | None = None,
        killed_task_ids: list[str] | None = None,
        killed_task_count: int | None = None,
        killed_task_ids_truncated: bool | None = None,
        canonical_receipt: bool = False,
    ) -> None:
        """Replace a terminal result without changing lifecycle identity fields."""

        if not final_result:
            raise ValueError("agent lifecycle result must be nonempty")
        if type(canonical_receipt) is not bool:
            raise ValueError("agent lifecycle receipt marker must be boolean")
        if turns_used is not None and (type(turns_used) is not int or turns_used < 0):
            raise ValueError("agent lifecycle turns must be nonnegative")
        killed_task_fields = {
            "killed_task_ids": killed_task_ids,
            "killed_task_count": killed_task_count,
            "killed_task_ids_truncated": killed_task_ids_truncated,
        }
        if not valid_killed_task_fields(killed_task_fields):
            raise ValueError("invalid killed task fields")
        with self._append_lock():
            self._load()
            self._load_session_state()
            if self._agent_lifecycle is None:
                return
            if self._agent_lifecycle.get("finished_at") is None:
                return
            persisted_killed_task_fields = {
                key: self._agent_lifecycle.get(key) for key in killed_task_fields
            }
            persisted_killed_task_fields.update(
                {
                    key: value
                    for key, value in killed_task_fields.items()
                    if value is not None
                }
            )
            if not valid_killed_task_fields(persisted_killed_task_fields):
                raise ValueError("invalid killed task fields")
            self._agent_lifecycle["final_result"] = final_result
            if canonical_receipt:
                self._agent_lifecycle["final_result_is_receipt"] = True
            if turns_used is not None:
                self._agent_lifecycle["turns_used"] = turns_used
            if killed_task_ids is not None:
                self._agent_lifecycle["killed_task_ids"] = list(killed_task_ids)
            if killed_task_count is not None:
                self._agent_lifecycle["killed_task_count"] = killed_task_count
            if killed_task_ids_truncated is not None:
                self._agent_lifecycle["killed_task_ids_truncated"] = (
                    killed_task_ids_truncated
                )
            self._write_agent_lifecycle()

    def ensure_turn_limit_handoff(self, content: bytes) -> bool:
        """Durably create the deterministic turn-limit handoff once."""
        if type(content) is not bytes or not content:
            raise ValueError("turn-limit handoff must be nonempty bytes")
        return write_session_file_if_absent(
            self.directory_fd, "turn-limit-handoff.md", content
        )

    async def finalize_background_agent(
        self,
        *,
        parent_store: Any,
        terminal_state: str,
        final_result: str,
        turns_used: int,
        killed_task_ids: list[str] | None,
        killed_task_count: int | None,
        killed_task_ids_truncated: bool,
        canceled_tool_call_id: str | None = None,
        current_step: str | None = None,
        terminal_error: TerminalError | None = None,
    ) -> tuple[str, ...]:
        """Transfer direct markers and durably publish one terminal lifecycle."""

        from .store._async_writes import (
            _FinishAgentChildCommand,
            _FinishAgentLifecycleCommand,
            _FinishAgentParentCommand,
            _MarkAgentCanceledCommand,
            _RegisterAgentChildCommand,
            _UpdateAgentLifecycleResultCommand,
        )

        if canceled_tool_call_id is not None:
            await self._commit_storage_command(
                _MarkAgentCanceledCommand(tool_call_id=canceled_tool_call_id, current_step=current_step)
            )
        transferred: list[str] = []
        for marker_key, marker in self.agent_children().items():
            if "wake_origin" in marker:
                import asyncio

                from ..agent._child_spawn.idempotent import run_shielded

                await run_shielded(asyncio.to_thread(self.transfer_agent_child, parent_store, marker_key))
            else:
                tool_call, registration_values = _agent_child_registration_values(marker)
                await parent_store._commit_storage_command(
                    _RegisterAgentChildCommand(tool_call=tool_call, **registration_values)
                )
                await self._commit_storage_command(_FinishAgentChildCommand(marker_key=marker_key))
            child_instance_id = marker.get("child_instance_id")
            if type(child_instance_id) is str:
                transferred.append(child_instance_id)
        if canceled_tool_call_id is not None:
            # The cancel marker already closed the lifecycle; attach the caller's receipt to it.
            await self._commit_storage_command(
                _UpdateAgentLifecycleResultCommand(
                    final_result=final_result,
                    turns_used=turns_used,
                    killed_task_ids=killed_task_ids,
                    killed_task_count=killed_task_count,
                    killed_task_ids_truncated=killed_task_ids_truncated,
                )
            )
            return tuple(transferred)
        await self._commit_storage_command(_FinishAgentParentCommand())
        await self._commit_storage_command(
            _FinishAgentLifecycleCommand(
                state=terminal_state,
                final_result=final_result,
                turns_used=turns_used,
                killed_task_ids=killed_task_ids,
                killed_task_count=killed_task_count,
                killed_task_ids_truncated=killed_task_ids_truncated,
                canonical_receipt=True,
                current_step=current_step,
                terminal_error=terminal_error,
            )
        )
        return tuple(transferred)

    def _load_session_state_with_live_lifecycle(self) -> None:
        """Reload session state and lifecycle, then lay this process's unsaved live lifecycle over a running one."""

        self._load_session_state()
        lifecycle = self._agent_lifecycle
        live = live_agent_lifecycle(self.agent_lifecycle_path)
        if (
            lifecycle is not None and live is not None and lifecycle.get("finished_at") is None
            and live.get("handle") == lifecycle.get("handle")
        ):
            lifecycle.update(live)

    def _write_agent_lifecycle(self) -> None:
        """Atomically write lifecycle data without changing session state bytes."""

        existing = read_agent_lifecycle_state(
            self.directory_fd, self.agent_lifecycle_path
        )
        if isinstance(existing, BrokenAgentLifecycle):
            raise ConversationIntegrityError(
                "agent lifecycle is broken; refusing to overwrite preserved bytes"
            )
        if (
            self._agent_lifecycle is not None
            and "final_result_is_receipt" in self._agent_lifecycle
            and type(self._agent_lifecycle["final_result_is_receipt"]) is not bool
        ):
            raise ValueError("agent lifecycle receipt marker must be boolean")
        value = self._agent_lifecycle or {}
        self._storage_lease.publish_json(
            self.directory_fd,
            "agent_lifecycle.json",
            mapping_mutations(value, delete=(key for key in _SUSPENSION_FIELDS if key not in value)),
            write_session_file,
        )
