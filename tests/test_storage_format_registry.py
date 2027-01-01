from __future__ import annotations

import ast
import asyncio
import base64
import hashlib
import inspect
import json
import os
import threading
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from tests.support.notification_fixtures import notification_payloads
from zeta import storage_format
from zeta.accounts import model_listings
from zeta.accounts import pool as pool_format
from zeta.accounts.store import _read_publication_pending
from zeta.acp.config import load_acp_config
from zeta.agent.receipt import encode_json
from zeta.agent.resume_descriptor import validate_child_resume
from zeta.attention_forks import read_attention_fork
from zeta.attention_records import AttentionRecord, ResolvedBy, UnverifiedReply
from zeta.context_eviction._fact_floor import validate_fact_floor
from zeta.context_eviction.receipt_constructors import (
    _valid_persisted_reasoning_receipt_metadata,
)
from zeta.core.agent_state import _validate_worktree
from zeta.core.checkpoints import ConversationEntry
from zeta.core.child_spawn_operation import (
    WorktreeReservation,
    validate_aggregate_mapping,
)
from zeta.core.hooks import _parse_hooks
from zeta.core.session_operation import _canonical, _decode_operation
from zeta.core.session_tree_budget import (
    _V4Ledger,
    _window_event_id,
    _WindowLedger,
    parse_window_event,
    validate_committed_result,
    window_event_id_v2,
)
from zeta.core.session_tree_budget._receipts import parse_receipt
from zeta.core.store import ConversationStore
from zeta.core.store._approval_display import (
    validated_approval_display,
    validated_approval_facts,
)
from zeta.core.store._child_runs import validate_child_run_started_data
from zeta.core.store._client_delivery import validate_client_delivery_data
from zeta.core.store._row_history import validate_turn_end_data
from zeta.core.store._validation import (
    validate_child_idle_notification_data,
    validate_child_recovered,
    validate_terminal_transition_data,
)
from zeta.core.store.eviction_view import eviction_view_items
from zeta.core.store.prompt_composition import parse_prompt_recipe
from zeta.core.todo import parse_todo_items
from zeta.core.transcript_recovery import (
    parse_evidence_manifest,
    parse_recovery_record,
)
from zeta.locking import _lease_release
from zeta.memory import entry_store
from zeta.memory.entry_history import EntryMemoryHistoryMixin
from zeta.memory.entry_store import _exact_dict
from zeta.memory.entry_sync import parse_resolution_candidates
from zeta.models.catalog import CatalogRoute, HomeIdentity
from zeta.project_errors import ProjectRegistryError
from zeta.project_inbox_sent import _v2
from zeta.project_memory_history import ProjectMemoryHistoryMixin
from zeta.project_registry import ProjectRegistry
from zeta.project_schema import validate_project_record
from zeta.protocol.terminal_error import read_provider_cause
from zeta.protocol.types import (
    Message,
    MessageRole,
    TextContent,
    _validate_annotations,
    _validate_image_block,
    _validate_resource_block,
    _validate_text_block,
    _validate_tool_content_meta,
)
from zeta.remote_sync.memory import (
    _valid_entry_sync_state,
    _valid_entry_transition,
    _valid_state,
)
from zeta.remote_sync.project_publish import (
    ProjectPublicationError,
    _manifest_payloads,
    _validate_format_two_payload,
)
from zeta.session_retention.record_format import (
    validate_retention_arm,
    validate_retention_history,
    validate_retention_manifest,
    validate_retention_preview,
    validate_retention_reservation,
    validate_retention_state,
)
from zeta.storage_format import (
    ACCEPTED_KEY_SETS,
    StorageFormatError,
    WriterLease,
    compare_registry_dumps,
    open_writer,
    reject_unknown_keys,
    verify,
)
from zeta.tools._shared.background_output_archive import _BackgroundOutputArchive

# Retired shapes keep their registry entry so stored data stays readable; no code reads them.
_RETIRED_KEY_SETS = {"oauth.google"}


@pytest.mark.parametrize("race", ["double-close", "retain-vs-close"])
def test_writer_lease_reference_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, race: str
) -> None:
    barrier = threading.Barrier(2)
    retain_at_lock = threading.Event()
    resume_retain = threading.Event()
    registry_lock = storage_format._REGISTRY_LOCK
    caller = threading.current_thread()
    worker = threading.local()

    class ScheduledLock:
        def __enter__(self) -> None:
            if threading.current_thread() is not caller and not getattr(worker, "scheduled", False):
                worker.scheduled = True
                if race == "double-close":
                    barrier.wait(timeout=10)
                else:
                    retain_at_lock.set()
                    assert resume_retain.wait(10), "retain was not released"
            registry_lock.__enter__()

        def __exit__(self, *exc: object) -> None:
            registry_lock.__exit__(*exc)

    class ScheduledLease(WriterLease):
        def __setattr__(self, name: str, value: object) -> None:
            # Lock-entry scheduling alone cannot pause both old closes before either sets the flag.
            if (
                name == "_closed"
                and value is True
                and threading.current_thread() is not caller
                and not _lease_release._STATE.held
            ):
                barrier.wait(timeout=10)
            super().__setattr__(name, value)

    async def reopen_on_event_loop() -> None:
        # Reusing a registered writer is allowed here; taking a new file lock is not.
        with open_writer(tmp_path):
            pass

    if race == "double-close":
        monkeypatch.setattr(storage_format, "WriterLease", ScheduledLease)
    with (
        open_writer(tmp_path) as lease,
        monkeypatch.context() as schedule,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        # test-contract: seam choose which worker reaches the real registry lock first.
        schedule.setattr(storage_format, "_REGISTRY_LOCK", ScheduledLock())
        if race == "double-close":
            with lease.retain():
                first = pool.submit(lease.close)
                second = pool.submit(lease.close)
                first.result(timeout=10)
                second.result(timeout=10)
                try:
                    asyncio.run(reopen_on_event_loop())
                except StorageFormatError as exc:
                    pytest.fail(f"double close detached a live lease: {exc}")
        else:
            retaining = pool.submit(lease.retain)
            try:
                assert retain_at_lock.wait(10), "retain did not reach the registry lock"
                lease.close()
            finally:
                resume_retain.set()
            with pytest.raises(StorageFormatError, match="lease is closed"):
                stale = retaining.result(timeout=10)
                # On the old path the detached descriptor is already invalid.
                with suppress(ValueError):
                    stale.close()
                pytest.fail("retain returned a lease after its entry was detached")


Validator = Callable[[dict[str, object]], object]

@dataclass(frozen=True)
class ShapeCase:
    name: str
    validator: Validator
    valid: dict[str, object]
    required: frozenset[str]


def _resolves_as_full_view(item: dict[str, object]) -> bool:
    blob = base64.b64encode(zlib.compress(encode_json([item]), 6)).decode("ascii")
    marker = ConversationEntry(2, "m", None, "main", "compaction", {
        "summary": "s", "kind": "evict", "source_seq_start": 1, "source_seq_end": 1, "replaces": [], "view_zlib": blob,
    })
    return eviction_view_items(marker, [marker]) is not None


def _assert_invalid(
    validator: Validator, payload: dict[str, object], context: str
) -> None:
    try:
        result = validator(payload)
    except (KeyError, OSError, ProjectPublicationError, TypeError, ValueError):
        return
    assert result is False, f"{context}: validator accepted an invalid persisted shape"


def test_every_registry_name_has_one_production_owner() -> None:
    owners: dict[str, tuple[str, int]] = {}
    for path in Path("src/zeta").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            name_node: ast.expr | None = None
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "reject_unknown_keys"
            ):
                assert len(node.args) >= 2, (
                    f"{path}:{node.lineno} must use a literal stored-shape name"
                )
                name_node = node.args[1]
            elif (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == "ACCEPTED_KEY_SETS"
            ):
                name_node = node.slice
            if name_node is None:
                continue
            assert isinstance(name_node, ast.Constant) and isinstance(
                name_node.value, str
            ), f"{path}:{node.lineno} must use a literal stored-shape name"
            owners[name_node.value] = (str(path), node.lineno)
    expected_owners = set(ACCEPTED_KEY_SETS) - _RETIRED_KEY_SETS
    assert set(owners) == expected_owners, {
        "missing_owners": sorted(expected_owners - set(owners)),
        "unregistered_owners": sorted(set(owners) - expected_owners),
    }


def test_strict_production_validators_are_bound_to_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path / "session")

    def store_entry(entry_type: str) -> Validator:
        def validate(payload: dict[str, object]) -> object:
            entry = ConversationEntry(1, "e", None, "main", entry_type, payload)
            store._validate_entry_payload(entry)
            return True

        return validate

    def acp_root(payload: dict[str, object]) -> object:
        (tmp_path / "acp.json").write_text(json.dumps(payload), encoding="utf-8")
        with monkeypatch.context() as env:
            env.setenv("ZETA_HOME", str(tmp_path))
            return load_acp_config()

    def acp_agent(payload: dict[str, object]) -> object:
        return acp_root({"agents": {"test-agent": payload}})

    def hook_root(payload: dict[str, object]) -> object:
        return _parse_hooks(payload, tmp_path / "hooks.toml")

    def hook_record(payload: dict[str, object]) -> object:
        return _parse_hooks({"hook": [payload]}, tmp_path / "hooks.toml")

    def todo(payload: dict[str, object]) -> object:
        return parse_todo_items([payload])

    def prompt_component(payload: dict[str, object]) -> object:
        return parse_prompt_recipe(
            {"prompt_recipe": "default", "prompt_components": {"x": payload}},
            system_prompt="",
            has_context_snapshot=True,
            path=tmp_path / "meta.json",
        )

    def client(payload: dict[str, object]) -> object:
        validate_client_delivery_data(payload, "session")
        return True

    def nested_client(outer: dict[str, object], key: str) -> Validator:
        def validate(payload: dict[str, object]) -> object:
            value = dict(outer)
            value[key] = payload
            return client(value)

        return validate

    registration = {
        "version": 1, "work": {"kind": "background_task", "id": "task-000000000001"},
        "correlation_key": "item", "context": {"data": None}, "ttl_seconds": 60,
        "registered_at": "2026-12-01T00:00:00.000Z", "expires_at": "2026-12-01T00:01:00.000Z",
    }
    from zeta.core.store.notification_context import validate_matches

    match = {
        "registration_row_id": "registration", "work": {"kind": "background_task", "id": "task-000000000001"},
        "correlation_key": "ref", "notification_ids": ["notification"],
    }
    claim = {"version": 1, "matches": [match]}
    validate_registration = store_entry("notification_context_registered")
    pool_row = {
        "version": 1,
        "picks": {"codex:first": [{"at": 1.0, "model": "gpt-5.6-luna"}]},
        "marks": {"codex:first": {"cause": "rate_limit", "until": 2.0}},
        "extra_usage": {"codex:first": True},
        "login": {"codex:second": 3.0},
        "alert": {
            "episode": "e1", "accounts": ["codex:first"], "classes": ["default"],
            "refs": {"codex:first": "r1"}, "session_id": None, "attention_id": None, "opened_at": 4.0,
        },
    }

    def exact(label: str, fields: set[str]) -> Validator:
        return lambda payload: _exact_dict(payload, fields, label)

    legacy_entry_fields = frozenset(
        {
            "status",
            "supersedes",
            "accepted_by",
            "project_id",
            "valid_from",
            "created_at",
            "superseded_by",
            "representation",
            "id",
            "kind",
            "text",
            "section",
            "sources",
            "migration_order",
            "accepted_at",
            "seen_at",
            "valid_until",
            "last_operation_id",
            "expires_at",
            "migration_source",
            "automatic",
            "updated_at",
        }
    )

    def persisted_legacy_entry(payload: dict[str, object]) -> object:
        callers: list[str] = []
        reject_unknown_keys = entry_store.reject_unknown_keys

        def track_reject_unknown_keys(value: object, name: str) -> None:
            if name == "memory_entry":
                callers.append(inspect.currentframe().f_back.f_code.co_name)
            reject_unknown_keys(value, name)

        state = {
            "format": 2,
            "project_id": "p_" + "a" * 32,
            "generation": 0,
            "schema": {
                "version": 1,
                "profile": "zeta",
                "kinds": [
                    {
                        "key": "state",
                        "name": "State",
                        "description": "State",
                        "prompt_mode": "always",
                        "prompt_priority": 1,
                        "prompt_max_entries": 1,
                        "default_expiry_days": None,
                    }
                ],
            },
            "entries": {"m_" + "a" * 32: payload},
            "compacted_through_version": None,
        }
        try:
            with mock.patch.object(
                entry_store, "reject_unknown_keys", track_reject_unknown_keys
            ):
                return entry_store.state_from_bytes(json.dumps(state).encode())
        except Exception as exc:
            if "_registry_probe_extra" in payload:
                assert callers == ["state_from_bytes"], (
                    "legacy memory entry extra key bypassed the direct registry check"
                )
            missing_fields = legacy_entry_fields - payload.keys()
            if missing_fields:
                assert isinstance(exc, ProjectRegistryError) and str(exc) == (
                    "invalid memory entry"
                ), f"legacy memory entry missing {sorted(missing_fields)} bypassed the shape check"
            raise

    def fact_root(payload: dict[str, object]) -> object:
        return validate_fact_floor(payload)

    def fact_aggregate(payload: dict[str, object]) -> object:
        return validate_fact_floor({"version": 1, "oldest": [payload], "newest": []})

    def fact_record(payload: dict[str, object]) -> object:
        aggregate = {
            "fact": payload,
            "first_seq": 1,
            "last_seq": 1,
            "value_rank": [1, 0],
        }
        return validate_fact_floor({"version": 1, "oldest": [aggregate], "newest": []})

    manifest_home = tmp_path / "manifest"
    manifest_home.mkdir(mode=0o700)

    def manifest(payload: dict[str, object]) -> object:
        (manifest_home / "storage-format.json").write_text(json.dumps(payload))
        return verify(manifest_home)

    def session_reference(payload: dict[str, object]) -> object:
        return ProjectRegistry._decode_session_link(payload)

    def remote_conflict(payload: dict[str, object]) -> object:
        state = {
            "schema": 2,
            "project_id": "p_x",
            "files": {},
            "conflicts": {"brief.md": payload},
        }
        return _valid_state(state, "p_x")

    def entry_conflict(payload: dict[str, object]) -> object:
        state = {
            "schema": 3,
            "project_id": "p_x",
            "format": 2,
            "entries": {},
            "schema_digest": "missing",
            "conflicts": {
                "schema" if payload.get("kind") == "schema" else "m_a": payload
            },
        }
        return _valid_entry_sync_state(state, "p_x")

    def candidate(payload: dict[str, object]) -> object:
        key = "schema" if payload.get("kind") == "schema" else "m_a"
        return parse_resolution_candidates({key: payload}) is not None

    account_dir = tmp_path / "account"
    account_dir.mkdir()
    account_fd = os.open(account_dir, os.O_RDONLY | os.O_DIRECTORY)

    listing_route = CatalogRoute(HomeIdentity(1, 2, "/home"), "codex", "codex:work1", "a" * 32)
    listing: dict[str, Any] = {
        "version": 1, "account": "codex:work1", "login_id": "a" * 32,
        "home": {"device": 1, "inode": 2, "path": "/home"}, "source": "b" * 64, "complete": True,
        "checked_at": 1.0, "expires_at": 2.0, "etag": None,
        "models": [{"id": "gpt-a", "rank": 1, "listed": True}],
        "attempt": {"started_at": 1.0, "outcome": "succeeded", "error": None},
    }

    def publication(payload: dict[str, object]) -> object:
        (account_dir / "publish-pending.json").write_text(json.dumps(payload))
        return bool(_read_publication_pending(account_fd))

    def attention_fork(payload: dict[str, object]) -> object:
        session_dir = tmp_path / "fork"
        session_dir.mkdir(exist_ok=True)
        (session_dir / "attention_fork.json").write_text(json.dumps(payload))
        return read_attention_fork(session_dir)

    def snapshot_reference(payload: dict[str, object]) -> object:
        try:
            EntryMemoryHistoryMixin._entry_blob(-1, payload)
        except ValueError as exc:
            if "incomplete" in str(exc):
                return True
            raise
        return True

    publication_root = tmp_path / "publication"
    publication_blobs = publication_root / "memory-versions" / "blobs"
    publication_blobs.mkdir(parents=True)
    legacy_payload = b""
    legacy_digest = hashlib.sha256(legacy_payload).hexdigest()
    (publication_blobs / legacy_digest).write_bytes(legacy_payload)
    state = {
        "format": 2,
        "project_id": "p_" + "a" * 32,
        "generation": 0,
        "schema": {},
        "entries": {},
        "compacted_through_version": None,
    }
    state_payload = json.dumps(state).encode()
    state_digest = hashlib.sha256(state_payload).hexdigest()
    (publication_blobs / state_digest).write_bytes(state_payload)

    def published_snapshot_reference(payload: dict[str, object]) -> object:
        manifest = {
            "format": 2,
            "snapshot": {key: state_digest for key in payload},
        }
        return _manifest_payloads(publication_root, manifest, "snapshot")

    def published_legacy_snapshot(payload: dict[str, object]) -> object:
        manifest = {
            "format": 1,
            "snapshot": {key: legacy_digest for key in payload},
        }
        return _manifest_payloads(publication_root, manifest, "snapshot")

    def history_legacy_snapshot(payload: dict[str, object]) -> object:
        directory_fd = os.open(publication_blobs, os.O_RDONLY | os.O_DIRECTORY)
        try:
            manifest = {"snapshot": {key: legacy_digest for key in payload}}
            return ProjectMemoryHistoryMixin._contents_from_manifest(
                None, directory_fd, manifest
            )
        finally:
            os.close(directory_fd)

    def published_state_root(payload: dict[str, object]) -> object:
        _validate_format_two_payload(json.dumps(payload).encode())
        return True

    digest = hashlib.sha256(b"").hexdigest()
    timestamp = "2026-01-01T00:00:00.000000Z"
    missing = "missing"
    send = {
        "delivery_id": "d" * 32,
        "method": "send",
        "status": "delivered",
        "outcome": {"accepted": True, "session_id": "session"},
    }
    steer = {
        "delivery_id": "d" * 32,
        "method": "steer",
        "status": "queued",
        "outcome": {"accepted": True},
    }
    user_message = {
        "role": "user",
        "content": [{"type": "text", "text": "x"}],
        "metadata": {"zeta.origin": "user"},
    }
    project = {
        "schema_version": 1,
        "project_id": "p_" + "a" * 32,
        "name": "x",
        "scope": "x",
        "created_at": timestamp,
        "updated_at": timestamp,
        "canonical_integration_root": None,
        "repo_agents": "include",
        "lanes": [],
    }
    recovery_target = {"root_session_id": "session", "child_run_id": None}
    recovery_evidence = {
        "schema": "zeta.transcript-quarantine.v1",
        "quarantine_id": "a" * 32,
        "target": recovery_target,
        "source_digest": digest,
        "source_size": 1,
        "first_bad_row": 2,
        "first_bad_offset": 1,
        "valid_prefix_end": 1,
        "retained_last_sequence": 1,
        "repaired_digest": digest,
        "diagnosed_at": timestamp,
        "payload_digest": digest,
        "payload_size": 1,
    }
    recovery_state = {
        "schema": "zeta.transcript-recovery.v1",
        "quarantine_id": "a" * 32,
        "target": recovery_target,
        "state": "committed",
        "expected_source_digest": digest,
        "repaired_digest": digest,
        "cutoff_sequence": 1,
        "diagnosis_timestamp": timestamp,
        "memory_step": "not_required",
    }

    def recovery_target_parser(payload: dict[str, object]) -> object:
        return parse_evidence_manifest({**recovery_evidence, "target": payload})

    attention = {
        "id": "a" * 32,
        "created_at": timestamp,
        "session_id": "s",
        "project_id": None,
        "entry_id": None,
        "entry_seq": None,
        "lane": "main",
        "title": "title",
        "why": "why",
        "options": [],
        "recommendation": None,
        "status": "open",
        "resolved_at": None,
        "fork_session_id": None,
        "decision": None,
    }

    _v2_envelope = {
        "schema_version": 1,
        "id": "a" * 32,
        "origin": "user",
        "from": {"project": "p_" + "a" * 30, "session": "c" * 32},
        "to_project": "p_" + "a" * 30,
        "to_session": None,
        "kind": "question",
        "title": "t",
        "body": "hello",
        "in_reply_to": None,
        "created_at": "2026-01-01T00:00:00.000000Z",
    }

    preset = {
        "name": "general", "source": "builtin", "preamble": "", "prompt_suffix": "",
        "allow_delegation": True, "accepts_follow_ups": True, "explicit_finish": False,
        "tool_names": None, "max_turns": None, "max_child_depth": None,
    }
    resume = {
        "preset": preset, "model": "model", "requested_model": "model", "provider": "codex",
        "requested_max_turns": None, "effective_max_turns": 5, "depth": 1, "cwd": "/tmp",
        "description": "work", "background": True, "follow_up": True, "explicit_finish": False,
        "account_pins": "selected", "selected_accounts": {},
    }
    external = {
        "session_id": None, "prompt_seq": 0, "prompt_state": None, "effective_max_turns": None,
        "harness": "agy", "process": None, "cwd": "/tmp", "depth": 1, "description": "work",
    }
    recovered = {
        "kind": "child_recovered", "origin": "notification", "logical_id": "child-recovered:root:1:1",
        "child_instance_id": "root:1", "episode": 1, "child_session_path": "/tmp/agents/1",
        "description": "work", "text": "child recovered", "display_only": True,
    }
    suspended = {**recovered, "kind": "child_suspended", "logical_id": "child-suspended:root:1:1",
                 "code": "server_error", "next_retry_at": "2026-11-08T00:00:05+00:00"}
    question = {
        "question_id": "q", "state": "answered", "question": "continue?", "options": [],
        "held_at_turn_limit": True, "ancestor_target_ids": [None], "settlement_turn": 2,
    }
    from zeta.core.delivery_tool_policy import PolicyRequest, PolicyRevision

    patch = PolicyRequest.from_wire({"approval_mode": "ask"})
    binding = PolicyRevision("0" * 32, "root", 1, 0, patch.admit_send(), patch.digest()).to_stored()
    window_limits = {"request_limit": 20, "token_limit": 100, "provider_turn_limit": 20}
    window_policy = {"kind": "utc_day", "warning_percents": [70, 90]}
    window_settings = {"provider": "claude", "model": "model", "cwd": "/path", "approval_mode": "ask",
                       "session_tree_budget": window_limits, "session_tree_budget_window": window_policy}
    operation_v2 = {"version": 2, "operation_digest": "a" * 64, "request_identity_digest": "b" * 64,
                    "initial_settings": window_settings, "initial_settings_state": "pending"}
    counters = {"requests": 20, "tokens": 100, "provider_turns": 20}
    window_event = {
        "transition": "renewal", "window_id": "2026-12-17", "previous_window_id": "2026-12-16",
        "skipped_windows": 0, "session_tree_budget_window": {
            "root_session_id": "root", "state": "active", **window_policy, "window_id": "2026-12-17",
            "starts_at": "2026-12-17T00:00:00Z", "ends_at": "2026-12-18T00:00:00Z",
            "limits": counters, "used": dict.fromkeys(counters, 0), "remaining": counters,
            "in_flight": 0, "exhausted": [], "updated_at": "2026-12-17T00:00:00.000000Z",
            "next_warning_percent": 70,
        },
    }
    window_event["event_id"] = _window_event_id("root", "2026-12-17", "renewal", window_event)
    fleet = notification_payloads()["fleet_message"]
    compact_mirror = {
        "origin": "notification", "kind": "agent_completion", "child_instance_id": "root:1:1",
        "child_session_path": "/sessions/root/agents/1/agents/1", "description": "work", "status": "completed",
        "report_status": "done", "child_category": "completed", "child_disposition": "board_only",
        "display_only": True, "mirror_of": {"session": "agents/1", "id": "a" * 32, "seq": 3},
    }
    fleet_envelope = {**fleet["fleet"], "on_behalf_of": {"label": "ops"}}
    cases = [
        ShapeCase("acp_config", acp_root, {"agents": {}}, frozenset({"agents"})),
        ShapeCase(
            "acp_agent_config",
            acp_agent,
            {"command": "agent", "args": [], "enabled": True},
            frozenset({"command", "args"}),
        ),
        ShapeCase("child_question_state", store_entry("child_question_state"), question,
                  frozenset(question) - {"settlement_turn"}),
        ShapeCase("child_resume_policy_binding", lambda data: validate_child_resume({**resume, **data}),
                  {"delivery_tool_policy": binding}, frozenset()),
        ShapeCase("child_resume", validate_child_resume, resume, frozenset(resume)),
        ShapeCase("external_child_resume", validate_child_resume, external, frozenset(external)),
        ShapeCase("child_resume_preset", lambda data: validate_child_resume({**resume, "preset": data}), preset, frozenset(preset)),
        ShapeCase("child_recovered_notification", validate_child_recovered, recovered, frozenset(recovered)),
        ShapeCase("child_suspended_notification", validate_child_recovered, suspended, frozenset(suspended) - {"code", "next_retry_at"}),
        ShapeCase("fleet_notification", store_entry("notification"), fleet, frozenset(fleet)),
        ShapeCase("agent_completion_mirror", store_entry("notification"), compact_mirror, frozenset({
            "child_instance_id", "child_session_path", "description", "status", "display_only", "mirror_of",
        })),
        ShapeCase(
            "agent_completion_mirror.mirror_of",
            lambda pointer: store._validate_row_write("notification", {**compact_mirror, "mirror_of": pointer}),
            compact_mirror["mirror_of"], frozenset({"session", "id", "seq"}),
        ),
        ShapeCase("fleet_message_envelope", lambda data: store_entry("notification")({**fleet, "fleet": data}),
                  fleet_envelope, frozenset(fleet_envelope) - {"on_behalf_of"}),
        ShapeCase("fleet_attribution_claim",
                  lambda data: store_entry("notification")({**fleet, "fleet": {**fleet_envelope, "on_behalf_of": data}}),
                  {"label": "ops"}, frozenset({"label"})),
        ShapeCase("hook_config", hook_root, {"hook": []}, frozenset()),
        ShapeCase(
            "hook_record",
            hook_record,
            {
                "event": "pre_tool",
                "command": "true",
                "timeout_seconds": 1,
                "tools": [],
                "on_error": "allow",
            },
            frozenset({"event", "command"}),
        ),
        ShapeCase(
            "todo_item",
            todo,
            {"content": "ship", "status": "pending"},
            frozenset({"content", "status"}),
        ),
        ShapeCase(
            "zeta.notification_context_v1",
            lambda payload: validate_matches("root", payload),
            claim,
            frozenset({"version", "matches"}),
        ),
        ShapeCase(
            "notification_context_match",
            lambda payload: validate_matches("root", {**claim, "matches": [payload]}),
            match,
            frozenset(match),
        ),
        ShapeCase(
            "notification_context_registered",
            validate_registration,
            registration,
            frozenset({"version", "work", "correlation_key", "context", "ttl_seconds", "registered_at", "expires_at"}),
        ),
        ShapeCase(
            "notification_context_work",
            lambda payload: validate_registration({**registration, "work": payload}),
            {"kind": "background_task", "id": "task-000000000001"},
            frozenset({"kind", "id"}),
        ),
        ShapeCase(
            "notification_context_envelope",
            lambda payload: validate_registration({**registration, "context": payload}),
            {"data": {"untrusted_arbitrary_key": True}, "label": "test"},
            frozenset({"data"}),
        ),
        ShapeCase(
            "notification_marker",
            store_entry("notification_tui_presented"),
            {"notification_id": "n"},
            frozenset({"notification_id"}),
        ),
        ShapeCase(
            "turn_history",
            validate_turn_end_data,
            {"turn_id": "a" * 32, "reason": "completed"},
            frozenset({"turn_id", "reason"}),
        ),
        ShapeCase(
            "prompt_component",
            prompt_component,
            {"offset": 0, "length": 0, "digest": digest},
            frozenset({"offset", "length", "digest"}),
        ),
        ShapeCase(
            "approval_fact", validated_approval_facts, {"action": "run"}, frozenset()
        ),
        ShapeCase(
            "approval_display",
            validated_approval_display,
            {"effective_cwd": "/x", "resolved_path": "/x/y", "utf8_bytes": 1},
            frozenset(),
        ),
        ShapeCase(
            "child_run",
            validate_child_run_started_data,
            {
                "run_id": "session:1",
                "parent_run_id": None,
                "name": "worker",
                "task": "task",
                "started_at": timestamp,
            },
            frozenset({"run_id", "task", "started_at"}),
        ),
        ShapeCase(
            "pending_queue_closed", store_entry("pending_queue_closed"), {}, frozenset()
        ),
        ShapeCase(
            "client_delivery_accepted_outcome",
            nested_client({k: v for k, v in send.items() if k != "outcome"}, "outcome"),
            {"accepted": True, "session_id": "session"},
            frozenset({"accepted", "session_id"}),
        ),
        ShapeCase(
            "client_delivery_steer_accepted_outcome",
            nested_client(
                {k: v for k, v in steer.items() if k != "outcome"}, "outcome"
            ),
            {"accepted": True},
            frozenset({"accepted"}),
        ),
        ShapeCase(
            "fact_floor_root",
            fact_root,
            {"version": 1, "oldest": [], "newest": []},
            frozenset({"version", "oldest", "newest"}),
        ),
        ShapeCase(
            "fact_floor_aggregate",
            fact_aggregate,
            {
                "fact": {"type": "pr", "pr": 1},
                "first_seq": 1,
                "last_seq": 1,
                "value_rank": [1, 0],
            },
            frozenset({"fact", "first_seq", "last_seq", "value_rank"}),
        ),
        ShapeCase(
            "fact_pr", fact_record, {"type": "pr", "pr": 1}, frozenset({"type", "pr"})
        ),
        ShapeCase(
            "fact_pr_verdict",
            fact_record,
            {"type": "pr_verdict", "pr": 1, "verdict": "pass"},
            frozenset({"type", "pr", "verdict"}),
        ),
        ShapeCase(
            "fact_pr_head",
            fact_record,
            {"type": "pr_head", "pr": 1, "sha": "a" * 40},
            frozenset({"type", "pr", "sha"}),
        ),
        ShapeCase(
            "fact_child_status",
            fact_record,
            {"type": "child_status", "handle": "h", "status": "completed"},
            frozenset({"type", "handle", "status"}),
        ),
        ShapeCase(
            "fact_child_head",
            fact_record,
            {"type": "child_head", "handle": "h", "sha": "a" * 40},
            frozenset({"type", "handle", "sha"}),
        ),
        ShapeCase(
            "storage_manifest",
            manifest,
            {"writer_epoch": 3},
            frozenset({"writer_epoch"}),
        ),
        ShapeCase(
            "project_session_reference",
            session_reference,
            {
                "session_id": "s",
                "transcript_path": "sessions/s",
                "role": "session",
                "parent_session_id": None,
                "recorded_at": timestamp,
            },
            frozenset(
                {
                    "session_id",
                    "transcript_path",
                    "role",
                    "parent_session_id",
                    "recorded_at",
                }
            ),
        ),
        ShapeCase(
            "remote_memory_sync_state",
            lambda value: _valid_state(value, "p_x"),
            {"schema": 2, "project_id": "p_x", "files": {}, "conflicts": {}},
            frozenset({"schema", "project_id", "files", "conflicts"}),
        ),
        ShapeCase(
            "remote_memory_sync_conflict",
            remote_conflict,
            {"digests": ["a" * 64, missing]},
            frozenset({"digests"}),
        ),
        ShapeCase(
            "entry_sync_state",
            lambda value: _valid_entry_sync_state(value, "p_x"),
            {
                "schema": 3,
                "project_id": "p_x",
                "format": 2,
                "entries": {},
                "schema_digest": missing,
                "conflicts": {},
                "transition": None,
            },
            frozenset(
                {
                    "schema",
                    "project_id",
                    "format",
                    "entries",
                    "schema_digest",
                    "conflicts",
                }
            ),
        ),
        ShapeCase(
            "entry_sync_schema_conflict",
            entry_conflict,
            {"kind": "schema", "digests": [missing]},
            frozenset({"kind", "digests"}),
        ),
        ShapeCase(
            "entry_sync_entry_conflict",
            entry_conflict,
            {"kind": "entries", "entry_ids": ["m_a"], "digests": [missing]},
            frozenset({"kind", "entry_ids", "digests"}),
        ),
        ShapeCase(
            "entry_sync_transition",
            _valid_entry_transition,
            {
                "id": "0" * 32,
                "previous_state": missing,
                "resolutions": {},
                "candidates": {},
            },
            frozenset({"id", "previous_state", "resolutions", "candidates"}),
        ),
        ShapeCase(
            "entry_sync_schema_resolution_candidate",
            candidate,
            {
                "kind": "schema",
                "local": missing,
                "remote": missing,
                "prepared": missing,
            },
            frozenset({"kind", "local", "remote", "prepared"}),
        ),
        ShapeCase(
            "entry_sync_entry_resolution_candidate",
            candidate,
            {
                "kind": "entries",
                "entry_ids": ["m_a"],
                "local": missing,
                "remote": missing,
                "prepared": missing,
            },
            frozenset({"kind", "entry_ids", "local", "remote", "prepared"}),
        ),
        ShapeCase(
            "account_publication_marker",
            publication,
            {"provider": "codex", "name": "default", "sha256": "a" * 64},
            frozenset({"provider", "name", "sha256"}),
        ),
        ShapeCase(
            "account_model_listing",
            lambda row: model_listings._decode(row, listing_route, 1.0),
            listing,
            frozenset(listing),
        ),
        ShapeCase("account_model_listing.home", model_listings._home, listing["home"], frozenset(listing["home"])),
        ShapeCase(
            "account_model_listing.model", model_listings._model, listing["models"][0],
            frozenset(listing["models"][0]),
        ),
        ShapeCase(
            "account_model_listing.attempt", model_listings._attempt, listing["attempt"],
            frozenset(listing["attempt"]),
        ),
        ShapeCase(
            "account_pool",
            lambda row: pool_format.decode_pool(json.dumps(row).encode()),
            pool_row, frozenset(pool_row),
        ),
        # test-contract: seam the pool's nested-row validators, the owners of these key sets.
        ShapeCase("account_pool.pick", pool_format._pick, pool_row["picks"]["codex:first"][0], frozenset({"at", "model"})),
        # test-contract: seam the pool's nested-row validators, the owners of these key sets.
        ShapeCase("account_pool.mark", pool_format._mark, pool_row["marks"]["codex:first"], frozenset({"cause", "until"})),
        # test-contract: seam the pool's nested-row validators, the owners of these key sets.
        ShapeCase("account_pool.alert", pool_format._alert, pool_row["alert"], frozenset(pool_row["alert"])),
        ShapeCase(
            "account_pool_wake",
            # test-contract: seam the pool.wake decoder, the owner of this key set.
            lambda row: pool_format._decode_wake(json.dumps(row).encode()),
            {"version": 1, "seq": 3}, frozenset({"version", "seq"}),
        ),
        ShapeCase(
            "memory_history_provenance",
            ProjectMemoryHistoryMixin._validate_provenance,
            {
                "session_id": "s",
                "seq_start": 1,
                "seq_end": 1,
                "fragment_start": 0,
                "fragment_end": 1,
                "model": "m",
                "usage": {},
            },
            frozenset({"session_id", "seq_start", "seq_end"}),
        ),
        ShapeCase(
            "entry_memory_snapshot_reference",
            snapshot_reference,
            {"state": "a" * 64},
            frozenset({"state"}),
        ),
        ShapeCase(
            "entry_memory_snapshot_reference",
            published_snapshot_reference,
            {"state": state_digest},
            frozenset({"state"}),
        ),
        ShapeCase(
            "legacy_memory_snapshot",
            published_legacy_snapshot,
            {name: legacy_digest for name in ("brief.md", "state.md", "backlog.md", "changelog.md", "decisions.md")},
            frozenset({"brief.md", "state.md", "backlog.md", "changelog.md", "decisions.md"}),
        ),
        ShapeCase(
            "legacy_memory_snapshot",
            history_legacy_snapshot,
            {name: legacy_digest for name in ("brief.md", "state.md", "backlog.md", "changelog.md", "decisions.md")},
            frozenset({"brief.md", "state.md", "backlog.md", "changelog.md", "decisions.md"}),
        ),
        ShapeCase(
            "eviction_reasoning_receipt_metadata",
            _valid_persisted_reasoning_receipt_metadata,
            {"context_evicted": True, "source_seq": 1},
            frozenset({"context_evicted", "source_seq"}),
        ),
        ShapeCase(
            "eviction_view_item",
            _resolves_as_full_view,
            {"seq": 1, "message": Message(MessageRole.ASSISTANT, [TextContent("kept")]).to_dict()},
            frozenset({"seq", "message"}),
        ),
        ShapeCase(
            "response_action",
            validate_terminal_transition_data,
            {"action": "cancel"},
            frozenset({"action"}),
        ),
        ShapeCase(
            "response_action_reason",
            validate_terminal_transition_data,
            {"action": "cancel", "reason": "superseded"},
            frozenset({"action"}),
        ),
        ShapeCase(
            "response_action_report",
            validate_terminal_transition_data,
            {"action": "finish", "report": {"status": "done", "summary": "ok"}},
            frozenset({"action", "report"}),
        ),
        ShapeCase(
            "response_report",
            lambda value: validate_terminal_transition_data(
                {"action": "finish", "report": value}
            ),
            {"status": "done", "summary": "ok"},
            frozenset({"status", "summary"}),
        ),
        ShapeCase(
            "child_idle_notification",
            validate_child_idle_notification_data,
            {
                "origin": "notification",
                "kind": "child_idle",
                "child_instance_id": "child",
                "child_session_path": "/sessions/child",
                "description": "waiting",
                "status": "child_idle",
                "text": "waiting",
                "ask_parent_question_id": None,
                "display_only": True,
            },
            frozenset(),
        ),
        ShapeCase(
            "project_registry_record",
            validate_project_record,
            project,
            frozenset(
                {
                    "schema_version",
                    "project_id",
                    "name",
                    "scope",
                    "created_at",
                    "updated_at",
                    "canonical_integration_root",
                }
            ),
        ),
        ShapeCase(
            "memory_state_root",
            exact(
                "format-2 memory state",
                {
                    "entries",
                    "format",
                    "schema",
                    "generation",
                    "project_id",
                    "compacted_through_version",
                },
            ),
            {
                key: None
                for key in (
                    "entries",
                    "format",
                    "schema",
                    "generation",
                    "project_id",
                    "compacted_through_version",
                )
            },
            frozenset(
                {
                    "entries",
                    "format",
                    "schema",
                    "generation",
                    "project_id",
                    "compacted_through_version",
                }
            ),
        ),
        ShapeCase(
            "memory_state_root",
            published_state_root,
            state,
            frozenset(state),
        ),
        ShapeCase(
            "memory_schema",
            exact("memory schema", {"profile", "version", "kinds"}),
            {key: None for key in ("profile", "version", "kinds")},
            frozenset({"profile", "version", "kinds"}),
        ),
        ShapeCase(
            "memory_kind",
            exact(
                "memory kind",
                {
                    "default_expiry_days",
                    "description",
                    "key",
                    "name",
                    "prompt_max_entries",
                    "prompt_mode",
                    "prompt_priority",
                },
            ),
            {
                key: None
                for key in (
                    "default_expiry_days",
                    "description",
                    "key",
                    "name",
                    "prompt_max_entries",
                    "prompt_mode",
                    "prompt_priority",
                )
            },
            frozenset(
                {
                    "default_expiry_days",
                    "description",
                    "key",
                    "name",
                    "prompt_max_entries",
                    "prompt_mode",
                    "prompt_priority",
                }
            ),
        ),
        ShapeCase(
            "memory_entry",
            exact(
                "memory entry",
                {
                    "status",
                    "supersedes",
                    "accepted_by",
                    "project_id",
                    "valid_from",
                    "created_at",
                    "superseded_by",
                    "representation",
                    "id",
                    "kind",
                    "text",
                    "section",
                    "sources",
                    "migration_order",
                    "accepted_at",
                    "seen_at",
                    "expiry_is_default",
                    "valid_until",
                    "last_operation_id",
                    "expires_at",
                    "migration_source",
                    "automatic",
                    "updated_at",
                },
            ),
            {
                key: None
                for key in (
                    "status",
                    "supersedes",
                    "accepted_by",
                    "project_id",
                    "valid_from",
                    "created_at",
                    "superseded_by",
                    "representation",
                    "id",
                    "kind",
                    "text",
                    "section",
                    "sources",
                    "migration_order",
                    "accepted_at",
                    "seen_at",
                    "expiry_is_default",
                    "valid_until",
                    "last_operation_id",
                    "expires_at",
                    "migration_source",
                    "automatic",
                    "updated_at",
                )
            },
            frozenset(
                {
                    "status",
                    "supersedes",
                    "accepted_by",
                    "project_id",
                    "valid_from",
                    "created_at",
                    "superseded_by",
                    "representation",
                    "id",
                    "kind",
                    "text",
                    "section",
                    "sources",
                    "migration_order",
                    "accepted_at",
                    "seen_at",
                    "expiry_is_default",
                    "valid_until",
                    "last_operation_id",
                    "expires_at",
                    "migration_source",
                    "automatic",
                    "updated_at",
                }
            ),
        ),
        ShapeCase(
            "memory_entry",
            persisted_legacy_entry,
            {
                "id": "m_" + "a" * 32,
                "project_id": "p_" + "a" * 32,
                "kind": "state",
                "text": "State",
                "representation": "entry",
                "status": "active",
                "created_at": timestamp,
                "updated_at": timestamp,
                "seen_at": timestamp,
                "expires_at": None,
                "valid_from": timestamp,
                "valid_until": None,
                "supersedes": [],
                "superseded_by": [],
                "sources": [],
                "automatic": False,
                "accepted_at": None,
                "accepted_by": None,
                "last_operation_id": "op_" + "b" * 32,
                "section": None,
                "migration_order": None,
                "migration_source": None,
            },
            legacy_entry_fields,
        ),
        ShapeCase(
            "memory_missing_entry",
            exact("missing memory entry", {"missing", "id"}),
            {key: None for key in ("missing", "id")},
            frozenset({"missing", "id"}),
        ),
        ShapeCase(
            "memory_source",
            exact(
                "memory entry source",
                {
                    "seq_start",
                    "seq_end",
                    "observed_at",
                    "origins",
                    "session_id",
                    "evidence_rank",
                },
            ),
            {
                key: None
                for key in (
                    "seq_start",
                    "seq_end",
                    "observed_at",
                    "origins",
                    "session_id",
                    "evidence_rank",
                )
            },
            frozenset(
                {
                    "seq_start",
                    "seq_end",
                    "observed_at",
                    "origins",
                    "session_id",
                    "evidence_rank",
                }
            ),
        ),
        ShapeCase(
            "memory_migration_source",
            exact("memory entry migration source", {"source_digest", "source_version"}),
            {key: None for key in ("source_digest", "source_version")},
            frozenset({"source_digest", "source_version"}),
        ),
        ShapeCase(
            "memory_operation_receipt",
            exact(
                "memory operation receipt",
                {
                    "result_ids",
                    "reconciliation_key",
                    "type",
                    "target_ids",
                    "automatic",
                    "reason",
                    "operation_id",
                },
            ),
            {
                key: None
                for key in (
                    "result_ids",
                    "reconciliation_key",
                    "type",
                    "target_ids",
                    "automatic",
                    "reason",
                    "operation_id",
                )
            },
            frozenset(
                {
                    "result_ids",
                    "reconciliation_key",
                    "type",
                    "target_ids",
                    "automatic",
                    "reason",
                    "operation_id",
                }
            ),
        ),
        ShapeCase(
            "background_output_journal_commit",
            _BackgroundOutputArchive._validate_commit,
            {"task_id": "t", "offset": 0, "length": 1},
            frozenset({"task_id", "offset", "length"}),
        ),
        ShapeCase("client_delivery_send_acceptance", client, send, frozenset(send)),
        ShapeCase("client_delivery_steer_acceptance", client, steer, frozenset(steer)),
        ShapeCase(
            "client_delivery_queued_steer_acceptance_message",
            client,
            {**steer, "accepted_message": user_message},
            frozenset(steer),
        ),
        ShapeCase(
            "client_delivery_delivered_transition",
            client,
            {"delivery_id": "d" * 32, "method": "steer", "status": "delivered"},
            frozenset({"delivery_id", "method", "status"}),
        ),
        ShapeCase(
            "client_delivery_dropped_transition",
            client,
            {
                "delivery_id": "d" * 32,
                "method": "steer",
                "status": "dropped",
                "reason": "restart",
            },
            frozenset({"delivery_id", "method", "status", "reason"}),
        ),
        ShapeCase(
            "tool_result_text",
            lambda value: _validate_text_block("x", value),
            {
                "type": "text",
                "text": "x",
                "truncated": False,
                "full_size": 1,
                "full_size_chars": 1,
                "next_offset": 1,
                "spill_path": "/x",
                "annotations": {},
                "_meta": {"io.github.hwang2409.zeta/memory": "exclude"},
            },
            frozenset({"type", "text", "truncated", "full_size"}),
        ),
        ShapeCase(
            "tool_result_image",
            lambda value: _validate_image_block("x", value, complete_image=False),
            {
                "type": "image",
                "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
                "mimeType": "image/png",
                "caption": "x",
                "path": "/x",
                "width": 1,
                "height": 1,
                "size": 1,
                "annotations": {},
                "_meta": {"io.github.hwang2409.zeta/memory": "exclude"},
            },
            frozenset({"type", "data", "mimeType"}),
        ),
        ShapeCase(
            "tool_result_resource",
            lambda value: _validate_resource_block("x", value),
            {
                "type": "resource",
                "resource": {"uri": "x", "text": "x"},
                "annotations": {},
                "_meta": {"io.github.hwang2409.zeta/memory": "exclude"},
            },
            frozenset({"type", "resource"}),
        ),
        ShapeCase(
            "tool_result_resource_contents",
            lambda value: _validate_resource_block(
                "x", {"type": "resource", "resource": value}
            ),
            {"uri": "x", "mimeType": "text/plain", "text": "x"},
            frozenset({"uri", "text"}),
        ),
        ShapeCase(
            "tool_result_annotations",
            lambda value: _validate_annotations("x", value),
            {"audience": ["user"], "priority": 1.0, "lastModified": timestamp},
            frozenset(),
        ),
        ShapeCase(
            "tool_result_meta",
            lambda value: _validate_tool_content_meta("x", value),
            {"io.github.hwang2409.zeta/memory": "exclude"},
            frozenset({"io.github.hwang2409.zeta/memory"}),
        ),
        ShapeCase(
            "attention_record",
            AttentionRecord.from_dict,
            attention,
            frozenset(
                {
                    "id",
                    "created_at",
                    "session_id",
                    "project_id",
                    "entry_id",
                    "entry_seq",
                    "lane",
                    "title",
                    "why",
                    "recommendation",
                    "status",
                }
            ),
        ),
        ShapeCase(
            "attention_resolved_by",
            ResolvedBy.from_dict,
            {"message_id": "b" * 32, "from_project": "p", "from_session": "s"},
            frozenset({"message_id", "from_project", "from_session"}),
        ),
        ShapeCase(
            "attention_unverified_reply",
            UnverifiedReply.from_dict,
            {
                "message_id": "b" * 32, "via": "inbox", "from_project": "p",
                "from_session": "s", "received_at": timestamp,
            },
            frozenset({"message_id", "via", "from_project", "from_session", "received_at"}),
        ),
        ShapeCase(
            "attention_fork_meta",
            attention_fork,
            {"forked_from_session": "s", "forked_at_entry": "e", "attention_id": "a"},
            frozenset({"forked_from_session", "forked_at_entry", "attention_id"}),
        ),
        ShapeCase(
            "transcript_recovery.evidence",
            parse_evidence_manifest,
            recovery_evidence,
            frozenset(recovery_evidence),
        ),
        ShapeCase(
            "transcript_recovery.state",
            parse_recovery_record,
            recovery_state,
            frozenset(recovery_state),
        ),
        ShapeCase(
            "transcript_recovery.target",
            recovery_target_parser,
            recovery_target,
            frozenset(recovery_target),
        ),
        ShapeCase(
            "retention_history",
            validate_retention_history,
            {
                "timestamp": timestamp,
                "mode": "preview",
                "days": 30,
                "armed_by_zeta_version": None,
                "preview_id": "preview-1",
                "cutoff": timestamp,
                "root_ids": [],
                "count": 0,
                "descendant_count": 0,
                "bytes": 0,
                "skip_counts": {},
                "progress_counts": {},
                "errors": [],
                "disable_pending": False,
            },
            frozenset({
                "timestamp", "mode", "days", "root_ids", "count",
                "descendant_count", "bytes", "skip_counts", "progress_counts",
                "errors", "disable_pending",
            }),
        ),
        ShapeCase(
            "retention_arm",
            validate_retention_arm,
            {
                "schema_version": 1,
                "gate_version": 1,
                "armed_by_zeta_version": "1.0.0",
                "armed_at": timestamp,
                "preview_id": "preview-1",
            },
            ACCEPTED_KEY_SETS["retention_arm"],
        ),
        ShapeCase(
            "retention_preview",
            validate_retention_preview,
            {
                "preview_id": "preview-1",
                "days": 30,
                "cutoff": timestamp,
                "root_ids": ["root-1"],
                "count": 1,
                "bytes": 10,
                "created_at": timestamp,
            },
            ACCEPTED_KEY_SETS["retention_preview"],
        ),
        ShapeCase(
            "retention_reservation",
            validate_retention_reservation,
            {
                "schema_version": 1,
                "session_id": "root-1",
                "transaction_id": "transaction-1",
                "source_path": "sessions/root-1",
                "trash_path": "session-trash/root-1.transaction-1",
                "device": 1,
                "inode": 2,
            },
            ACCEPTED_KEY_SETS["retention_reservation"],
        ),
        ShapeCase(
            "retention_manifest",
            validate_retention_manifest,
            {
                "schema_version": 1,
                "session_id": "root-1",
                "transaction_id": "transaction-1",
                "device": 1,
                "inode": 2,
                "descendants": ["child-1"],
                "bytes": 10,
                "stage": "quarantined",
                "generation": 3,
            },
            ACCEPTED_KEY_SETS["retention_manifest"],
        ),
        ShapeCase(
            "retention_state",
            validate_retention_state,
            {
                "root_id": "root-1",
                "device": 1,
                "inode": 2,
                "cutoff": timestamp,
                "walk_started_at": timestamp,
                "lease_epoch": "lease-1",
                "frontier": [["agents", "1"]],
                "completed_directories": [["agents", 1, 2, 3]],
                "max_activity": 3,
                "bytes": 10,
                "descendant_ids": ["child-1"],
                "entry_count": 4,
                "reference_cursor": {},
                "start_generation": 5,
                "references": {},
                "phase": "walk",
                "preview": None,
            },
            ACCEPTED_KEY_SETS["retention_state"],
        ),
        ShapeCase(
            "inbox_delegation",
            lambda value: (
                reject_unknown_keys(value, "inbox_delegation"),
                _exact_dict(value, {"from_project", "kind"}, "inbox_delegation"),
            ),
            {"from_project": "p_" + "a" * 32, "kind": "question"},
            frozenset({"from_project", "kind"}),
        ),
        ShapeCase(
            "sent_message_ledger.from",
            _v2.decode_from,
            {"project": "p_" + "a" * 30, "session": "c" * 32},
            frozenset({"project", "session"}),
        ),
        ShapeCase(
            "sent_message_ledger.recipient_body_ref",
            _v2.decode_recipient_body_ref,
            {"file": "bodies/" + "a" * 32 + ".txt"},
            frozenset({"file"}),
        ),
        ShapeCase(
            "sent_message_ledger.sender_spill_ref",
            _v2.decode_sender_spill_ref,
            {
                "file": "project-inbox-sent-spill/" + "a" * 32 + ".txt",
                "length": 5,
                "sha256": "d" * 64,
            },
            frozenset({"file", "length", "sha256"}),
        ),
        ShapeCase(
            "sent_message_ledger.envelope",
            _v2.decode_envelope,
            _v2_envelope,
            frozenset(
                {
                    "schema_version",
                    "id",
                    "from",
                    "to_project",
                    "kind",
                    "title",
                    "body",
                    "created_at",
                }
            ),
        ),
        ShapeCase(
            "sent_message_ledger.v2_record",
            _v2.decode_record,
            {
                "id": "a" * 32,
                "created_at": "2026-01-01T00:00:00.000000Z",
                "target_project": "p_" + "a" * 30,
                "publication": "pending",
                "envelope": _v2_envelope,
                "reported": [],
            },
            frozenset(
                {"id", "created_at", "target_project", "publication", "envelope"}
            ),
        ),
        ShapeCase(
            "zeta.session_tree_budget_windows_v1",
            lambda row: _WindowLedger.parse(row, "root"),
            {
                "version": 2, "root_session_id": "root", "current_window_id": "2026-12-17",
                "config": {"limits": {"requests": 1, "tokens": 1, "provider_turns": 1},
                           "policy": {"kind": "utc_day", "warning_percents": [70, 90]}},
                "windows": {"2026-12-17": {"used": {"requests": 0, "tokens": 0, "provider_turns": 0},
                                           "updated_at": "2026-12-17T00:00:00.000000Z"}},
                "in_flight_attempts": [], "outbox": [],
            },
            frozenset({"version", "root_session_id", "config", "current_window_id", "windows",
                       "in_flight_attempts", "outbox"}),
        ),
        ShapeCase("zeta.session_tree_budget_window_event_v1", parse_window_event,
                  window_event, frozenset(window_event)),
        ShapeCase(
            "zeta.session_tree_budget_window_event_v2",
            parse_window_event,
            {
                **window_event,
                "generation_id": 1,
                "event_id": window_event_id_v2("root", 1, "2026-12-17", "renewal", window_event),
            },
            frozenset({*window_event, "generation_id"}),
        ),
        ShapeCase(
            "zeta.session_tree_budget_v4",
            lambda row: _V4Ledger.parse(row, "root"),
            {
                "version": 4,
                "root_session_id": "root",
                "state": "active",
                "configuration_revision": 0,
                "active_generation_id": 1,
                "continuation_lineage_id": 1,
                "next_generation_id": 2,
                "next_lineage_id": 2,
                "lineages": [
                    {
                        "id": 1,
                        "mode": "cumulative",
                        "used": {"requests": 0, "tokens": 0, "provider_turns": 0},
                        "updated_at": timestamp,
                    }
                ],
                "generations": [
                    {
                        "id": 1,
                        "lineage_id": 1,
                        "status": "active",
                        "limits": {"requests": 1, "tokens": 1, "provider_turns": 1},
                        "policy": None,
                        "admitted_turns": [],
                        "in_flight_attempts": [],
                        "outbox": [],
                        "created_at": timestamp,
                    }
                ],
                "last_mutation": None,
                "updated_at": timestamp,
            },
            frozenset({
                "version", "root_session_id", "state", "configuration_revision",
                "active_generation_id", "continuation_lineage_id",
                "next_generation_id", "next_lineage_id",
                "lineages", "generations", "last_mutation", "updated_at",
            }),
        ),
        ShapeCase(
            "zeta.session_tree_budget_v4.last_mutation",
            lambda row: _V4Ledger.parse({
                "version": 4,
                "root_session_id": "root",
                "state": "cleared",
                "configuration_revision": 1,
                "active_generation_id": None,
                "continuation_lineage_id": None,
                "next_generation_id": 2,
                "next_lineage_id": 2,
                "lineages": [],
                "generations": [],
                "last_mutation": row,
                "updated_at": timestamp,
            }, "root"),
            {
                "operation_digest": "a" * 64,
                "request_identity_digest": "b" * 64,
                "committed": {
                    "session_id": "root",
                    "duplicate": False,
                    "change_id": "c" * 64,
                    "configuration_revision": 1,
                    "prior_state": "active",
                    "state": "cleared",
                    "generation_id": None,
                    "session_tree_budget": None,
                    "session_tree_budget_window": None,
                    "committed_at": timestamp,
                },
            },
            frozenset({"operation_digest", "request_identity_digest", "committed"}),
        ),
        ShapeCase(
            "zeta.session_tree_budget_v4.committed",
            lambda row: validate_committed_result(row, "root"),
            {
                "session_id": "root",
                "duplicate": False,
                "change_id": "c" * 64,
                "configuration_revision": 1,
                "prior_state": "active",
                "state": "cleared",
                "generation_id": None,
                "session_tree_budget": None,
                "session_tree_budget_window": None,
                "committed_at": timestamp,
            },
            frozenset({
                "session_id", "duplicate", "change_id", "configuration_revision",
                "prior_state", "state", "generation_id",
                "session_tree_budget", "session_tree_budget_window", "committed_at",
            }),
        ),
        ShapeCase(
            "zeta.session_tree_budget_v4.lineage_cumulative",
            lambda row: _V4Ledger.parse({
                "version": 4,
                "root_session_id": "root",
                "state": "cleared",
                "configuration_revision": 0,
                "active_generation_id": None,
                "continuation_lineage_id": 1,
                "next_generation_id": 2,
                "next_lineage_id": 2,
                "lineages": [row],
                "generations": [],
                "last_mutation": None,
                "updated_at": timestamp,
            }, "root"),
            {
                "id": 1,
                "mode": "cumulative",
                "used": {"requests": 0, "tokens": 0, "provider_turns": 0},
                "updated_at": timestamp,
            },
            frozenset({"id", "mode", "used", "updated_at"}),
        ),
        ShapeCase(
            "zeta.session_tree_budget_v4.lineage_utc_day",
            lambda row: _V4Ledger.parse({
                "version": 4,
                "root_session_id": "root",
                "state": "cleared",
                "configuration_revision": 0,
                "active_generation_id": None,
                "continuation_lineage_id": 1,
                "next_generation_id": 2,
                "next_lineage_id": 2,
                "lineages": [row],
                "generations": [],
                "last_mutation": None,
                "updated_at": "2026-12-17T00:00:00.000000Z",
            }, "root"),
            {
                "id": 1,
                "mode": "utc_day",
                "current_window_id": "2026-12-17",
                "windows": {
                    "2026-12-17": {
                        "used": {"requests": 0, "tokens": 0, "provider_turns": 0},
                        "updated_at": "2026-12-17T00:00:00.000000Z",
                    }
                },
            },
            frozenset({"id", "mode", "current_window_id", "windows"}),
        ),
        ShapeCase(
            "zeta.session_tree_budget_v4.generation",
            lambda row: _V4Ledger.parse({
                "version": 4,
                "root_session_id": "root",
                "state": "active",
                "configuration_revision": 0,
                "active_generation_id": 1,
                "continuation_lineage_id": 1,
                "next_generation_id": 2,
                "next_lineage_id": 2,
                "lineages": [
                    {
                        "id": 1,
                        "mode": "cumulative",
                        "used": {"requests": 0, "tokens": 0, "provider_turns": 0},
                        "updated_at": timestamp,
                    }
                ],
                "generations": [row],
                "last_mutation": None,
                "updated_at": timestamp,
            }, "root"),
            {
                "id": 1,
                "lineage_id": 1,
                "status": "active",
                "limits": {"requests": 1, "tokens": 1, "provider_turns": 1},
                "policy": None,
                "admitted_turns": [],
                "in_flight_attempts": [],
                "outbox": [],
                "created_at": timestamp,
            },
            frozenset({
                "id", "lineage_id", "status", "limits", "policy",
                "admitted_turns", "in_flight_attempts", "outbox", "created_at",
            }),
        ),
        ShapeCase(
            "zeta.session_tree_budget_v4.admitted_turn",
            lambda row: _V4Ledger.parse({
                "version": 4,
                "root_session_id": "root",
                "state": "active",
                "configuration_revision": 0,
                "active_generation_id": 1,
                "continuation_lineage_id": 1,
                "next_generation_id": 2,
                "next_lineage_id": 2,
                "lineages": [
                    {
                        "id": 1,
                        "mode": "cumulative",
                        "used": {"requests": 0, "tokens": 0, "provider_turns": 1},
                        "updated_at": timestamp,
                    }
                ],
                "generations": [
                    {
                        "id": 1,
                        "lineage_id": 1,
                        "status": "active",
                        "limits": {"requests": 1, "tokens": 1, "provider_turns": 1},
                        "policy": None,
                        "admitted_turns": [row],
                        "in_flight_attempts": [],
                        "outbox": [],
                        "created_at": timestamp,
                    }
                ],
                "last_mutation": None,
                "updated_at": timestamp,
            }, "root"),
            {
                "id": "a" * 32,
                "generation_id": 1,
                "lineage_id": 1,
                "owner_incarnation": "b" * 32,
                "source_session_id": "root",
                "source_kind": "foreground",
                "created_at": timestamp,
            },
            frozenset({
                "id", "generation_id", "lineage_id", "owner_incarnation",
                "source_session_id", "source_kind", "created_at",
            }),
        ),
        ShapeCase(
            "zeta.session_tree_budget_v4.marker",
            lambda row: _V4Ledger.parse({
                "version": 4,
                "root_session_id": "root",
                "state": "active",
                "configuration_revision": 0,
                "active_generation_id": 1,
                "continuation_lineage_id": 1,
                "next_generation_id": 2,
                "next_lineage_id": 2,
                "lineages": [
                    {
                        "id": 1,
                        "mode": "cumulative",
                        "used": {"requests": 1, "tokens": 0, "provider_turns": 1},
                        "updated_at": timestamp,
                    }
                ],
                "generations": [
                    {
                        "id": 1,
                        "lineage_id": 1,
                        "status": "active",
                        "limits": {"requests": 1, "tokens": 1, "provider_turns": 1},
                        "policy": None,
                        "admitted_turns": [],
                        "in_flight_attempts": [row],
                        "outbox": [],
                        "created_at": timestamp,
                    }
                ],
                "last_mutation": None,
                "updated_at": timestamp,
            }, "root"),
            {
                "id": "a" * 32,
                "generation_id": 1,
                "owner_incarnation": "b" * 32,
                "source_session_id": "root",
                "source_kind": "foreground",
                "created_at": timestamp,
                "window_id": None,
            },
            frozenset({
                "id", "generation_id", "owner_incarnation",
                "source_session_id", "source_kind", "created_at", "window_id",
            }),
        ),
        ShapeCase(
            "zeta.session_tree_budget_set_operation_v1",
            lambda row: parse_receipt(row, "root", validate_committed_result),
            {
                "version": 1,
                "operation_digest": "a" * 64,
                "request_identity_digest": "b" * 64,
                "state": "pending",
                "committed": None,
            },
            frozenset({
                "version", "operation_digest", "request_identity_digest", "state", "committed",
            }),
        ),
        ShapeCase("zeta.new_session_operation_v2", lambda row: _decode_operation(_canonical(row)),
                  operation_v2, frozenset(operation_v2)),
        ShapeCase("zeta.new_session_operation_initial_settings_v2",
                  lambda row: _decode_operation(_canonical({**operation_v2, "initial_settings": row})),
                  window_settings, frozenset(window_settings)),
        ShapeCase(
            "zeta.new_session_operation_v1",
            lambda row: _decode_operation(_canonical(row)),
            {"version": 1, "operation_digest": "a" * 64, "request_identity_digest": "b" * 64,
             "initial_settings": {"provider": "claude", "model": "model", "cwd": "/path",
                                  "approval_mode": "ask", "session_tree_budget": None},
             "initial_settings_state": "pending"},
            frozenset({"version", "operation_digest", "request_identity_digest",
                       "initial_settings", "initial_settings_state"}),
        ),
        ShapeCase(
            "zeta.child_run_spawn_operation_v1",
            validate_aggregate_mapping,
            {"version": 1, "records": {}},
            frozenset({"version", "records"}),
        ),
        ShapeCase(
            "zeta.child_run_spawn_operation_v1.worktree",
            WorktreeReservation.from_mapping,
            {
                "name": "wt-1",
                "path": "/repo/.worktrees/wt-1",
                "branch": "feat/wt-1",
                "base": "origin/main",
                "base_sha": "a" * 40,
            },
            frozenset({"name", "path", "branch", "base", "base_sha"}),
        ),
        ShapeCase(
            "agent_lifecycle.worktree",
            lambda row: _validate_worktree({"worktree": row}),
            {
                "name": "wt-1",
                "path": "/repo/.worktrees/wt-1",
                "branch": "feat/wt-1",
                "base": "origin/main",
                "base_sha": "a" * 40,
                "state": "removed",
            },
            frozenset({"name", "path", "branch"}),
        ),
        ShapeCase(
            "sent_message_ledger.v2_root",
            _v2.decode_root,
            {
                "schema_version": 2,
                "records": [
                    {
                        "id": "a" * 32,
                        "created_at": "2026-01-01T00:00:00.000000Z",
                        "target_project": "p_" + "a" * 30,
                        "publication": "published",
                        "reported": [],
                    }
                ],
            },
            frozenset({"schema_version", "records"}),
        ),
        ShapeCase(
            "provider_cause",
            lambda row: read_provider_cause(row) is not None,
            {"code": "usage_limit", "resets_at": "2026-12-31T00:00:00Z"},
            frozenset({"code"}),
        ),
        *_watch_shape_cases(tmp_path),
        ShapeCase(
            "runtime_lease_owner",
            lambda record: _lease_owner_read(tmp_path, record),
            {"execution_epoch": "e" * 32, "pid": 1, "process_start": None, "surface": "serve", "control": "/tmp/s.sock"},
            frozenset(),
        ),
    ]

    try:
        assert {case.name for case in cases} == (
            set(ACCEPTED_KEY_SETS) - _RETIRED_KEY_SETS
        )
        for case in cases:
            result = case.validator(dict(case.valid))
            assert result is not False, case.name
            _assert_invalid(
                case.validator,
                {**case.valid, "_registry_probe_extra": True},
                f"{case.name} extra",
            )
            for key in case.required:
                missing_key = dict(case.valid)
                del missing_key[key]
                _assert_invalid(
                    case.validator, missing_key, f"{case.name} missing {key}"
                )
            if case.name.startswith("retention_"):
                typed_key = min(case.required)
                wrong_type = dict(case.valid)
                wrong_type[typed_key] = object()
                _assert_invalid(
                    case.validator,
                    wrong_type,
                    f"{case.name} wrong type for {typed_key}",
                )
    finally:
        os.close(account_fd)
        store.close()


def _lease_owner_read(tmp_path: Path, record: dict[str, object]) -> bool:
    from zeta.core.session_execution import _owner_record

    path = tmp_path / "runtime.lease"
    path.write_text(json.dumps(record), encoding="utf-8")
    fd = os.open(path, os.O_RDONLY)
    try:
        return _owner_record(fd) is not None
    finally:
        os.close(fd)


def _watch_shape_cases(tmp_path: Path) -> list[ShapeCase]:
    from tests.support.notification_fixtures import notification_payloads
    from zeta.core.checkpoints import ConversationEntry as Entry
    from zeta.core.store._validation import validate_watch_result_data
    from zeta.watch.effects import external_selector
    from zeta.watch.input import result_message, validate_committed_input
    from zeta.watch.ledger import Record, _Rows
    from zeta.watch.polling import _Cadence
    from zeta.watch.references import _NAME as REFS_NAME
    from zeta.watch.references import _read as read_refs
    from zeta.watch.service import _selector

    watch_dir = tmp_path / "watch"
    watch_dir.mkdir()

    def stored(name: str, reader: Callable[[int], object]) -> Validator:
        def validate(payload: dict[str, object]) -> object:
            (watch_dir / name).write_text(json.dumps(payload))
            fd = os.open(watch_dir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                return reader(fd)
            finally:
                os.close(fd)

        return validate

    result = dict(notification_payloads()["watch_result"])
    watch_id = "c" * 32
    external = {"selector": "gh_run", "repo": "owner/repo", "run_id": 1, "attempt": 1}
    watch_input = {**result, "result_id": watch_id, "result": {**external, "conclusion": "success"}}
    message = result_message(watch_id, watch_input["result"])
    record = {"state": "pending", "spec": {"selector": "child", "handle": "root:1"},
              "binding": {"principal": "owner"}, "result": None}
    ledger = {"version": 1, "owner": "owner", "watches": {watch_id: record}, "operations": {}}
    operation = {"watches": [watch_id], "fingerprint": "d" * 64}
    pr_checks = {"selector": "pr_checks", "repo": "owner/repo", "pr": 1, "head": "a" * 40}
    return [
        ShapeCase("watch_result", validate_watch_result_data, result, frozenset(result)),
        ShapeCase("watch_result.owner", lambda owner: validate_watch_result_data({**result, "owner": owner}),
                  result["owner"], frozenset(result["owner"])),
        ShapeCase("watch_input_row",
                  lambda row: validate_committed_input(Entry(1, watch_id, None, "main", "watch_input", row), message),
                  {"message": message.to_dict(), "watch_input": watch_input, "watch_route": ["role", "switch"]},
                  frozenset({"message", "watch_input", "watch_route"})),
        ShapeCase("watch_ledger", lambda raw: _Rows("owner", raw), ledger, frozenset(ledger)),
        ShapeCase("watch_ledger.operation", lambda raw: _Rows("owner", {**ledger, "operations": {"1." + "e" * 32: raw}}),
                  operation, frozenset(operation)),
        ShapeCase("watch_ledger.record", lambda raw: Record.load(watch_id, raw), record, frozenset(record)),
        ShapeCase("watch_cadence", stored("cadence.json", lambda fd: _Cadence.load(fd, "cadence.json")),
                  {"v": 1, "cursor": "", "next_allowed": 0, "in_flight": False},
                  frozenset({"v", "cursor", "next_allowed", "in_flight"})),
        ShapeCase("watch_references", stored(REFS_NAME, read_refs), {"version": 1, "watches": {watch_id: [None, None]}},
                  frozenset({"version", "watches"})),
        ShapeCase("watch_spec.child", _selector, {"selector": "child", "handle": "root:1"},
                  frozenset({"selector", "handle"})),
        ShapeCase("watch_spec.gh_run", external_selector, external, frozenset(external)),
        ShapeCase("watch_spec.pr_checks", external_selector, pr_checks, frozenset(pr_checks)),
    ]


def test_registry_delta_requires_epoch_and_names_the_fix() -> None:
    predecessor = {
        "writer_epoch": 3,
        "accepted_key_sets": {"todo_item": ["content", "status"]},
    }
    candidate = {
        "writer_epoch": 3,
        "accepted_key_sets": {"todo_item": ["content", "status", "extra"]},
    }
    with pytest.raises(
        ValueError, match="bump the epoch in src/zeta/storage_format.py"
    ):
        compare_registry_dumps(predecessor, candidate)


def test_tool_result_meta_registry_shape_is_closed_and_epoch_gated() -> None:
    recognized = {"io.github.hwang2409.zeta/memory": "exclude"}
    for name in ("tool_result_text", "tool_result_image", "tool_result_resource"):
        assert "_meta" in ACCEPTED_KEY_SETS[name]
    assert ACCEPTED_KEY_SETS["tool_result_meta"] == frozenset(
        {"io.github.hwang2409.zeta/memory"}
    )
    assert storage_format.CLOSED_VARIANTS["tool_result_meta.memory"] == frozenset(
        {"exclude"}
    )

    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    validators: tuple[tuple[str, Callable[[dict[str, object]], object], dict[str, object]], ...] = (
        (
            "text",
            lambda value: _validate_text_block("x", value),
            {"type": "text", "text": "x", "truncated": False, "full_size": 1},
        ),
        (
            "image",
            lambda value: _validate_image_block("x", value, complete_image=False),
            {"type": "image", "data": png, "mimeType": "image/png"},
        ),
        (
            "resource",
            lambda value: _validate_resource_block("x", value),
            {"type": "resource", "resource": {"uri": "file:///x", "text": "x"}},
        ),
    )
    for label, validator, base in validators:
        accepted = validator({**base, "_meta": dict(recognized)})
        assert isinstance(accepted, dict) and accepted["_meta"] == recognized
        for bad_meta in (
            {},
            {"other.server/flag": True},
            {"io.github.hwang2409.zeta/memory": "keep"},
            {**recognized, "extra": 1},
            "exclude",
            None,
        ):
            _assert_invalid(
                validator,
                {**base, "_meta": bad_meta},
                f"{label} invalid _meta {bad_meta!r}",
            )

    current = storage_format.registry_dump()
    pre_meta_keys = {
        name: sorted(keys - {"_meta"})
        if name in {"tool_result_text", "tool_result_image", "tool_result_resource"}
        else sorted(keys)
        for name, keys in ACCEPTED_KEY_SETS.items()
        if name != "tool_result_meta"
    }
    pre_meta_variants = {
        name: sorted(values, key=repr)
        for name, values in storage_format.CLOSED_VARIANTS.items()
        if name != "tool_result_meta.memory"
    }
    same_epoch_predecessor = {
        **current,
        "accepted_key_sets": pre_meta_keys,
        "closed_variants": pre_meta_variants,
    }
    with pytest.raises(
        ValueError, match="bump the epoch in src/zeta/storage_format.py"
    ):
        compare_registry_dumps(same_epoch_predecessor, current)
    prior_epoch_predecessor = {
        **same_epoch_predecessor,
        "writer_epoch": 20,
    }
    assert current["writer_epoch"] == 38  # 35 CHILD_CANCEL_REASON, 36 COMPACT_COMPLETION_MIRROR, 37 account autopilot, 38 CHILD_PARK and WATCH_INPUT
    compare_registry_dumps(prior_epoch_predecessor, current)


def test_epoch_21_combined_registry_shapes_require_single_epoch_bump() -> None:
    assert ACCEPTED_KEY_SETS["zeta.child_run_spawn_operation_v1"] == frozenset(
        {"version", "records"}
    )
    assert ACCEPTED_KEY_SETS["zeta.child_run_spawn_operation_v1.worktree"] == frozenset(
        {"name", "path", "branch", "base", "base_sha"}
    )
    assert ACCEPTED_KEY_SETS["agent_lifecycle.worktree"] == frozenset(
        {"name", "path", "branch", "base", "base_sha", "state", "head", "dirty"}  # head, dirty: epoch 35
    )
    assert {
        storage_format.StorageFeature.RELAY_ASSIGNMENT_SENDERS: 21,
        storage_format.StorageFeature.MCP_MEMORY_EXCLUSION: 21,
        storage_format.StorageFeature.IDEMPOTENT_CHILD_RUN_SPAWN: 21,
    }.items() <= storage_format.FEATURE_EPOCHS.items()

    current = storage_format.registry_dump()
    epoch_21_shapes = {
        "tool_result_meta",
        "zeta.child_run_spawn_operation_v1",
        "zeta.child_run_spawn_operation_v1.worktree",
        "agent_lifecycle.worktree",
    }
    pre_epoch_21_keys = {
        name: sorted(keys - {"_meta"})
        if name in {"tool_result_text", "tool_result_image", "tool_result_resource"}
        else sorted(keys)
        for name, keys in ACCEPTED_KEY_SETS.items()
        if name not in epoch_21_shapes
    }
    pre_epoch_21_variants = {
        name: sorted(values, key=repr)
        for name, values in storage_format.CLOSED_VARIANTS.items()
        if name != "tool_result_meta.memory"
    }
    same_epoch_predecessor = {
        **current,
        "accepted_key_sets": pre_epoch_21_keys,
        "closed_variants": pre_epoch_21_variants,
    }
    with pytest.raises(
        ValueError, match="bump the epoch in src/zeta/storage_format.py"
    ):
        compare_registry_dumps(same_epoch_predecessor, current)
    assert current["writer_epoch"] == 38  # 35 CHILD_CANCEL_REASON, 36 COMPACT_COMPLETION_MIRROR, 37 account autopilot, 38 CHILD_PARK and WATCH_INPUT
    compare_registry_dumps(
        {**same_epoch_predecessor, "writer_epoch": 20},
        current,
    )
