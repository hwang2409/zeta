from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from zeta.attention_forks import create_discussion_fork
from zeta.attention_records import AttentionStore
from zeta.cli import usage_query
from zeta.cli.usage_query import UsageLimits, query_usage
from zeta.core.session import SessionManager
from zeta.core.session_files import write_session_file
from zeta.core.session_metadata import SessionMetadata
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    MESSAGE_ORIGIN_METADATA,
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
)

AS_OF = datetime(2026, 12, 30, tzinfo=UTC)
STARTED = "2026-12-29T00:00:00Z"


def _completion(store, input_tokens=5, output=2, *, started=STARTED, state="completed", **extras):
    return store.append_message(Message(MessageRole.ASSISTANT, [TextContent("message-canary")], metadata={
        "response_state": state,
        "request_timing": {"started_at": started},
        "provider_usage": {"input_tokens": input_tokens, "output_tokens": output, **extras},
        "model": "request-model",
        "response_model": "response-model-canary",
        "account_provider": "codex",
        "account_switch_sequence": 7,
        "auth": "auth-canary",
    }))


def _fork(home, store, anchor):
    record = AttentionStore(store.session_dir, writer_epoch=store._storage_lease.observed_epoch).request(
        session_id=store.session_id, project_id=None, entry_id=anchor.id, entry_seq=anchor.seq,
        title="fixture choice", why="generated for provenance test",
    )
    return create_discussion_fork(home, store.session_id, record.id)


def test_valid_home_without_sessions_directory_is_no_data_not_partial(tmp_path: Path):
    home = tmp_path / "home"
    with ConversationStore(home / "sessions", session_id="root") as root:
        _completion(root)
    shutil.rmtree(home / "sessions")
    empty = query_usage(home, as_of=AS_OF)
    assert not empty.coverage.partial and empty.coverage.directory_gaps == 0
    assert empty.total.requests == 0 and empty.total.total_tokens is None and empty.rows == ()


@pytest.mark.platform
def test_fork_prefix_is_charged_once_and_descendants_are_physical(tmp_path: Path):
    manager = SessionManager(tmp_path)
    with manager.create(provider="codex", model="current-model", cwd=tmp_path, auto_project=False).store as root:
        root_id = root.session_id
        user = root.append_message(Message(MessageRole.USER, [TextContent("fixture")], metadata={
            MESSAGE_ORIGIN_METADATA: MessageOrigin.USER.value,
        }))
        anchor = _completion(root)
        fork_id = _fork(tmp_path, root, anchor)
        _completion(root, 10)  # old branch survives a physical rewind
        root.append_message_fork(user.id)
        with ConversationStore(root.session_dir / "agents", session_id="1") as child:
            _completion(child, 20)
            with ConversationStore(child.session_dir / "agents", session_id="1") as grandchild:
                _completion(grandchild, 40)
    with manager.open(root_id).store as resumed:
        _completion(resumed, 80)
    with manager.open(fork_id).store as fork:
        fork_path = fork.session_dir
        anchor = _completion(fork, 160)
        nested_id = _fork(tmp_path, fork, anchor)
    with manager.open(nested_id).store as nested:
        _completion(nested, 320)
    result = query_usage(tmp_path, as_of=AS_OF)
    assert result.total.requests == 7
    assert result.total.total_tokens == 649
    assert result.coverage.inherited_rows == 3
    assert result.coverage.unknown_account == 7
    assert not result.coverage.partial
    tree = query_usage(tmp_path, session=root_id, since=None, group="conversation", as_of=AS_OF)
    assert {row.key[0]: row.stats.input_tokens for row in tree.rows} == {
        root_id: 95, f"{root_id}:1": 20, f"{root_id}:1:1": 40,
    }
    child_view = query_usage(tmp_path, session=f"{root_id}:1", since=None, as_of=AS_OF)
    assert child_view.total.input_tokens == 60
    fork_view = query_usage(tmp_path, session=fork_id, since=None, as_of=AS_OF)
    assert fork_view.total.total_tokens == 162
    (tmp_path / "sessions" / root_id).rename(tmp_path / "removed")
    missing = query_usage(tmp_path, session=fork_id, since=None, as_of=AS_OF)
    assert missing.coverage.partial and missing.coverage.unverified_origin_rows == 1
    assert missing.total.requests == 1 and missing.total.observed_input_tokens == 160
    assert missing.total.total_tokens is None
    (fork_path / "attention_fork.json").unlink()
    assert query_usage(tmp_path, session=fork_id, since=None, as_of=AS_OF) == missing


def test_request_attribution_windows_and_missing_counters(tmp_path: Path):
    with ConversationStore(tmp_path / "sessions", session_id="root") as store:
        owner = SessionMetadata.new(
            session_id="root", provider="codex", model="current-model", cwd=str(tmp_path),
            retained_tail=16, compaction_budget=1000, project_id="p_saved",
        )
        write_session_file(store.directory_fd, "meta.json", json.dumps(owner.to_dict()).encode())
        write_session_file(store.directory_fd, "preferences.json", b'{"pin":"pin-canary"}')
        _completion(store, 0, 0, started="2026-12-28T19:00:00-05:00")  # inclusive start
        _completion(store, 100, 6, cache_read_input_tokens=4, cache_creation_input_tokens=3,
                    reasoning_output_tokens=2)
        _completion(store, True, -1, cache_read_input_tokens=5)
        _completion(store, 99, 99, started=None)
        _completion(store, 1000, 1000, started="2026-12-30T00:00:00Z")  # exclusive end
        _completion(store, 5000, 50, started="2026-12-28T23:59:59Z")
        _completion(store, 1000, 1000, state="synthetic")
    model = query_usage(tmp_path, since=timedelta(days=1), as_of=AS_OF, group="model")
    assert [row.key for row in model.rows] == [("codex", "request-model")]
    assert model.total.requests == 3 and model.coverage.undated == 1
    assert model.total.observed_input_tokens == 112 and model.total.output_tokens == 6
    assert model.total.reasoning_output_tokens == 2
    assert model.total.missing_input == model.total.missing_output == 1
    assert model.total.total_tokens is None
    assert all(canary not in str(asdict(model)) for canary in ("auth-canary", "message-canary", "response-model-canary"))
    project = query_usage(tmp_path, session="root", since=None, as_of=AS_OF, group="project")
    assert project.total.requests == 5 and project.rows[0].key == ("p_saved",)
    account = query_usage(tmp_path, as_of=AS_OF, group="account")
    assert account.rows[0].key == (None,) and account.coverage.unknown_account == 4
    assert "pin-canary" not in str(asdict(account))


@pytest.mark.platform
def test_caps_and_unreadable_sources_are_not_zero_or_repaired(tmp_path: Path):
    home = tmp_path / "generated"
    empty = query_usage(home, as_of=AS_OF)
    assert empty.coverage.partial and empty.total.total_tokens is None and not home.exists()
    with ConversationStore(home / "sessions", session_id="root") as root:
        _completion(root, 0, 0)
        root_dir = root.session_dir
    zero = query_usage(home, as_of=AS_OF)
    assert zero.total.total_tokens == 0 and not zero.coverage.partial
    with ConversationStore(home / "sessions", session_id="broken") as broken:
        _completion(broken)
        path = broken.path
    path.write_bytes(path.read_bytes() + b'{"unterminated":')
    (home / "sessions" / "linked").symlink_to(root_dir, target_is_directory=True)
    before = {p: p.lstat().st_mtime_ns for p in home.rglob("*")}
    partial = query_usage(home, as_of=AS_OF)
    assert partial.coverage.unreadable_logs == 2 and partial.coverage.partial
    assert partial.total.total_tokens is None and partial.total.observed_input_tokens == 0
    assert {p: p.lstat().st_mtime_ns for p in home.rglob("*")} == before
    cap = query_usage(home, session="root", as_of=AS_OF, limits=UsageLimits(log_bytes=1))
    assert cap.coverage.capped_logs == 1 and cap.coverage.partial
    assert cap.total.requests == 0 and cap.total.observed_input_tokens is None
    directory_cap = query_usage(home, as_of=AS_OF, limits=UsageLimits(directory_entries=1))
    assert directory_cap.coverage.directory_gaps == 1 and directory_cap.coverage.partial
    assert directory_cap.total.total_tokens is None


@pytest.mark.platform
def test_changed_log_is_not_published_and_next_query_reads_replacement(tmp_path: Path, monkeypatch):
    with ConversationStore(tmp_path / "sessions", session_id="root") as store:
        _completion(store)
        path = store.path
    read = usage_query.physical_entries
    initial = path.read_bytes()
    # Replace the name after validation, keeping identical bytes and a distinct inode.
    def replace(*args, **kwargs):
        yield from read(*args, **kwargs)
        temporary = path.with_suffix(".replacement")
        temporary.write_bytes(initial)
        os.replace(temporary, path)

    with monkeypatch.context() as patch:
        patch.setattr(usage_query, "physical_entries", replace)
        changed = query_usage(tmp_path, as_of=AS_OF)
    assert changed.coverage.unreadable_logs == 1
    assert changed.total.total_tokens is None
    assert query_usage(tmp_path, as_of=AS_OF).total.total_tokens == 7


def test_invalid_message_payload_cannot_contribute_usage(tmp_path: Path):
    with ConversationStore(tmp_path / "sessions", session_id="root") as store:
        _completion(store)
        path = store.path
    header, record = path.read_bytes().splitlines()
    invalid = json.loads(record)
    # The envelope, links, and completion metadata still look valid. Only the
    # shared message validator rejects this record.
    invalid["data"]["message"]["content"] = "not a list of content blocks"
    path.write_bytes(header + b"\n" + json.dumps(invalid).encode() + b"\n")
    actual = query_usage(tmp_path, as_of=AS_OF)
    assert actual.coverage.unreadable_logs == 1
    assert actual.total.requests == 0 and actual.total.total_tokens is None
