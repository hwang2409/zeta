"""Filesystem regressions for session rename, deletion, and store leases."""

from __future__ import annotations

import asyncio
import fcntl
import io
import os
import shutil
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from tests.support.owned import await_or_fail, hang_guard
from tests.support.processes import SPAWN_DEADLINE_SECONDS, readline_ready
from tests.support.serve_close import close_serve
from tests.support.server_client import open_serve_tcp, request, tcp_token
from tests.support.telemetry_deletion import (
    STATES,
    assert_observations,
    deletion_environment,
    seed_observation,
)
from zeta.cli.main import main
from zeta.core import session as session_module
from zeta.core.session import SessionError, SessionInUseError, SessionManager
from zeta.core.store import ConversationStore, TranscriptLoadError
from zeta.project_registry import ProjectRegistry
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    with_message_origin,
)
from zeta.server import ZetaServer
from zeta.transcript_search.index import TranscriptIndex


def closed_session(tmp_path):
    manager = SessionManager(tmp_path / "home")
    opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
    opened.store.close()
    return manager, opened.metadata.session_id


@pytest.mark.parametrize("location", ["root", "session", ".meta.lock", "meta.json"])
def test_rename_refuses_symlinks_without_external_writes(tmp_path, location):
    manager, sid = closed_session(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    directory = manager.sessions_dir / sid
    if location == "root":
        manager.sessions_dir.rename(outside / "sessions")
        manager.sessions_dir.symlink_to(outside / "sessions", target_is_directory=True)
    elif location == "session":
        directory.rename(outside / sid)
        directory.symlink_to(outside / sid, target_is_directory=True)
    else:
        (directory / location).unlink()
        # The review probe: opening .meta.lock must not create this target.
        (directory / location).symlink_to(outside / "must-not-create")
    before = {p.relative_to(outside): p.read_bytes() for p in outside.rglob("*") if p.is_file()}
    with pytest.raises(SessionError):
        manager.rename(sid, "changed")
    after = {p.relative_to(outside): p.read_bytes() for p in outside.rglob("*") if p.is_file()}
    assert after == before
    assert not (outside / "must-not-create").exists()


@pytest.mark.parametrize("name", [".meta.lock", "meta.json"])
@pytest.mark.parametrize("kind", ["fifo", "directory", "hardlink"])
def test_rename_refuses_aberrant_files(tmp_path, name, kind):
    manager, sid = closed_session(tmp_path)
    path = manager.sessions_dir / sid / name
    path.unlink()
    sentinel = tmp_path / "keep"
    sentinel.write_text("keep")
    if kind == "fifo":
        os.mkfifo(path)
    elif kind == "directory":
        path.mkdir()
    else:
        os.link(sentinel, path)
    with pytest.raises(SessionError):
        manager.rename(sid, "changed")
    assert sentinel.read_text() == "keep"


def project_sessions(home, cwd, count):
    project_id = ProjectRegistry(home / "projects").create_project("demo", "demo", str(cwd)).project_id
    sids = []
    for _ in range(count):
        opened = SessionManager(home).create(
            provider="codex", model="offline", cwd=cwd, project_id=project_id, auto_project=False,
        )
        opened.store.close()
        sids.append(opened.metadata.session_id)
    return project_id, sids


def locked_index(self, session_id):
    raise sqlite3.OperationalError("database is locked")


@pytest.mark.platform
@pytest.mark.parametrize("telemetry_state", STATES)
def test_delete_commits_at_directory_removal_when_index_cleanup_fails(
    tmp_path, monkeypatch, capsys, telemetry_state
):
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    manager = SessionManager(home)
    project_id, (sid, kept) = project_sessions(home, tmp_path, 2)
    monkeypatch.setattr(TranscriptIndex, "delete_session", locked_index)

    def unlink_fails(*_args, **_kwargs):
        raise OSError("registry unwritable")

    monkeypatch.setattr(ProjectRegistry, "remove_session_links", unlink_fails)
    original = seed_observation(home, sid)
    unrelated = seed_observation(home, kept)
    with deletion_environment(home, telemetry_state, monkeypatch):
        index_repair = manager.delete(sid)
    assert_observations(home, original, deleted=True)
    assert_observations(home, unrelated, deleted=False)
    assert not (manager.sessions_dir / sid).exists()
    assert index_repair is not None, "derived index failure must be reported"
    assert f"project {project_id} still links deleted session {sid}" in index_repair
    assert sid in index_repair and f"zeta project index {project_id} rebuild" in index_repair
    # A retry after the commit point removes nothing more and says why.
    with pytest.raises(SessionError, match="not found"):
        manager.delete(sid)
    assert (manager.sessions_dir / kept).exists()
    # The CLI reports success, then the repair warning.
    with deletion_environment(home, telemetry_state, monkeypatch):
        assert main(["session", "delete", kept, "--force"]) == 0
    assert_observations(home, unrelated, deleted=True)
    out, err = capsys.readouterr()
    assert f"deleted {kept}" in out
    assert "warning:" in err and "rebuild" in err
    assert not (manager.sessions_dir / kept).exists()


def test_delete_unlinks_project_session_so_index_rebuild_succeeds(
    tmp_path, monkeypatch, capsys
):
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    project_id, (sid, kept) = project_sessions(home, tmp_path, 2)
    registry = ProjectRegistry(home / "projects")
    assert main(["session", "delete", sid, "--force"]) == 0
    linked = {link["session_id"] for link in registry.list_session_links(project_id)}
    assert linked == {kept}, "delete must remove the deleted session's project link"
    capsys.readouterr()
    assert main(["project", "index", project_id, "rebuild"]) == 0, capsys.readouterr().err


def test_index_rebuild_skips_linked_session_whose_directory_is_gone(
    tmp_path, monkeypatch, capsys
):
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    project_id, (gone, _) = project_sessions(home, tmp_path, 2)
    # A stale link, as left by deletes made before delete removed links.
    shutil.rmtree(home / "sessions" / gone)
    assert main(["project", "index", project_id, "rebuild"]) == 0, capsys.readouterr().err


@pytest.mark.asyncio
@pytest.mark.parametrize("telemetry_state", STATES)
async def test_serve_delete_reports_index_repair_after_commit(tmp_path, monkeypatch, telemetry_state):
    home = tmp_path / "home"
    project_id, (sid,) = await asyncio.to_thread(project_sessions, home, tmp_path, 1)
    original = await asyncio.to_thread(seed_observation, home, sid)
    monkeypatch.setattr(TranscriptIndex, "delete_session", locked_index)
    server = ZetaServer(home=home, cwd=tmp_path, port=0, provider="codex")
    await asyncio.wait_for(server.start(), 10)
    reader, writer = await asyncio.wait_for(open_serve_tcp(server), 10)
    try:
        await request(reader, writer, 1, "hello", {"protocol_version": "1.1"})
        with deletion_environment(home, telemetry_state, monkeypatch):
            result = (await request(reader, writer, 2, "delete_session", {"session_id": sid}))[-1]["result"]
        await asyncio.to_thread(assert_observations, home, original, deleted=True)
        assert result["session_id"] == sid
        assert "rebuild" in result["index_repair"]
        assert not (home / "sessions" / sid).exists()
        registry = ProjectRegistry(home / "projects")
        assert await asyncio.to_thread(registry.list_session_links, project_id) == []
        retry = (await request(reader, writer, 3, "delete_session", {"session_id": sid}))[-1]
        assert "not found" in retry["error"]["message"]
    finally:
        await close_serve(server, writer)


def test_delete_refuses_every_open_store_until_last_close(tmp_path, monkeypatch):
    manager, sid = closed_session(tmp_path)
    monkeypatch.setenv("ZETA_HOME", str(manager.home))
    first = manager.open(sid).store
    second = ConversationStore(manager.sessions_dir, session_id=sid)
    try:
        with pytest.raises(SessionInUseError):
            manager.delete(sid)
        assert main(["session", "delete", sid, "--force"]) == 1
        first.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("still writable")]), MessageOrigin.USER))
        first.close()
        with pytest.raises(SessionInUseError):
            manager.delete(sid)
    finally:
        first.close()
        second.close()
    assert main(["session", "delete", sid, "--force"]) == 0
    assert not (manager.sessions_dir / sid).exists()
    with pytest.raises(ValueError, match="closed"):
        second.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("too late")]), MessageOrigin.USER))


def test_crashed_store_releases_lease(tmp_path):
    manager, sid = closed_session(tmp_path)
    script = """
import sys
from zeta.core.session import SessionManager
store = SessionManager(sys.argv[1]).open(sys.argv[2]).store
print('ready', flush=True)
sys.stdin.read()
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, str(manager.home), sid],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as process:
        try:
            assert process.stdout.readline() == "ready\n"
            with pytest.raises(SessionInUseError):
                manager.delete(sid)
            process.kill()
            process.wait(timeout=10)
            manager.delete(sid)
            assert not (manager.sessions_dir / sid).exists()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)


def test_rename_after_delete_never_recreates_directory(tmp_path, monkeypatch):
    manager, sid = closed_session(tmp_path)
    record_name = manager.record_name

    def delete_before_metadata_lock(metadata, *, name):
        manager.delete(sid)
        record_name(metadata, name=name)

    monkeypatch.setattr(manager, "record_name", delete_before_metadata_lock)
    with pytest.raises(SessionError):
        manager.rename(sid, "too late")
    assert not (manager.sessions_dir / sid).exists()


def test_delete_refuses_metadata_mutation_until_it_finishes(tmp_path, monkeypatch):
    manager, sid = closed_session(tmp_path)
    writing = Event()
    proceed = Event()
    write = manager._write_unlocked

    def pause_write(metadata, *, directory_fd):
        writing.set()
        assert proceed.wait(10)
        write(metadata, directory_fd=directory_fd)

    monkeypatch.setattr(manager, "_write_unlocked", pause_write)
    with ThreadPoolExecutor(max_workers=1) as pool:
        rename = pool.submit(manager.rename, sid, "saved")
        try:
            assert writing.wait(10)
            with pytest.raises(SessionInUseError):
                manager.delete(sid)
        finally:
            proceed.set()
        assert rename.result(timeout=10).name == "saved"
    manager.delete(sid)
    assert not (manager.sessions_dir / sid).exists()


def test_directory_deleted_before_lease_acquisition_stays_deleted(tmp_path, monkeypatch):
    manager, sid = closed_session(tmp_path)
    flock = fcntl.flock
    deleted = False

    def delete_before_shared_lease(fd, operation):
        nonlocal deleted
        if not deleted and operation == fcntl.LOCK_SH | fcntl.LOCK_NB:
            deleted = True
            with ThreadPoolExecutor(max_workers=1) as deleter:
                deleter.submit(manager.delete, sid).result(timeout=hang_guard(10))
        return flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", delete_before_shared_lease)
    with pytest.raises(SessionError):
        manager.rename(sid, "too late")
    assert not (manager.sessions_dir / sid).exists()


def test_resume_racing_delete_never_recreates_directory(tmp_path, monkeypatch):
    from zeta.core.session_publication import SessionPublicationInProgressError

    manager, sid = closed_session(tmp_path)

    def delete_before_store_open(*args, **kwargs):
        with pytest.raises(SessionPublicationInProgressError):
            manager.delete(sid)
        return ConversationStore(*args, **kwargs)

    monkeypatch.setattr(session_module, "ConversationStore", delete_before_store_open)
    with manager.open(sid).store, pytest.raises(SessionInUseError):
        manager.delete(sid)
    manager.delete(sid)
    with pytest.raises(SessionError):
        manager.open(sid)
    assert not (manager.sessions_dir / sid).exists()


def test_read_only_store_holds_lease_without_creating_files(tmp_path):
    manager, sid = closed_session(tmp_path)
    directory = manager.sessions_dir / sid
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    with manager.open(sid, _read_only=True).store, pytest.raises(SessionInUseError):
        manager.delete(sid)
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == before
    manager.delete(sid)


def test_failed_open_releases_lease(tmp_path):
    manager, sid = closed_session(tmp_path)
    (manager.sessions_dir / sid / "conversation.jsonl").write_bytes(b"bad\n")
    with pytest.raises(TranscriptLoadError):
        manager.open(sid)
    manager.delete(sid)
    assert not (manager.sessions_dir / sid).exists()


def test_discarded_store_releases_lease(tmp_path):
    import gc

    manager, sid = closed_session(tmp_path)
    opened = manager.open(sid)
    del opened
    gc.collect()
    manager.delete(sid)
    assert not (manager.sessions_dir / sid).exists()


@pytest.mark.parametrize("name", [".lock", "conversation.jsonl", "session_state.json", "agent_lifecycle.json"])
def test_store_open_refuses_symlinks_without_creating_external_targets(tmp_path, name):
    manager, sid = closed_session(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    path = manager.sessions_dir / sid / name
    path.unlink(missing_ok=True)
    path.symlink_to(outside / "must-not-create")
    with pytest.raises(SessionError):
        manager.open(sid)
    assert list(outside.iterdir()) == []
    # A failed open also releases its directory lease.
    path.unlink()
    manager.delete(sid)


def test_export_refuses_external_conversation_symlink(tmp_path):
    manager, sid = closed_session(tmp_path)
    sentinel = tmp_path / "external.jsonl"
    sentinel.write_bytes(b'{"secret":"outside"}\n')
    path = manager.sessions_dir / sid / "conversation.jsonl"
    path.unlink()
    path.symlink_to(sentinel)
    with pytest.raises(SessionError):
        manager.export(sid, io.StringIO())
    assert sentinel.read_bytes() == b'{"secret":"outside"}\n'


@pytest.mark.parametrize("operation", ["append", "repair", "state", "lifecycle", "agents"])
def test_store_uses_lifetime_descriptor_after_directory_swap(tmp_path, operation):
    manager, sid = closed_session(tmp_path)
    store = manager.open(sid).store
    original = store.session_dir
    pinned = manager.sessions_dir / "pinned"
    original.rename(pinned)
    outside = tmp_path / "outside"
    outside.mkdir()
    original.symlink_to(outside, target_is_directory=True)
    try:
        if operation == "append":
            store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("saved")]), MessageOrigin.USER))
            assert b"saved" in (pinned / "conversation.jsonl").read_bytes()
        elif operation == "repair":
            with (pinned / "conversation.jsonl").open("ab") as handle:
                handle.write(b'{"torn')
            with pytest.warns(RuntimeWarning, match="torn"):
                store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("saved")]), MessageOrigin.USER))
            assert b'"torn' not in (pinned / "conversation.jsonl").read_bytes()
        elif operation == "state":
            store.set_bash_cwd("/saved")
            assert b"/saved" in (pinned / "session_state.json").read_bytes()
        elif operation == "lifecycle":
            store._agent_lifecycle = {"state": "completed"}
            store._write_agent_lifecycle()
            store._load_session_state()
            assert store._agent_lifecycle == {"state": "completed"}
            assert (pinned / "agent_lifecycle.json").is_file()
        else:
            assert store.allocate_agent_index() == 1
            assert (pinned / "agents").is_dir()
        assert list(outside.iterdir()) == []
    finally:
        store.close()


def test_child_store_rejects_symlink_in_nested_sessions_root(tmp_path):
    manager, sid = closed_session(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (manager.sessions_dir / sid / "agents").symlink_to(outside, target_is_directory=True)
    with pytest.raises((SessionError, OSError)):
        ConversationStore(manager.sessions_dir / sid / "agents", session_id="1")
    with manager.open(sid).store as store, pytest.raises((SessionError, OSError)):
        store.allocate_agent_index()
    assert list(outside.iterdir()) == []


def test_session_root_rejects_untrusted_components_without_external_writes(tmp_path):
    from zeta.core.session_files import child_directory, session_root

    sessions = tmp_path / "sessions"
    sessions.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    session_fd = os.open(sessions, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for name in ("", ".", "..", str(tmp_path / "absolute"), "nested/name"):
            with pytest.raises(SessionError), child_directory(session_fd, name, create=True):
                pass
    finally:
        os.close(session_fd)
    (sessions / "link").symlink_to(outside, target_is_directory=True)
    link_parent_fd = os.open(sessions, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(OSError), child_directory(link_parent_fd, "link"):
            pass
    finally:
        os.close(link_parent_fd)
    with pytest.raises(SessionError), session_root(
        sessions / "nested" / ".." / "escaped", create=True
    ):
        pass
    assert list(outside.iterdir()) == []
    assert not (tmp_path / "absolute").exists()


def test_session_root_closes_child_when_parent_close_fails(tmp_path, monkeypatch):
    from zeta.core.session_files import session_root

    sessions = tmp_path / "sessions"
    (sessions / "one" / "two").mkdir(parents=True)
    opened: list[int] = []
    real_open = os.open
    real_close = os.close
    close_attempts = 0

    def record_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened.append(fd)
        return fd

    def fail_once(fd):
        nonlocal close_attempts
        close_attempts += 1
        if close_attempts == 1:
            raise OSError("injected close failure")
        real_close(fd)

    monkeypatch.setattr("zeta.core.session_files.os.open", record_open)
    monkeypatch.setattr("zeta.core.session_files.os.close", fail_once)
    with pytest.raises(OSError, match="injected close failure"), session_root(
        sessions / "one" / "two"
    ):
        pass
    monkeypatch.undo()
    for fd in opened:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_session_file_helper_rejects_path_components(tmp_path):
    from zeta.core.session_files import open_session_file

    manager, sid = closed_session(tmp_path)
    with manager.open(sid).store as store:
        for name in ("../escaped", str(tmp_path / "escaped"), "sub/file"):
            with pytest.raises(SessionError):
                open_session_file(store.directory_fd, name, os.O_WRONLY | os.O_CREAT)
    assert not (tmp_path / "escaped").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["rename-first", "delete-first"])
async def test_server_rename_and_cli_delete_serialize_across_processes(tmp_path, order):
    import asyncio
    import json

    manager, sid = await asyncio.to_thread(lambda: closed_session(tmp_path))
    script = """
import asyncio, sys
from zeta.server import ZetaServer
async def main(server):
    manager = server.controllers.attached().runtime.manager
    method = '_write_unlocked' if sys.argv[2] == 'rename-first' else 'record_name'
    original = getattr(manager, method)
    def paused(*args, **kwargs):
        print('barrier', flush=True)
        assert sys.stdin.readline().strip() == 'continue'
        return original(*args, **kwargs)
    setattr(manager, method, paused)
    await server.start()
    print(server.port, flush=True)
    await asyncio.Event().wait()
asyncio.run(main(ZetaServer(home=sys.argv[1], port=0, provider='codex')))
"""
    env = {**os.environ, "ZETA_HOME": str(manager.home)}
    server = await asyncio.create_subprocess_exec(
        sys.executable, "-u", "-c", script, str(manager.home), order,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE, env=env,
    )
    writer = None
    try:
        port_line = await readline_ready(server.stdout, what="serve port")
        assert port_line, (await server.stderr.read()).decode()
        port = int(port_line)
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        async def request(request_id, method, params):
            writer.write((json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}) + "\n").encode())
            await writer.drain()
        await request(1, "hello", {"protocol_version": "1.1", "token": tcp_token(manager.home, port)})
        assert "result" in json.loads(await asyncio.wait_for(reader.readline(), 10))
        await request(2, "rename_session", {"session_id": sid, "name": "saved"})
        assert await asyncio.wait_for(server.stdout.readline(), 10) == b"barrier\n"

        async def delete_cli():
            cli = await asyncio.create_subprocess_exec(
                sys.executable, "-c", "from zeta.cli.main import main; raise SystemExit(main())", "session", "delete", sid, "--force",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env,
            )
            stdout, stderr = await asyncio.wait_for(cli.communicate(), SPAWN_DEADLINE_SECONDS)
            return cli.returncode, stdout + stderr

        code, output = await delete_cli()
        if order == "rename-first":
            assert code == 1, output
            assert b"in use" in output
        else:
            assert code == 0, output
        server.stdin.write(b"continue\n")
        await server.stdin.drain()
        response = json.loads(await asyncio.wait_for(reader.readline(), 10))
        if order == "rename-first":
            assert response["result"]["session"]["name"] == "saved"
            code, output = await delete_cli()
            assert code == 0, output
        else:
            assert "error" in response
        assert not (manager.sessions_dir / sid).exists()
    finally:
        if writer is not None:
            writer.close()
            await writer.wait_closed()
        if server.returncode is None:
            server.kill()
        await asyncio.wait_for(server.communicate(), 10)


def test_storage_operations_never_pass_full_session_paths_to_os(tmp_path, monkeypatch):
    import io
    from functools import wraps

    manager = SessionManager(tmp_path / "home")
    root = str(manager.sessions_dir)

    def checked(function):
        @wraps(function)
        def call(*args, **kwargs):
            for argument in args[:2]:
                if isinstance(argument, (str, bytes, os.PathLike)):
                    value = os.fsdecode(argument)
                    assert value != root and not value.startswith(root + "/"), (function.__name__, value)
            return function(*args, **kwargs)
        return call

    with monkeypatch.context() as patch:
        for name in ("open", "replace", "rename", "unlink", "stat", "lstat", "mkdir", "rmdir", "scandir", "listdir"):
            patch.setattr(os, name, checked(getattr(os, name)))
        patch.setattr(io, "open", checked(io.open))
        opened = manager.create(provider="codex", model="offline", cwd=tmp_path)
        sid = opened.metadata.session_id
        store = opened.store
        store.append_message(with_message_origin(Message(MessageRole.USER, [TextContent("saved")]), MessageOrigin.USER))
        store.set_bash_cwd(str(tmp_path))
        store.allocate_agent_index()
        store._agent_lifecycle = {"state": "completed"}
        store._write_agent_lifecycle()
        store._load_session_state()
        assert manager.rename(sid, "renamed").name == "renamed"
        exported = io.StringIO()
        manager.export(sid, exported)
        assert "saved" in exported.getvalue()
        assert [item.session_id for item in manager.list_sessions()] == [sid]
        store.close()
        manager.delete(sid)
    assert not (manager.sessions_dir / sid).exists()


def test_json_path_reader_rejects_symlink(tmp_path):
    from zeta.core.checkpoints import ConversationIntegrityError, load_session_json

    manager, sid = closed_session(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text('{"secret": "outside"}')
    path = manager.sessions_dir / sid / "agent_lifecycle.json"
    path.symlink_to(outside)
    with pytest.raises(ConversationIntegrityError):
        load_session_json(path)
    assert outside.read_text() == '{"secret": "outside"}'


def test_read_retries_file_replaced_between_open_and_fstat(tmp_path, monkeypatch):
    from zeta.core import session_files

    directory = tmp_path / "session"
    directory.mkdir()
    target = directory / "state.json"
    target.write_bytes(b"old")
    replacement = directory / "replacement"
    replacement.write_bytes(b"new")
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    real_fstat = session_files.os.fstat
    replaced = False

    def replace_before_fstat(fd):
        nonlocal replaced
        if not replaced and fd != directory_fd:
            replaced = True
            replacement.replace(target)
        return real_fstat(fd)

    monkeypatch.setattr(session_files.os, "fstat", replace_before_fstat)
    try:
        assert session_files.read_session_file(directory_fd, target.name) == b"new"
    finally:
        os.close(directory_fd)


def test_read_rejects_hardlinked_session_file(tmp_path):
    from zeta.core.session_files import read_session_file

    directory = tmp_path / "session"
    directory.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"secret")
    os.link(outside, directory / "state.json")
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(SessionError) as failure:
            read_session_file(directory_fd, "state.json")
        assert str(failure.value) == (
            "session file state.json has link count 2: another hard link to this file exists. "
            "Remove that copy, never the session's own file."
        )
    finally:
        os.close(directory_fd)


def test_safe_open_rejects_hardlink_before_truncation(tmp_path):
    from zeta.core.session_files import open_session_file

    manager, sid = closed_session(tmp_path)
    outside = tmp_path / "keep"
    outside.write_text("keep")
    with manager.open(sid).store as store:
        os.link(outside, store.session_dir / "hardlink")
        with pytest.raises(SessionError):
            open_session_file(store.directory_fd, "hardlink", os.O_WRONLY | os.O_TRUNC)
    assert outside.read_text() == "keep"


@pytest.mark.parametrize("replacement", ["directory-swap", "temporary-symlink"])
async def test_background_shutdown_stays_in_pinned_directory(tmp_path, replacement):
    from zeta.server.runtime import ServerRuntime

    runtime = ServerRuntime(tmp_path / "home", cwd=tmp_path, provider="codex")
    await runtime.create_session()
    store = runtime.opened.store
    tasks = runtime.loop.tool_registry.background_tasks
    directory = store.session_dir
    outside = tmp_path / "outside"
    outside.mkdir()
    pinned = tmp_path / "pinned"
    if replacement == "directory-swap":
        directory.rename(pinned)
        directory.symlink_to(outside, target_is_directory=True)
    else:
        pinned = directory
        (directory / "background_tasks.tmp").symlink_to(outside / "must-not-create")
    try:
        task_id, _ = await tasks.start("printf contained", tmp_path, log_path=directory / "macro.log")
        await tasks.wait(task_id)
    finally:
        await runtime.close()
    assert list(outside.iterdir()) == []
    assert (pinned / "macro.log").read_text() == "contained"
    from zeta.core.checkpoints import load_session_json

    rows = load_session_json((pinned / "background_tasks.json").read_bytes())
    assert rows[0]["task_id"] == task_id
    assert rows[0]["running"] is False
    assert type(rows[0]["started_at"]) is float
    assert type(rows[0]["ended_at"]) is float
    assert rows[0]["ended_at"] >= rows[0]["started_at"]
    assert tasks._directory_fd is None


async def test_session_lifecycle_has_no_absolute_session_file_operations(tmp_path, monkeypatch):
    """Audit the real runtime, including tool and TUI persistence boundaries."""
    from pathlib import Path

    from zeta.protocol.types import StreamEventType, ToolCall
    from zeta.runtime.loop.persistence import DraftPersistence
    from zeta.server.runtime import ServerRuntime
    from zeta.tools._shared.shell import run_shell_macro
    from zeta.tui.composer import build_user_message

    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    sessions = home / "sessions"
    events = []
    recording = True
    # session_root pins the trusted home, then opens "sessions" relative to it.
    # No absolute open of a session child belongs in this allowlist.
    root_pinning_opens = {(str(home), os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)}
    path_arguments = {
        "open": (0,), "os.rename": (0, 1), "os.remove": (0,), "os.mkdir": (0,),
        "os.rmdir": (0,), "os.scandir": (0,), "os.listdir": (0,),
        "os.stat": (0,), "os.lstat": (0,),
    }

    def audit(event, args):
        if recording and event in path_arguments:
            events.append((event, args))

    # CPython emits no stat/lstat audit events. Wrap their Python entry points
    # as well, covering Path.stat/lstat/exists/is_file and descriptor-safe calls.
    def checked_stat(function):
        def call(path, *args, **kwargs):
            audit("os." + function.__name__, (path,))
            return function(path, *args, **kwargs)
        return call

    for name in ("stat", "lstat"):
        monkeypatch.setattr(os, name, checked_stat(getattr(os, name)))

    def violations():
        found = []
        for event, args in events:
            if event == "open" and (args[0], args[2]) in root_pinning_opens:
                continue
            for index in path_arguments[event]:
                path = args[index]
                if isinstance(path, (str, bytes, os.PathLike)):
                    path = Path(os.fsdecode(path))
                    if path.is_absolute() and path.is_relative_to(sessions):
                        found.append((event, path))
        return found

    sys.addaudithook(audit)
    runtime = None
    try:
        runtime = ServerRuntime(home, cwd=tmp_path, provider="codex")
        await runtime.create_session()
        store = runtime.opened.store
        sid = store.session_id
        turn = [event async for event in runtime.loop.run_turn("hello", origin=MessageOrigin.USER)]
        assert any(event.type == StreamEventType.MESSAGE_UPDATE for event in turn)
        tasks = runtime.loop.tool_registry.background_tasks
        task_id, _ = await tasks.start("printf background", tmp_path, log_path=store.session_dir / "background.log")
        await await_or_fail(tasks.wait(task_id), what="background task finished")
        runtime.policy.always_allow = ("bash(printf foreground)",)
        result = await run_shell_macro(
            runtime.loop.tool_registry,
            ToolCall("macro-audit", "bash", {"command": "printf foreground"}),
            store.session_dir / "foreground.log",
            stream_sink=lambda event: None,
            lifecycle_sink=lambda kind: None,
        )
        assert not result.is_error
        draft = DraftPersistence(
            store.session_dir / "draft",
            directory_fd=store.directory_fd,
            storage_lease=store._storage_lease,
        )
        draft.schedule("draft text")
        await draft.flush_pending()
        assert draft.load() == "draft text"
        draft.clear()
        message = build_user_message("log", tmp_path, (store.session_dir / "background.log",), session_store=store)
        assert "background" in message.content[1].text
        renamed = await asyncio.to_thread(runtime.manager.rename, sid, "renamed")
        assert renamed.name == "renamed"
        store.append_checkpoint("audit")
        await runtime.close()
        await runtime.resume_session(sid)
        assert runtime.loop.tool_registry.background_tasks.records[0].task_id == task_id
        await runtime.close()
        await runtime.manager.delete_async(sid)
    finally:
        if runtime is not None:
            await runtime.close()
        recording = False
    assert {"open", "os.rename", "os.remove", "os.mkdir"} <= {event for event, _ in events}
    assert any(event == "open" and (args[0], args[2]) in root_pinning_opens for event, args in events)
    assert not violations()

    # Each negative control uses the same listener and predicate as the runtime.
    # Prepare the fixture while recording is off, then isolate each operation.
    probe = sessions / "audit-probe"
    probe.mkdir()
    try:
        # Path.lstat() raises os.stat on Linux and os.lstat on macOS. Which
        # name CPython uses is a platform detail; the contract under test is
        # that the listener catches the operation at all, so accept either.
        for accepted, operation in (
            (("os.scandir",), lambda: os.scandir(probe).close()),
            (("os.listdir",), lambda: os.listdir(probe)),
            (("os.stat",), probe.stat),
            (("os.stat", "os.lstat"), probe.lstat),
            (("os.lstat",), lambda: os.lstat(probe)),
            (("os.rmdir",), probe.rmdir),
        ):
            events.clear()
            recording = True
            operation()
            recording = False
            found = violations()
            assert any((event, probe) in found for event in accepted), (
                f"expected one of {accepted} for {probe}, saw {sorted(found)}"
            )
    finally:
        recording = False


async def test_background_descriptor_keeps_lease_until_registry_close(tmp_path):
    from zeta.tools._shared.process import BackgroundTaskRegistry

    manager = SessionManager(tmp_path / "home")
    opened = await asyncio.to_thread(lambda: manager.create(provider="codex", model="offline", cwd=tmp_path))
    store = opened.store
    tasks = BackgroundTaskRegistry(session_dir=store.session_dir, directory_fd=store.directory_fd)
    store.close()
    try:
        with pytest.raises(SessionInUseError):
            await manager.delete_async(store.session_id)
    finally:
        await tasks.close()
    await manager.delete_async(store.session_id)


def test_composer_persistence_survives_directory_swap(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from tests.support.fake_backend import FakeBackend
    from zeta.runtime.loop import AgentLoop
    from zeta.runtime.loop.persistence import DraftPersistence
    from zeta.skills import SkillCatalog
    from zeta.tui import _attachments
    from zeta.tui.app import TUIApp

    png = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c6360f8cf00000004000101a2e0c4b00000000049454e44ae426082"
    )
    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    pinned = tmp_path / "pinned"
    store.session_dir.rename(pinned)
    store.session_dir.symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(_attachments.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(_attachments.shutil, "which", lambda _: "pngpaste")
    real_subprocess_run = subprocess.run

    def clipboard(command, **kwargs):
        if command[0] != "pngpaste":
            return real_subprocess_run(command, **kwargs)
        Path(command[1]).write_bytes(png)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(_attachments.subprocess, "run", clipboard)
    try:
        draft = DraftPersistence(
            store.session_dir / "draft",
            directory_fd=store.directory_fd,
            storage_lease=store._storage_lease,
        )
        draft.schedule("saved")
        draft.flush()
        assert draft.load() == "saved"
        assert (pinned / "draft").is_file()
        draft.clear()
        assert not (pinned / "draft").exists()
        path = _attachments.paste_image(store.session_dir, directory_fd=store.directory_fd)
        assert (pinned / path.name).read_bytes() == png
        message = _attachments.build_user_message("image", tmp_path, (path,), session_store=store)
        assert message.content[1].mime_type == "image/png"
        async def delete_staged_attachment() -> None:
            app = TUIApp(
                AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty()),
                provider="codex",
                model="offline",
            )
            app._delete_staged_attachment(path)
            await app._paste_runtime.reset()
            await app.loop.close()

        asyncio.run(delete_staged_attachment())
        assert not (pinned / path.name).exists()
        assert list(outside.iterdir()) == []
    finally:
        store.close()


def test_child_transcript_reads_use_parent_descriptor(tmp_path):
    from zeta.tui.cards.agent_sync import AgentTranscriptSource

    store = ConversationStore(tmp_path / "sessions", cwd=tmp_path)
    store.allocate_agent_index()
    child = ConversationStore(store.session_dir / "agents", session_id="1", cwd=tmp_path)
    child.append_message(Message(MessageRole.ASSISTANT, [TextContent("pinned child")]))
    child.close()
    pinned = tmp_path / "pinned"
    outside = tmp_path / "outside"
    outside.mkdir()
    store.session_dir.rename(pinned)
    store.session_dir.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises((OSError, SessionError, ValueError)):
            AgentTranscriptSource(child.session_dir).refresh(recursive=True)
        assert list(outside.iterdir()) == []
    finally:
        store.close()


@pytest.mark.platform
@pytest.mark.parametrize("telemetry_state", STATES)
def test_failed_create_deletes_claimed_session(tmp_path, monkeypatch, telemetry_state):
    manager = SessionManager(tmp_path)
    claimed = []

    def fail_publication(opened):
        claimed.append(opened.metadata.session_id)
        assert (manager.sessions_dir / claimed[-1]).is_dir()
        raise OSError("create publication failed")

    with (
        deletion_environment(tmp_path, telemetry_state, monkeypatch),
        pytest.raises(OSError, match="^create publication failed$"),
    ):
        manager.create(
            provider="codex", model="offline", cwd=tmp_path,
            auto_project=False, _before_reference_publication=fail_publication,
        )
    assert len(claimed) == 1
    assert not (manager.sessions_dir / claimed[0]).exists()


@pytest.mark.platform
@pytest.mark.parametrize("failure", ["matching", "partial-matching", "partial-absent", "absent"])
def test_removal_failure_follows_exact_owner_not_delete_result(tmp_path, monkeypatch, failure):
    from zeta.session_incarnation import SIDECAR

    manager, sid = closed_session(tmp_path)
    original = seed_observation(manager.home, sid)
    root = manager.sessions_dir / sid
    sibling = root / "fixture-child"
    sibling.write_text("payload")
    remove = shutil.rmtree

    def interrupted(path, *args, **kwargs):
        if path != sid:
            return remove(path, *args, **kwargs)
        if failure.startswith("partial"):
            sibling.unlink()
            if failure == "partial-absent":
                (root / SIDECAR).unlink()
        if failure == "absent":
            remove(path, *args, **kwargs)
        raise OSError("injected remove failure")

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", interrupted)
        with pytest.raises(SessionError, match=f"session {sid} could not be deleted: injected remove failure"):
            manager.delete(sid)
    assert root.exists() == (failure != "absent")
    assert_observations(manager.home, original, deleted=failure.endswith("absent"))
