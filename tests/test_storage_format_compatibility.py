from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
import selectors
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from scripts.storage_format_compatibility import (
    _assert_mutation_delta,
    _digest_tree,
    _run_roundtrips,
)
from zeta.project_errors import ProjectRegistryBusyError
from zeta.project_inbox import ProjectInbox
from zeta.project_registry import ProjectRegistry
from zeta.remote_sync import LocalTransport, RemoteSyncError
from zeta.remote_sync.project_publish import project_digest
from zeta.remote_sync.ssh import SshTransport
from zeta.storage_format import (
    FEATURE_EPOCHS,
    WRITER_EPOCH,
    StorageFeature,
    StorageFormatError,
    advance,
)

_SPEC = importlib.util.spec_from_file_location(
    "storage_format_compatibility", Path("scripts/storage_format_compatibility.py")
)
assert _SPEC and _SPEC.loader
_COMPAT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_COMPAT)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(("git", *args), cwd=repo, text=True).strip()


def _commit(repo: Path, filename: str, content: str, message: str) -> str:
    (repo / filename).parent.mkdir(parents=True, exist_ok=True)
    (repo / filename).write_text(content)
    subprocess.run(("git", "add", filename), cwd=repo, check=True)
    subprocess.run(("git", "commit", "-m", message), cwd=repo, check=True, capture_output=True)
    return _git(repo, "rev-parse", "HEAD")


def _history(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "master")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "test")
    root = _commit(repo, "README", "root\n", "root")
    qualifying = _commit(repo, "src/zeta/storage_format.py", "format\n", "qualifying")
    _git(repo, "checkout", "-q", "-b", "side", root)
    _commit(repo, "docs/side", "side\n", "non-qualifying side")
    _git(repo, "checkout", "-q", "master")
    _commit(repo, "docs/main", "main\n", "non-qualifying main")
    _git(repo, "merge", "--no-ff", "side", "-m", "non-qualifying merge", "--no-edit")
    non_qualifying_merge = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "qualifying-merge", "HEAD^1")
    _commit(repo, "src/zeta/storage_format.py", "format2\n", "qualifying side")
    _git(repo, "checkout", "-q", "master")
    _git(repo, "merge", "--no-ff", "qualifying-merge", "-m", "qualifying merge")
    _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "review")
    return repo, qualifying, non_qualifying_merge


def test_qualifying_handles_root_and_merge_parent_diff(tmp_path: Path, monkeypatch) -> None:
    repo, qualifying, non_qualifying_merge = _history(tmp_path)
    monkeypatch.chdir(repo)
    assert _COMPAT.qualifying(qualifying)
    assert not _COMPAT.qualifying(non_qualifying_merge)
    assert _COMPAT.qualifying(_git(repo, "rev-parse", "HEAD"))
    assert not _COMPAT.qualifying(_git(repo, "rev-parse", f"{qualifying}^"))


def test_select_predecessor_checks_adjacent_merges_for_pull_and_push(tmp_path: Path, monkeypatch) -> None:
    repo, qualifying, non_qualifying_merge = _history(tmp_path)
    monkeypatch.chdir(repo)
    head = _git(repo, "rev-parse", "HEAD")
    selected_pull, _ = _COMPAT.select_predecessor(
        event="pull_request", head=head, base=head
    )
    selected_push, _ = _COMPAT.select_predecessor(
        event="push", head=head, base=head
    )
    assert selected_pull == head
    assert selected_push == qualifying
    assert selected_pull != non_qualifying_merge
    assert qualifying != selected_pull


def test_selected_writer_round_trips_and_reopens_candidate_data() -> None:
    _run_roundtrips(Path(__file__).parents[1], WRITER_EPOCH)


def test_main_runs_selected_predecessor_roundtrip_phases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    predecessor = "a" * 40
    phases: list[tuple[bool, int]] = []

    def fake_git(*args: str) -> str:
        if args[0] == "archive":
            Path(args[-1]).touch()
        return predecessor

    def fake_run(command: tuple[str, ...], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if command[0] == "uv":
            return subprocess.CompletedProcess(command, 0, stdout="{}", stderr="")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    # test-contract: seam isolate the command entry from git and package installation
    monkeypatch.setattr(_COMPAT, "_git", fake_git)
    # test-contract: seam force the selected predecessor at the command boundary
    monkeypatch.setattr(_COMPAT, "select_predecessor", lambda **kwargs: (predecessor, [predecessor]))
    # test-contract: seam exercise the bootstrap predecessor command path
    monkeypatch.setattr(_COMPAT, "has_probe", lambda commit: False)
    # test-contract: seam give the stub predecessor its public writer epoch
    monkeypatch.setattr(_COMPAT, "_writer_epoch", lambda source: WRITER_EPOCH)
    # test-contract: seam replace bounded child processes while testing command wiring
    monkeypatch.setattr(_COMPAT, "_run_phase", fake_run)
    # test-contract: seam provide the selected predecessor lock artifact
    monkeypatch.setattr(
        _COMPAT,
        "_copy_predecessor_lock",
        lambda commit, destination: destination.write_text("stub-lock\n"),
    )
    # test-contract: seam observe whether the command reaches the round-trip gate
    monkeypatch.setattr(
        _COMPAT,
        "_run_roundtrips",
        lambda source, epoch: phases.append((source.is_dir(), epoch)),
    )
    monkeypatch.setattr(sys, "argv", ["storage_format_compatibility.py", "--output-dir", str(tmp_path)])

    assert _COMPAT.main() == 0
    assert phases == [(True, WRITER_EPOCH)]


def test_subprocess_timeout_names_the_failed_phase(monkeypatch: pytest.MonkeyPatch) -> None:
    def timeout(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(("uv", "run"), 180)

    monkeypatch.setattr(subprocess, "run", timeout)

    with pytest.raises(RuntimeError, match="candidate writer timed out after 7 seconds"):
        _COMPAT._run_phase(("uv", "run"), phase="candidate writer", timeout=7)


def test_mutation_delta_rejects_non_declared_path(tmp_path: Path) -> None:
    (tmp_path / "owned.json").write_text("before")
    before = _digest_tree(tmp_path)
    (tmp_path / "owned.json").write_text("after")
    (tmp_path / "undeclared.json").write_text("changed")
    after = _digest_tree(tmp_path)
    with pytest.raises(RuntimeError, match="undeclared paths"):
        _assert_mutation_delta(before, after, ("owned.json",))


def test_digest_changes_when_higher_epoch_home_is_mutated(tmp_path: Path) -> None:
    path = tmp_path / "storage-format.json"
    path.write_text('{"writer_epoch":4}\n')
    before = _digest_tree(tmp_path)
    path.write_text('{"writer_epoch":3}\n')
    assert _digest_tree(tmp_path)["storage-format.json"] != before["storage-format.json"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == _digest_tree(tmp_path)["storage-format.json"]


# p06-4: the archived release is the exact p06 base source, run in its own
# environment from its own uv.lock; this interpreter is the candidate release.
P06_BASE_SHA = "33dd4857b59332c8ea7e023aa4af7adc4835303d"
_OLD_WRITER = Path(__file__).parent / "compatibility" / "project_lock_old_writer.py"
_OLD_ID = "3" * 32
_NEW_ID = "4" * 32
_POST_CUTOVER_ID = "5" * 32


@pytest.fixture(scope="module")
def archived_base(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("p06-base")
    source = root / "source"
    source.mkdir()
    _COMPAT._git("archive", "--format=tar", P06_BASE_SHA, "-o", str(root / "base.tar"))
    _COMPAT._run_phase(
        ("tar", "xf", str(root / "base.tar"), "-C", str(source)),
        phase="p06 base extraction",
        check=True,
    )
    print(
        f"p06 base {P06_BASE_SHA} uv.lock {_blob(source / 'uv.lock')}; "
        f"candidate {_COMPAT._git('rev-parse', 'HEAD')} uv.lock {_blob(Path('uv.lock'))}"
    )
    return source


def _blob(path: Path) -> str:
    return _COMPAT._git("hash-object", str(path))


def _start_old(source: Path, home: Path, *args: str) -> subprocess.Popen[str]:
    environment = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    # Like the 0c harness: a private uv cache keeps installs out of the watched home.
    cache = source.parent / "uv-cache"
    return subprocess.Popen(
        ("uv", "run", "--frozen", "python", str(_OLD_WRITER), "--home", str(home), *args),
        cwd=source,
        env={**environment, "PYTHONPATH": str(source / "src"), "UV_CACHE_DIR": str(cache)},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )


def _finish_old(process: subprocess.Popen[str], source: Path) -> dict[str, object]:
    stdout, _ = process.communicate("release\n", timeout=180)
    assert process.returncode == 0, stdout
    result = json.loads(stdout.strip().splitlines()[-1])
    assert Path(result["zeta_file"]).is_relative_to(source), "old writer imported the candidate"
    return result


def _old_send(source: Path, home: Path, ids: dict[str, object], *, gate: bool) -> subprocess.Popen[str]:
    return _start_old(
        source, home, "--operation", "send", "--sender", str(ids["sender"]),
        "--target", str(ids["target"]), "--message-id", _OLD_ID, *(("--gate",) if gate else ()),
    )


def _wait_held(process: subprocess.Popen[str]) -> None:
    assert process.stdout is not None
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        ready = selector.select(180)
    line = process.stdout.readline() if ready else ""
    assert line == "held\n", f"old writer did not report the held root lock: {line!r} {process.poll()!r}"


def _kill(process: subprocess.Popen[str]) -> None:
    if process.poll() is None:
        process.kill()
    process.wait(timeout=30)
    for stream in (process.stdin, process.stdout):
        if stream is not None and not stream.closed:
            try:
                stream.close()
            except BrokenPipeError:
                pass


def _below_epoch_home(source: Path, home: Path) -> dict[str, object]:
    home.mkdir(mode=0o700)
    ids = _finish_old(_start_old(source, home, "--operation", "setup"), source)
    assert ids["outcome"] == "done", ids
    old_epoch = _COMPAT._writer_epoch(source)
    assert (
        _manifest_epoch(home)
        == old_epoch
        < FEATURE_EPOCHS[StorageFeature.PROJECT_LOCKS]
        <= WRITER_EPOCH
    )
    return ids


def _manifest_epoch(home: Path) -> int:
    return json.loads((home / "storage-format.json").read_text())["writer_epoch"]


def _outcome(operation: Callable[[], object]) -> str:
    try:
        operation()
    except ProjectRegistryBusyError:
        return "busy"
    except RemoteSyncError as exc:
        return f"refused: {exc}"
    return "done"


def _send(inbox: ProjectInbox, ids: dict[str, object], message_id: str) -> None:
    inbox.send(
        from_project=str(ids["sender"]),
        from_session="b" * 32,
        to_project=str(ids["target"]),
        kind="question",
        title="new-writer",
        body="new-writer-body",
        message_id=message_id,
    )


def _inbox_ids(inbox: ProjectInbox, project_id: str) -> set[str]:
    return {message["id"] for message in inbox.snapshot(project_id)["new"]}


def test_p06_4_archived_old_writer_excludes_new_writer_below_epoch(
    archived_base: Path, tmp_path: Path
) -> None:
    # Guard for p06's below-epoch legacy adapter: base has two legacy root-lock writers.
    home = tmp_path / "home"
    ids = _below_epoch_home(archived_base, home)
    target = str(ids["target"])
    old = _old_send(archived_base, home, ids, gate=True)
    registry = None
    try:
        _wait_held(old)
        with (
            (home / "projects" / ".lock").open("rb") as root_lock,
            pytest.raises(BlockingIOError),
        ):
            fcntl.flock(root_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        registry = ProjectRegistry(home / "projects")
        inbox = ProjectInbox(registry, sessions_root=home / "sessions")
        outcomes = [
            _outcome(lambda: _send(inbox, ids, _NEW_ID)),
            _outcome(lambda: registry.update_memory(target, {"brief.md": "new\n"})),
        ]
        assert outcomes == ["busy", "busy"], (
            "new writer mutated while the archived writer held the legacy root lock"
        )

        assert _finish_old(old, archived_base)["outcome"] == "done"
        _send(inbox, ids, _NEW_ID)
        registry.update_memory(target, {"brief.md": "new\n"})
        assert {_OLD_ID, _NEW_ID} <= _inbox_ids(inbox, target)
        assert dict(registry.load_memory(target))["brief.md"] == "new\n"
    finally:
        _kill(old)
        if registry is not None:
            registry._release_storage_lease()


def test_p06_4_public_cutover_excludes_archived_writer(
    archived_base: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    ids = _below_epoch_home(archived_base, home)
    target = str(ids["target"])
    old_epoch = _manifest_epoch(home)
    old = _old_send(archived_base, home, ids, gate=True)
    try:
        _wait_held(old)
        with pytest.raises(StorageFormatError, match="active writers"):
            advance(home, expected_epoch=old_epoch)
        assert _manifest_epoch(home) == old_epoch
        assert _finish_old(old, archived_base)["outcome"] == "done"
    finally:
        _kill(old)

    advance(home, expected_epoch=old_epoch)
    assert _manifest_epoch(home) == WRITER_EPOCH
    before = _COMPAT._digest_tree(home)
    refused = _finish_old(_old_send(archived_base, home, ids, gate=False), archived_base)
    assert (refused["outcome"], refused.get("error_type")) == ("refused", "StorageFormatError"), refused
    assert "is newer than writer capability" in str(refused["error"])
    assert _COMPAT._digest_tree(home) == before, "refused old writer changed the cut-over home"

    project = home / "projects" / target
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "ssh").write_text('#!/bin/sh\n[ "$1" = -- ] && shift\nshift\nexec /bin/sh -c "$1"\n')
    (bin_dir / "ssh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    transports = {
        "local": LocalTransport(home),
        "ssh": SshTransport("fake", str(home), name="cloud"),
    }

    def publish(name: str) -> None:
        snapshot = tmp_path / name / target
        shutil.copytree(project, snapshot)
        (snapshot / "sync").mkdir(exist_ok=True)
        (snapshot / "sync" / f"{name}.json").write_text("{}\n")
        transports[name].publish_project(target, snapshot, expected_digest=project_digest(project))

    registry = ProjectRegistry(home / "projects")
    try:
        # At the feature epoch, domain and generated publication no longer take the legacy root lock.
        with (home / "projects" / ".lock").open("rb") as root_lock:
            fcntl.flock(root_lock, fcntl.LOCK_EX)
            outcomes = {
                "memory": _outcome(lambda: registry.update_memory(target, {"brief.md": "post-cutover\n"})),
                "local": _outcome(lambda: publish("local")),
                "ssh": _outcome(lambda: publish("ssh")),
            }
        assert outcomes == dict.fromkeys(outcomes, "done"), (
            "cut-over writer still serialized on the legacy root lock"
        )
        inbox = ProjectInbox(registry, sessions_root=home / "sessions")
        _send(inbox, ids, _POST_CUTOVER_ID)
        assert _POST_CUTOVER_ID in _inbox_ids(inbox, target)
        assert dict(registry.load_memory(target))["brief.md"] == "post-cutover\n"
        for name in transports:
            assert (project / "sync" / f"{name}.json").read_text() == "{}\n"
    finally:
        registry._release_storage_lease()
    assert _manifest_epoch(home) == WRITER_EPOCH


@pytest.mark.platform
def test_epoch_21_mcp_memory_exclusion_round_trips_and_epoch_20_writer_refuses(
    tmp_path: Path,
) -> None:
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import (
        Message,
        MessageRole,
        TextContent,
        ToolResult,
    )
    from zeta.storage_format import open_writer

    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    advance(home, expected_epoch=0, target_epoch=20)
    assert _manifest_epoch(home) == 20

    png_b64 = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNg+M8AAAAEAAEBouDEsAAAAABJRU5ErkJggg=="
    )
    meta = {"io.github.hwang2409.zeta/memory": "exclude"}
    old_unmarked = Message(
        MessageRole.TOOL_RESULT,
        [TextContent("legacy unmarked")],
        tool_result=ToolResult(
            "call-old",
            "legacy unmarked",
            content_blocks=[
                {
                    "type": "text",
                    "text": "legacy unmarked",
                    "truncated": False,
                    "full_size": 15,
                }
            ],
        ),
    )
    # The repository fixture otherwise holds its own lease across the advance.
    with (
        open_writer(home) as lease,
        ConversationStore(
            home / "sessions", session_id="compat-e21", _storage_lease=lease
        ) as store_20,
    ):
        store_20.append_message(old_unmarked)

    # Advance home from epoch 20 to epoch 21: epoch-21 writer reads old unmarked rows
    # and round-trips marked text/image/resource blocks across close/reopen.
    advance(home, expected_epoch=20, target_epoch=21)
    assert _manifest_epoch(home) == 21
    assert WRITER_EPOCH >= 21

    marked_blocks = [
        {
            "type": "text",
            "text": "marked-compat-text",
            "truncated": False,
            "full_size": 18,
            "_meta": dict(meta),
        },
        {
            "type": "image",
            "data": png_b64,
            "mimeType": "image/png",
            "caption": "marked-compat-img",
            "_meta": dict(meta),
        },
        {
            "type": "resource",
            "resource": {"uri": "file:///compat/res.txt", "text": "marked-compat-res"},
            "_meta": dict(meta),
        },
    ]
    with (
        open_writer(home) as lease,
        ConversationStore(
            home / "sessions", session_id="compat-e21", _storage_lease=lease
        ) as store_21,
    ):
        loaded = [
            Message.from_dict(store_21.entry(ref).data["message"])
            for ref in store_21.branch_refs()
        ]
        assert len(loaded) == 1
        assert loaded[0].tool_result is not None
        assert loaded[0].tool_result.content == "legacy unmarked"
        assert loaded[0].tool_result.content_blocks is not None
        assert "_meta" not in loaded[0].tool_result.content_blocks[0]

        store_21.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [TextContent("marked-compat-text")],
                tool_result=ToolResult(
                    "call-marked",
                    "marked-compat-text",
                    content_blocks=marked_blocks,
                ),
            )
        )

    with (
        open_writer(home) as lease,
        ConversationStore(
            home / "sessions", session_id="compat-e21", _storage_lease=lease
        ) as reopened,
    ):
        messages = [
            Message.from_dict(reopened.entry(ref).data["message"])
            for ref in reopened.branch_refs()
        ]
        assert len(messages) == 2
        assert messages[0].tool_result is not None
        assert messages[0].tool_result.content == "legacy unmarked"
        assert messages[1].tool_result is not None
        blocks = messages[1].tool_result.content_blocks
        assert blocks is not None
        assert [block["_meta"] for block in blocks] == [meta, meta, meta]
        assert blocks[0]["text"] == "marked-compat-text"
        assert blocks[1]["data"] == png_b64
        assert blocks[2]["resource"]["text"] == "marked-compat-res"

    # An epoch-20 writer refuses the epoch-21 home without mutating or dropping state.
    before_refusal = _digest_tree(home)
    with pytest.raises(StorageFormatError, match="newer than writer capability 20"):
        open_writer(home, capability=20)
    assert _digest_tree(home) == before_refusal


@pytest.mark.platform
def test_epoch_21_combined_home_round_trips_and_epoch_20_refuses_without_mutation(
    tmp_path: Path,
) -> None:
    from zeta.core.child_spawn_operation import (
        ChildSpawnOperation,
        ChildSpawnOperationIdentity,
        ParentGeneration,
        RepositoryIdentity,
        WorktreeReservation,
        WorktreeTarget,
    )
    from zeta.core.session import SessionManager
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import Message, MessageRole, TextContent, ToolResult
    from zeta.storage_format import open_writer, verify

    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    advance(home, expected_epoch=0, target_epoch=20)
    advance(home, expected_epoch=20, target_epoch=21)
    assert _manifest_epoch(home) == 21
    assert WRITER_EPOCH >= 21

    meta = {"io.github.hwang2409.zeta/memory": "exclude"}
    base_sha = "b" * 40
    worktree_target = WorktreeTarget(
        repository=RepositoryIdentity(
            root=str(tmp_path / "repo"),
            common_dir=str(tmp_path / "repo" / ".git"),
            device=11,
            inode=99,
        ),
        worktree=WorktreeReservation(
            name="compat-wt",
            path=str(tmp_path / "repo" / ".worktrees" / "compat-wt"),
            branch="feat/compat-wt",
            base="origin/main",
            base_sha=base_sha,
        ),
    )
    op_identity = ChildSpawnOperationIdentity.from_wire(
        "compat-op-1",
        {
            "session_id": "compat",
            "agent_type": "general",
            "task": "compat task",
            "worktree": {"name": "compat-wt", "base": "origin/main", "branch": "feat/compat-wt"},
        },
    )

    registry = ProjectRegistry(home / "projects")
    manager = SessionManager(home)
    try:
        project = registry.create_project("compat", "combined epoch 21", tmp_path).project_id
        opened = manager.create(provider="codex", model="offline", cwd=tmp_path, project_id=project)
        sender = f"remote/{project}/peer"
        try:
            assert manager.set_relay_assignment_senders(opened.metadata, [sender]) is None
            opened.store.append_message(
                Message(
                    MessageRole.TOOL_RESULT,
                    [TextContent("compat-marked")],
                    tool_result=ToolResult(
                        "call-compat",
                        "compat-marked",
                        content_blocks=[
                            {
                                "type": "text",
                                "text": "compat-marked",
                                "truncated": False,
                                "full_size": 13,
                                "_meta": dict(meta),
                            }
                        ],
                    ),
                )
            )
            generation = ParentGeneration.from_store(opened.store)
            with ChildSpawnOperation.acquire(generation, op_identity.operation_digest) as op:
                admitted, created = op.admit_or_read(op_identity)
                assert created is True
                assert admitted.state == "admitted"
                op.transition(
                    "admitted",
                    "reserved",
                    child_index=1,
                    run_id=f"{opened.metadata.session_id}:1",
                    target=worktree_target,
                )
                op.transition("reserved", "worktree_ready")
                op.transition("worktree_ready", "complete")
            agents_dir = opened.store.session_dir / "agents"
            (agents_dir / "1").mkdir(parents=True, exist_ok=True)
            child_store = ConversationStore(
                agents_dir,
                session_id="1",
                cwd=worktree_target.worktree.path,
                _storage_lease=opened.store._storage_lease,
            )
            try:
                child_store.record_agent_lifecycle_start(
                    handle=f"{opened.metadata.session_id}:1",
                    started_at="2026-12-22T00:00:00+00:00",
                    depth=1,
                    agent_type="general",
                    description="compat worktree child",
                    cwd=worktree_target.worktree.path,
                    model="offline",
                    worktree={
                        "name": worktree_target.worktree.name,
                        "path": worktree_target.worktree.path,
                        "branch": worktree_target.worktree.branch,
                        "base": worktree_target.worktree.base,
                        "base_sha": worktree_target.worktree.base_sha,
                    },
                )
            finally:
                child_store.close()
            sid = opened.metadata.session_id
        finally:
            opened.store.close()

        reloaded = manager.open(sid)
        try:
            assert reloaded.metadata.relay_assignment_senders == (sender,)
            messages = [
                Message.from_dict(reloaded.store.entry(ref).data["message"])
                for ref in reloaded.store.branch_refs()
            ]
            assert len(messages) == 1
            assert messages[0].tool_result is not None
            assert messages[0].tool_result.content_blocks is not None
            assert messages[0].tool_result.content_blocks[0]["_meta"] == meta
            reloaded_gen = ParentGeneration.from_store(reloaded.store)
            with ChildSpawnOperation.acquire(reloaded_gen, op_identity.operation_digest) as op:
                replayed, created = op.admit_or_read(op_identity)
                assert created is False
                assert replayed.state == "complete"
                assert replayed.worktree == worktree_target.worktree
            reloaded_child = ConversationStore(
                reloaded.store.session_dir / "agents",
                session_id="1",
                cwd=worktree_target.worktree.path,
                _storage_lease=reloaded.store._storage_lease,
            )
            try:
                lifecycle = reloaded_child.agent_lifecycle()
                assert lifecycle is not None
                assert lifecycle["worktree"] == {
                    "name": worktree_target.worktree.name,
                    "path": worktree_target.worktree.path,
                    "branch": worktree_target.worktree.branch,
                    "base": worktree_target.worktree.base,
                    "base_sha": worktree_target.worktree.base_sha,
                }
            finally:
                reloaded_child.close()
        finally:
            reloaded.store.close()
    finally:
        manager._storage_lease.close()
        registry._storage_lease.close()

    before_refusal = _digest_tree(home)
    with pytest.raises(StorageFormatError, match="newer than writer capability 20"):
        verify(home, capability=20)
    with pytest.raises(StorageFormatError, match="newer than writer capability 20"):
        open_writer(home, capability=20)
    assert _digest_tree(home) == before_refusal
