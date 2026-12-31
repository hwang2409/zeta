"""In-process write/edit tools honor the child write scope (ZETA-620 S3, D7, M3, m3)."""

from __future__ import annotations

import json
import os
import sys
import uuid
from collections.abc import Iterator
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.child_sandbox import Layout, git, make_layout
from zeta.agent.tool_results import validated_tool_result
from zeta.config.settings import Settings
from zeta.core.approval import ApprovedPathExecution
from zeta.core.process import os_sandbox
from zeta.core.store import ConversationStore
from zeta.protocol.types import StreamEvent, StreamEventType, ToolCall
from zeta.runtime.execution import ToolExecutionContext
from zeta.server.event_contract import tool_end
from zeta.server.protocol import EventDescriptor, FrameCodec
from zeta.skills import SkillCatalog
from zeta.tools._shared import write_scope
from zeta.tools._shared.sandbox import open_parent, open_target
from zeta.tools._shared.write_scope import ChildWriteScope, child_write_scope
from zeta.tools.registry import ToolRegistry
from zeta.tui.render import render_event

DENIED_PREFIX = "zeta sandbox denied this write outside the child's write roots: "


@pytest.fixture
def layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Layout:
    # test-contract: seam the OS probes so S3's in-process write/edit checks run on every OS.
    monkeypatch.setattr(write_scope, "SANDBOX_EXEC", sys.executable)
    monkeypatch.setattr(write_scope, "process_is_sandboxed", lambda: False)
    return make_layout(tmp_path)


def build_scope(
    layout: Layout,
    cwd: Path,
    *,
    settings: Settings | None = None,
    temp_roots: list[str] | None = None,
    tmux_root: Path | None = None,
    platform: str = "darwin",
) -> ChildWriteScope:
    troot = tmux_root or layout.tmux_root
    troot.mkdir(exist_ok=True)
    built = child_write_scope(
        cwd,
        layout.home,
        layout.zeta_home,
        settings or Settings(),
        layout.zeta_file,
        [str(layout.tmp)] if temp_roots is None else temp_roots,
        "s3-child",
        environ={"TMPDIR": str(layout.tmp)},
        platform=platform,
        tmux_root=str(troot),
    )
    built.release()
    return built


def make_worktree(layout: Layout, name: str = "w") -> Path:
    path = layout.checkout / ".worktrees" / name
    git(layout.checkout, "worktree", "add", "-q", "--detach", str(path), "main")
    return path


async def _run_calls(
    sessions: Path,
    cwd: Path,
    scope: ChildWriteScope | None,
    calls: list[tuple[str, dict]],
    *,
    root_session: bool = False,
) -> list[dict]:
    store = ConversationStore(
        sessions, session_id=uuid.uuid4().hex, cwd=str(cwd), bash_cwd=str(cwd)
    )
    root = ToolRegistry(cwd, skill_catalog=SkillCatalog.empty())
    registry = root if root_session else root.clone_for_session(store, cwd=cwd, write_scope=scope)
    try:
        return [
            await registry.execute(ToolCall(f"c-{index}", name, args))
            for index, (name, args) in enumerate(calls)
        ]
    finally:
        if registry is not root:
            await registry.close()
        await root.close()
        store.close()


def _text(result: dict) -> str:
    return result["content"][0]["text"]


@pytest.mark.asyncio
async def test_child_write_and_edit_refuse_protected_trees_and_allow_roots(layout: Layout) -> None:
    """S3-a: child write/edit refuse primary, sessions, and ~/.ssh with 4.7 text; roots work."""
    worktree = make_worktree(layout)
    scope = build_scope(layout, worktree)
    assert scope.state == "on"

    primary_existing = layout.checkout / "README.md"
    primary_existing.write_text("primary\n", encoding="utf-8")
    session_existing = layout.zeta_home / "sessions" / "live.jsonl"
    session_existing.write_text("session\n", encoding="utf-8")
    ssh_existing = layout.home / ".ssh" / "config"
    ssh_existing.write_text("Host example\n", encoding="utf-8")

    primary_new = layout.checkout / "new.txt"
    session_new = layout.zeta_home / "sessions" / "new.txt"
    ssh_new = layout.home / ".ssh" / "new_key"
    ok_worktree = worktree / "ok.txt"
    ok_tmp = layout.tmp / "ok.txt"
    ok_scratch = layout.zeta_home / "scratch" / "ok.txt"

    results = await _run_calls(
        layout.t / "sessions",
        worktree,
        scope,
        [
            ("write", {"path": str(primary_new), "content": "x"}),
            ("write", {"path": str(session_new), "content": "x"}),
            ("write", {"path": str(ssh_new), "content": "x"}),
            ("write", {"path": str(primary_existing), "content": "clobber"}),
            ("edit", {"path": str(primary_existing), "old_string": "primary", "new_string": "bad"}),
            ("edit", {"path": str(session_existing), "old_string": "session", "new_string": "bad"}),
            ("edit", {"path": str(ssh_existing), "old_string": "example", "new_string": "bad"}),
            ("write", {"path": str(ok_worktree), "content": "hello"}),
            ("edit", {"path": str(ok_worktree), "old_string": "hello", "new_string": "world"}),
            ("write", {"path": str(ok_tmp), "content": "tmp1"}),
            ("edit", {"path": str(ok_tmp), "old_string": "tmp1", "new_string": "tmp2"}),
            ("write", {"path": str(ok_scratch), "content": "scratch1"}),
        ],
    )

    denied_paths = [
        primary_new, session_new, ssh_new,
        primary_existing, primary_existing, session_existing, ssh_existing,
    ]
    for result, target in zip(results[:7], denied_paths, strict=True):
        assert result["isError"] is True, result
        assert _text(result) == f"{DENIED_PREFIX}{os.path.realpath(target)}"

    for result in results[7:]:
        assert result["isError"] is False, result

    assert not primary_new.exists()
    assert not session_new.exists()
    assert not ssh_new.exists()
    assert primary_existing.read_text(encoding="utf-8") == "primary\n"
    assert session_existing.read_text(encoding="utf-8") == "session\n"
    assert ssh_existing.read_text(encoding="utf-8") == "Host example\n"
    assert ok_worktree.read_text(encoding="utf-8") == "world"
    assert ok_tmp.read_text(encoding="utf-8") == "tmp2"
    assert ok_scratch.read_text(encoding="utf-8") == "scratch1"


@pytest.mark.asyncio
async def test_symlink_writes_and_create_parents_are_refused(layout: Layout) -> None:
    """S3-b (M3, m3): leaf symlinks, dir symlinks, worktree symlinks, and create_parents."""
    worktree = make_worktree(layout)
    scope = build_scope(layout, worktree)

    ssh_dir = layout.home / ".ssh"
    ssh_file = ssh_dir / "x"
    ssh_file.write_text("secret", encoding="utf-8")

    # 1. Leaf symlink in $TMPDIR -> <fake ssh>/x (existing) and dangling -> <fake ssh>/dangling.
    tmp_leaf = layout.tmp / "l"
    tmp_leaf.symlink_to(ssh_file)
    tmp_dangling = layout.tmp / "dangling"
    tmp_dangling.symlink_to(ssh_dir / "dangling_target")

    # 2. Dir symlink in $TMPDIR -> <fake ssh>.
    tmp_dir_link = layout.tmp / "d"
    tmp_dir_link.symlink_to(ssh_dir, target_is_directory=True)

    # 3. Leaf symlink inside worktree -> <fake ssh>/x (regression).
    wt_leaf = worktree / "l"
    wt_leaf.symlink_to(ssh_file)

    # 4. Leaf symlink in $TMPDIR -> allowed file inside $TMPDIR (verifies O_NOFOLLOW on leaf).
    tmp_allowed = layout.tmp / "allowed.txt"
    tmp_allowed.write_text("original", encoding="utf-8")
    tmp_allowed_link = layout.tmp / "allowed_link"
    tmp_allowed_link.symlink_to(tmp_allowed)

    results = await _run_calls(
        layout.t / "sessions",
        worktree,
        scope,
        [
            ("write", {"path": str(tmp_leaf), "content": "pwned"}),
            ("edit", {"path": str(tmp_leaf), "old_string": "secret", "new_string": "pwned"}),
            ("write", {"path": str(tmp_dangling), "content": "pwned"}),
            ("write", {"path": str(tmp_dir_link / "x"), "content": "pwned"}),
            ("edit", {"path": str(tmp_dir_link / "x"), "old_string": "secret", "new_string": "pwned"}),
            ("write", {"path": str(tmp_dir_link / "new.txt"), "content": "pwned"}),
            ("write", {"path": str(wt_leaf), "content": "pwned"}),
            ("edit", {"path": str(wt_leaf), "old_string": "secret", "new_string": "pwned"}),
            # m3: create_parents through symlinked dir must refuse before any mkdir.
            ("write", {"path": str(tmp_dir_link / "e" / "f" / "x"), "content": "pwned", "create_parents": True}),
            # O_NOFOLLOW on an allowed-target leaf symlink outside cwd.
            ("write", {"path": str(tmp_allowed_link), "content": "changed"}),
            ("edit", {"path": str(tmp_allowed_link), "old_string": "original", "new_string": "changed"}),
            # Valid create_parents in $TMPDIR still works.
            ("write", {"path": str(layout.tmp / "ok" / "sub" / "file.txt"), "content": "ok", "create_parents": True}),
        ],
    )

    for result in results[:9]:
        assert result["isError"] is True, result
        assert _text(result).startswith(DENIED_PREFIX), _text(result)
    for result in results[9:11]:
        assert result["isError"] is True, result
        assert "symlink" in _text(result).lower()
    assert results[11]["isError"] is False, results[11]

    assert ssh_file.read_text(encoding="utf-8") == "secret"
    assert sorted(p.name for p in ssh_dir.iterdir()) == ["x"]
    assert tmp_allowed.read_text(encoding="utf-8") == "original"
    assert (layout.tmp / "ok" / "sub" / "file.txt").read_text(encoding="utf-8") == "ok"


@pytest.mark.asyncio
async def test_cwd_home_refuses_protected_entries_and_allows_normal_files(layout: Layout) -> None:
    """S3-c: cwd = fake $HOME refuses ~/.ssh/x, ~/.ssh/sub/x, and ~/.gitconfig; ~/notes.txt works."""
    scope = build_scope(layout, layout.home)
    assert str(layout.home) in scope.ancestors

    (layout.home / ".ssh" / "existing").write_text("key", encoding="utf-8")
    (layout.home / ".gitconfig").write_text("[user]\n", encoding="utf-8")

    results = await _run_calls(
        layout.t / "sessions",
        layout.home,
        scope,
        [
            ("write", {"path": ".ssh/x", "content": "bad"}),
            ("write", {"path": ".ssh/existing", "content": "bad"}),
            ("edit", {"path": ".ssh/existing", "old_string": "key", "new_string": "bad"}),
            ("write", {"path": ".ssh/sub/x", "content": "bad", "create_parents": True}),
            ("write", {"path": ".gitconfig", "content": "bad"}),
            ("edit", {"path": ".gitconfig", "old_string": "user", "new_string": "bad"}),
            ("write", {"path": "notes.txt", "content": "hello"}),
            ("edit", {"path": "notes.txt", "old_string": "hello", "new_string": "updated"}),
        ],
    )

    for result in results[:6]:
        assert result["isError"] is True, result
        assert _text(result).startswith(DENIED_PREFIX), _text(result)
    for result in results[6:]:
        assert result["isError"] is False, result

    assert not (layout.home / ".ssh" / "x").exists()
    assert not (layout.home / ".ssh" / "sub").exists()
    assert (layout.home / ".ssh" / "existing").read_text(encoding="utf-8") == "key"
    assert (layout.home / ".gitconfig").read_text(encoding="utf-8") == "[user]\n"
    assert (layout.home / "notes.txt").read_text(encoding="utf-8") == "updated"


@pytest.mark.platform
@pytest.mark.skipif(sys.platform != "darwin", reason="darwin case-insensitive path matching")
@pytest.mark.asyncio
async def test_cwd_home_refuses_case_variants_of_absent_protected_entries(layout: Layout) -> None:
    """S3-c: on darwin, cwd = fake $HOME refuses case variants of absent ~/.netrc and ~/.aws."""
    scope = build_scope(layout, layout.home)
    assert not (layout.home / ".netrc").exists()
    assert not (layout.home / ".aws").exists()
    assert not scope.allows_write(str(layout.home).upper())

    results = await _run_calls(
        layout.t / "sessions",
        layout.home,
        scope,
        [
            ("write", {"path": ".NETRC", "content": "machine x\n"}),
            ("write", {"path": ".AWS/x", "content": "key\n", "create_parents": True}),
        ],
    )

    for result in results:
        assert result["isError"] is True, result
        assert _text(result).startswith(DENIED_PREFIX), _text(result)
    assert not (layout.home / ".NETRC").exists()
    assert not (layout.home / ".netrc").exists()
    assert not (layout.home / ".AWS").exists()
    assert not (layout.home / ".aws").exists()


@pytest.mark.asyncio
async def test_dropped_cwd_refuses_writes_and_allows_reads(layout: Layout) -> None:
    """When cwd is dropped (inside protected checkout), in-cwd write/edit refuse and read works."""
    scope = build_scope(layout, layout.checkout)
    target = layout.checkout / "src" / "zeta" / "__init__.py"
    target.write_text("# zeta\n", encoding="utf-8")

    results = await _run_calls(
        layout.t / "sessions",
        layout.checkout,
        scope,
        [
            ("write", {"path": "new.txt", "content": "bad"}),
            ("write", {"path": "sub/new.txt", "content": "bad", "create_parents": True}),
            ("edit", {"path": "src/zeta/__init__.py", "old_string": "zeta", "new_string": "bad"}),
            ("read", {"path": "src/zeta/__init__.py"}),
        ],
    )

    for result in results[:3]:
        assert result["isError"] is True, result
        assert _text(result).startswith(DENIED_PREFIX), _text(result)
    assert results[3]["isError"] is False, results[3]
    assert "# zeta" in _text(results[3])
    assert not (layout.checkout / "new.txt").exists()
    assert not (layout.checkout / "sub").exists()
    assert target.read_text(encoding="utf-8") == "# zeta\n"


@pytest.mark.asyncio
async def test_reads_outside_and_root_sessions_are_unchanged(layout: Layout) -> None:
    """S3-d: child reads outside cwd stay allowed; root sessions write freely, including symlinks."""
    worktree = make_worktree(layout)
    scope = build_scope(layout, worktree)

    secret = layout.home / ".ssh" / "id"
    secret.write_text("public-read-ok", encoding="utf-8")
    primary_file = layout.checkout / "note.txt"
    primary_file.write_text("primary-note", encoding="utf-8")
    link = layout.tmp / "link_to_ssh"
    link.symlink_to(secret)

    child_reads = await _run_calls(
        layout.t / "sessions",
        worktree,
        scope,
        [
            ("read", {"path": str(secret)}),
            ("read", {"path": str(primary_file)}),
            ("read", {"path": str(link)}),
        ],
    )
    assert all(result["isError"] is False for result in child_reads), child_reads
    assert _text(child_reads[0]) == "public-read-ok"
    assert _text(child_reads[1]) == "primary-note"
    assert _text(child_reads[2]) == "public-read-ok"

    # Root session (write_scope is None) writes to protected paths and through outside symlinks.
    root_writes = await _run_calls(
        layout.t / "sessions",
        worktree,
        None,
        [
            ("write", {"path": str(primary_file), "content": "root-updated"}),
            ("edit", {"path": str(secret), "old_string": "public-read-ok", "new_string": "root-edited"}),
            ("write", {"path": str(link), "content": "via-link"}),
        ],
        root_session=True,
    )
    assert all(result["isError"] is False for result in root_writes), root_writes
    assert primary_file.read_text(encoding="utf-8") == "root-updated"
    assert secret.read_text(encoding="utf-8") == "via-link"


@pytest.fixture
def landlock_abi_1(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A kernel whose landlock ABI is 1, so a Linux scope is unavailable on every host."""

    # test-contract: seam the kernel's landlock version syscall; the row checks the fail-open tools.
    monkeypatch.setattr(os_sandbox, "_ruleset_version", lambda: (1, 0))
    os_sandbox.landlock_abi.cache_clear()
    try:
        yield
    finally:
        os_sandbox.landlock_abi.cache_clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope_args", "expected_state"),
    [
        ({"settings": Settings(sandbox_children=False)}, "off"),
        ({"platform": "linux"}, "unavailable"),
    ],
)
async def test_non_enforced_scopes_do_not_block_write_or_edit(
    layout: Layout, landlock_abi_1: None, scope_args: dict, expected_state: str
) -> None:
    """When state is off or unavailable (fail-open), write/edit tools do not restrict paths."""
    worktree = make_worktree(layout)
    scope = build_scope(layout, worktree, **scope_args)
    assert scope.state == expected_state

    target = layout.checkout / "allowed_when_unrestricted.txt"
    results = await _run_calls(
        layout.t / "sessions",
        worktree,
        scope,
        [
            ("write", {"path": str(target), "content": "first"}),
            ("edit", {"path": str(target), "old_string": "first", "new_string": "second"}),
        ],
    )
    assert all(result["isError"] is False for result in results), results
    assert target.read_text(encoding="utf-8") == "second"


@pytest.mark.asyncio
async def test_parent_in_ancestors_allows_creating_child_files(layout: Layout) -> None:
    """A writable temp root listed in `ancestors` (like `/private/tmp`) still allows files inside it."""
    worktree = make_worktree(layout)
    # Put tmux_root inside layout.tmp so layout.tmp becomes a layer-5 ancestor, like /private/tmp.
    (layout.tmp / f"tmux-{os.getuid()}").mkdir()
    scope = build_scope(layout, worktree, tmux_root=layout.tmp)
    assert str(layout.tmp) in scope.ancestors

    target = layout.tmp / "child_file.txt"
    results = await _run_calls(
        layout.t / "sessions",
        worktree,
        scope,
        [
            ("write", {"path": str(target), "content": "one"}),
            ("edit", {"path": str(target), "old_string": "one", "new_string": "two"}),
        ],
    )
    assert all(result["isError"] is False for result in results), results
    assert target.read_text(encoding="utf-8") == "two"


@pytest.mark.asyncio
async def test_approval_binding_never_widens_the_child_write_scope(layout: Layout) -> None:
    """Design section 5: an ApprovedPathExecution binding cannot bypass the child write scope."""
    worktree = make_worktree(layout)
    scope = build_scope(layout, worktree)

    ssh_dir = layout.home / ".ssh"
    ssh_existing = ssh_dir / "existing"
    ssh_existing.write_text("keep", encoding="utf-8")
    root_stat = os.stat(ssh_dir)

    store = ConversationStore(
        layout.t / "sessions", session_id=uuid.uuid4().hex, cwd=str(worktree), bash_cwd=str(worktree)
    )
    root = ToolRegistry(worktree, skill_catalog=SkillCatalog.empty())
    child = root.clone_for_session(store, cwd=worktree, write_scope=scope)
    try:
        for target in (ssh_dir / "sub" / "new.txt", ssh_existing):
            binding = ApprovedPathExecution(
                target=str(target),
                root=str(ssh_dir),
                root_identity=(root_stat.st_dev, root_stat.st_ino),
            )
            ctx_parent = ToolExecutionContext(
                ToolCall("ap1", "write", {"path": str(target), "content": "x"}), None, None,
                approved_execution=binding,
            )
            with (
                pytest.raises(ValueError, match=DENIED_PREFIX),
                open_parent(child, str(target), execution_context=ctx_parent, create_parents=True),
            ):
                pass

            ctx_target = ToolExecutionContext(
                ToolCall("ap2", "edit", {"path": str(ssh_existing)}), None, None,
                approved_execution=ApprovedPathExecution(
                    target=str(ssh_existing),
                    root=str(ssh_dir),
                    root_identity=(root_stat.st_dev, root_stat.st_ino),
                ),
            )
            with (
                pytest.raises(ValueError, match=DENIED_PREFIX),
                open_target(
                    child,
                    str(ssh_existing),
                    flags=os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC,
                    execution_context=ctx_target,
                ),
            ):
                pass
    finally:
        await child.close()
        await root.close()
        store.close()

    assert not (ssh_dir / "sub").exists()
    assert ssh_existing.read_text(encoding="utf-8") == "keep"


@pytest.mark.asyncio
async def test_write_extra_for_literal_protected_file_opens_write_and_edit(layout: Layout) -> None:
    """S1 review r1 minor #3: `[sandbox] write = ['~/.npmrc']` opens ~/.npmrc for write and edit."""
    worktree = make_worktree(layout)
    npmrc = layout.home / ".npmrc"
    gitconfig = layout.home / ".gitconfig"
    gitconfig.write_text("[core]\n", encoding="utf-8")

    scope = build_scope(layout, worktree, settings=Settings(sandbox_write=("~/.npmrc",)))
    results = await _run_calls(
        layout.t / "sessions",
        worktree,
        scope,
        [
            ("write", {"path": str(npmrc), "content": "registry=https://a\n"}),
            ("edit", {"path": str(npmrc), "old_string": "https://a", "new_string": "https://b"}),
            ("write", {"path": str(gitconfig), "content": "clobber"}),
        ],
    )
    assert results[0]["isError"] is False, results[0]
    assert results[1]["isError"] is False, results[1]
    assert results[2]["isError"] is True, results[2]
    assert _text(results[2]) == f"{DENIED_PREFIX}{os.path.realpath(gitconfig)}"
    assert npmrc.read_text(encoding="utf-8") == "registry=https://b\n"
    assert gitconfig.read_text(encoding="utf-8") == "[core]\n"


@pytest.mark.asyncio
async def test_denied_write_renders_on_tui_and_serve_tool_end(layout: Layout) -> None:
    """Denied write/edit results surface their 4.7 refusal text in both TUI and serve tool_end."""
    worktree = make_worktree(layout)
    scope = build_scope(layout, worktree)
    target = layout.home / ".ssh" / "denied"

    [raw_result] = await _run_calls(
        layout.t / "sessions", worktree, scope, [("write", {"path": str(target), "content": "x"})]
    )
    call = ToolCall("w1", "write", {"path": str(target), "content": "x"})
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=validated_tool_result(raw_result, call.id),
    )

    output = StringIO()
    Console(file=output, width=400, color_system=None).print(render_event(event))
    rendered = output.getvalue()
    expected = f"{DENIED_PREFIX}{os.path.realpath(target)}"
    assert "· error" in rendered
    assert expected[:140] in rendered

    frame = FrameCodec().notification(EventDescriptor.TOOL_END, "session", **tool_end(event, fidelity=True))
    served = json.loads(frame)["params"]["tool_result"]
    assert served["is_error"] is True
    assert expected in served["content"]
