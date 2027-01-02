"""The child write sandbox under the real kernel: macOS Seatbelt (ZETA-620 S1), Linux landlock (S2-c).

Each row runs real commands through a child registry's bash tool with a real
``child_write_scope``. When this test process already runs inside a sandboxed child on
macOS, Seatbelt cannot nest: the rows assert the ``inherited`` state instead (CI is not
sandboxed). On Linux the same rows run with no skip; the rows and assertions that a
landlock grant cannot express (named Linux residuals) are macOS only.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from tests.support.child_sandbox import IDENTITY, Layout, child_bash, git, make_layout
from tests.support.owned import hang_guard
from zeta.config.settings import Settings
from zeta.core.process.os_sandbox import SANDBOX_EXEC, process_is_sandboxed
from zeta.core.process_env import subprocess_env
from zeta.core.store import ConversationStore
from zeta.protocol.types import ToolCall
from zeta.skills import SkillCatalog
from zeta.tools._shared.write_scope import (
    ChildWriteScope,
    child_write_scope,
    production_temp_roots,
)
from zeta.tools.registry import ToolRegistry

pytestmark = [
    pytest.mark.platform,
    pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="no child write sandbox on this OS"),
]
LINUX = sys.platform == "linux"
macos_only = pytest.mark.skipif(LINUX, reason="a Linux residual: landlock grants cannot express it (S2-c)")
# Seatbelt denies with EPERM, landlock with EACCES.
EPERM = "Permission denied" if LINUX else "Operation not permitted"
TMP = "/tmp" if LINUX else "/private/tmp"
ROOT = Path(__file__).parents[1]


@pytest.fixture
def layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Layout:
    built = make_layout(tmp_path)
    monkeypatch.setenv("TMPDIR", str(built.tmp))
    return built


def enforced(scope: ChildWriteScope) -> ChildWriteScope:
    """The scope a row applies, or the inherited state when this process is already sandboxed."""

    if process_is_sandboxed():
        assert scope.state == "inherited"
        pytest.skip("nested Seatbelt: inherited asserted; run outside a sandboxed child (CI covers this)")
    assert scope.state == "on", scope.reason
    return scope


def run(layout: Layout, scope: ChildWriteScope | None, cwd: Path, *commands: str) -> list[dict]:
    return asyncio.run(child_bash(layout.t / "sessions", scope, cwd, commands))


def code(result: dict) -> int:
    return result["structuredContent"]["exit_code"]


def stderr(result: dict) -> str:
    return result["structuredContent"]["stderr"]


def test_child_writes_its_roots_and_not_the_protected_trees(layout: Layout) -> None:
    """S1-a: cwd and $TMPDIR are writable; the checkout, sessions, and ~/.ssh are not."""
    work = layout.t / "fake" / "work"
    work.mkdir()
    scope = enforced(layout.scope(work))
    results = run(
        layout, scope, work,
        "touch ./x && touch \"$TMPDIR/y\"",
        f"touch {layout.checkout}/x",
        f"mkdir {layout.zeta_home}/sessions/x",
        f"touch {layout.home}/.ssh/x",
    )
    assert code(results[0]) == 0, stderr(results[0])
    assert (work / "x").exists() and (layout.tmp / "y").exists()
    for denied in results[1:]:
        assert code(denied) != 0 and EPERM in stderr(denied)
    assert not (layout.checkout / "x").exists()
    assert not (layout.zeta_home / "sessions" / "x").exists()
    assert not (layout.home / ".ssh" / "x").exists()
    assert results[0]["structuredContent"]["sandbox"] == {
        "state": "on", "reason": None, "source": "stderr" if LINUX else "kernel",
        "denials": [], "dropped": 0, "complete": True,
    }


def _linked_worktree(layout: Layout) -> tuple[Path, Path]:
    """A bare origin under $TMPDIR and a child worktree at <checkout>/.worktrees/w."""
    origin = layout.tmp / "origin.git"
    git(layout.t, "init", "-q", "--bare", "-b", "main", str(origin))
    git(layout.checkout, "remote", "add", "origin", str(origin))
    git(layout.checkout, "push", "-q", "origin", "main")
    git(layout.checkout, "fetch", "-q", "origin")
    worktree = layout.checkout / ".worktrees" / "w"
    git(layout.checkout, "worktree", "add", "-q", "-b", "w", str(worktree), "main")
    return origin, worktree


def test_linked_worktree_child_runs_git_and_cannot_touch_the_primary(layout: Layout) -> None:
    """S1-b and S1-i: commit, fetch, push, worktree add/remove, tracking branches; primary denied."""
    _origin, worktree = _linked_worktree(layout)
    scope = enforced(layout.scope(worktree))
    common = layout.checkout / ".git"
    config = (common / "config").read_text()
    results = run(
        layout, scope, worktree,
        f"echo a > a && git add a && git {' '.join(IDENTITY)} commit -qm child && git fetch -q origin"
        " && git push -q origin HEAD:refs/heads/w",
        f"git worktree add -q --detach {layout.checkout}/.worktrees/t HEAD"
        f" && git worktree remove {layout.checkout}/.worktrees/t",
        f"git worktree add -q {layout.checkout}/.worktrees/w2 -b w2 origin/main"
        " && git checkout -q -b c1 origin/main",
        f"touch {layout.checkout}/x",
        f"echo '[core]' >> {common}/config",
        "env",
    )
    for result in results[:3]:
        assert code(result) == 0, stderr(result)
    assert git(layout.checkout, "ls-remote", "origin", "refs/heads/w")
    for denied in results[3:5]:
        assert code(denied) != 0 and EPERM in stderr(denied)
    assert (common / "config").read_text() == config
    environment = results[5]["structuredContent"]["stdout"]
    assert "GIT_CONFIG_KEY_0=branch.autoSetupMerge\n" in environment
    assert f"TMUX_TMPDIR={scope.tmux_dir}\n" in environment


def test_user_git_config_entries_are_kept_and_children_off_still_get_the_git_env(
    layout: Layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S1-i: a user GIT_CONFIG_COUNT=1 entry is kept (count 4); `children = false` keeps D10."""
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "user.name")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "kept")
    work = layout.t / "fake" / "work"
    work.mkdir()
    off = layout.scope(work, sandbox_children=False)
    assert off.state == "off" and off.os_payload() is None
    [result] = run(layout, off, work, "env; git config user.name")
    stdout = result["structuredContent"]["stdout"]
    assert "GIT_CONFIG_COUNT=4\n" in stdout and "GIT_CONFIG_KEY_3=maintenance.auto\n" in stdout
    assert "GIT_OPTIONAL_LOCKS=0\n" in stdout
    assert stdout.endswith("kept\n")
    assert result["structuredContent"]["sandbox"] == {"state": "off", "reason": None}
    assert "zeta sandbox: off; writes are not restricted." in result["content"][0]["text"]


def test_child_git_env_sets_git_optional_locks() -> None:
    """Sandboxed children skip git's optional index-refresh locks on read commands."""
    env: dict[str, str] = {}
    ChildWriteScope("on", None).apply_env(env)
    assert env.get("GIT_OPTIONAL_LOCKS") == "0"


@pytest.mark.parametrize("relative", ["checkout/src", "home/.zeta/agents", "home/.zeta/projects/p1"])
def test_a_cwd_inside_a_protected_tree_is_not_writable(layout: Layout, relative: str) -> None:
    """S1-c2: the cwd root is dropped and every surface says why."""
    cwd = layout.t / "fake" / relative
    cwd.mkdir(parents=True, exist_ok=True)
    scope = enforced(layout.scope(cwd))
    [result] = run(layout, scope, cwd, "touch ./x")
    assert code(result) != 0 and EPERM in stderr(result)
    assert not (cwd / "x").exists()
    assert result["structuredContent"]["sandbox"]["reason"].startswith("cwd not writable: inside protected ")
    assert "hint: zeta sandbox: on (cwd not writable: inside protected" in result["content"][0]["text"]


def test_a_cwd_inside_a_sibling_worktree_stays_writable(layout: Layout) -> None:
    """S1-c2: cwd <checkout>/.worktrees/w/src keeps its root."""
    _origin, worktree = _linked_worktree(layout)
    (worktree / "src").mkdir(exist_ok=True)
    scope = enforced(layout.scope(worktree / "src"))
    [result] = run(layout, scope, worktree / "src", "touch ./x")
    assert code(result) == 0, stderr(result)


def test_zeta_running_from_a_worktree_protects_the_main_checkout_and_that_worktree(layout: Layout) -> None:
    """S1-c3 platform part (X1)."""
    _origin, worktree = _linked_worktree(layout)
    running = layout.checkout / ".worktrees" / "s1"
    git(layout.checkout, "worktree", "add", "-q", "--detach", str(running), "main")
    zeta_file = str(running / "src" / "zeta" / "__init__.py")
    src = layout.checkout / "src"
    main_view = enforced(layout.scope(src, zeta_file=zeta_file))
    sibling = layout.scope(worktree, zeta_file=zeta_file)
    head = (layout.checkout / ".git" / "HEAD").read_text()
    from_src = run(layout, main_view, src, "touch ./x", f"echo x >> {layout.checkout}/.git/HEAD")
    from_sibling = run(
        layout, sibling, worktree,
        f"touch {running}/x",
        f"git worktree add -q --detach {layout.checkout}/.worktrees/t HEAD",
    )
    for denied in (*from_src, *([] if LINUX else [from_sibling[0]])):
        assert code(denied) != 0 and EPERM in stderr(denied)
    assert code(from_sibling[1]) == 0, stderr(from_sibling[1])
    assert (layout.checkout / ".git" / "HEAD").read_text() == head
    assert not (src / "x").exists()
    residual = f"linux: running worktree {running} inside {layout.checkout}/.worktrees not protected"
    if LINUX:  # Y2: `.worktrees` is granted whole, so the running worktree is writable and named
        assert residual in (sibling.reason or "")
    else:
        assert not (running / "x").exists() and residual not in (sibling.reason or "")


def test_scratch_is_writable_and_live_state_is_not(layout: Layout) -> None:
    """S1-d: lane files and test-slot leases in scratch; sessions and settings denied."""
    work = layout.t / "fake" / "work"
    work.mkdir()
    scope = enforced(layout.scope(work))
    scratch = layout.zeta_home / "scratch"
    results = run(
        layout, scope, work,
        f"mkdir -p {scratch}/lanes && echo x > {scratch}/lanes/x.md"
        f" && mkdir -p {scratch}/neenmachine/local-ci/test-slots && mkdir {scratch}/neenmachine/local-ci/test-slots/1",
        f"touch {layout.zeta_home}/sessions/x",
        f"echo yolo = true >> {layout.zeta_home}/settings.toml",
    )
    assert code(results[0]) == 0, stderr(results[0])
    assert (scratch / "lanes" / "x.md").exists()
    for denied in results[1:]:
        assert code(denied) != 0 and EPERM in stderr(denied)
    assert (layout.zeta_home / "settings.toml").read_text() == ""


def test_merge_gate_runs_from_a_sandboxed_lead_worktree(layout: Layout) -> None:
    """S1-e (B3, N1): status, Gate.fetch() from the primary, the train objects, the lock file."""
    origin, worktree = _linked_worktree(layout)
    (layout.checkout / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "merge_gate.py", layout.checkout / "scripts" / "merge_gate.py")
    facts = layout.checkout / "src" / "zeta" / "fleet_board" / "_ci_facts.py"
    facts.parent.mkdir(parents=True)
    shutil.copy(ROOT / "src" / "zeta" / "fleet_board" / "_ci_facts.py", facts)
    git(worktree, "commit", "-q", "--allow-empty", "-m", "pr 7")
    pr_head = git(worktree, "rev-parse", "HEAD")
    git(worktree, "push", "-q", "origin", f"{pr_head}:refs/pull/7/head")
    scope = enforced(layout.scope(worktree))
    common = layout.checkout / ".git"
    (common / "FETCH_HEAD").unlink()  # written by the unsandboxed setup fetch
    fetch = (
        "import sys; sys.path.insert(0, 'scripts'); import merge_gate as m; "
        "args = m.parse_args(['status']); args.state_dir = m.default_state_dir(); "
        "gate = m.Gate(args); gate.pr = 7; gate.fetch(); print('fetched')"
    )
    results = run(
        layout, scope, worktree,
        f"cd {layout.checkout} && {sys.executable} {layout.checkout}/scripts/merge_gate.py status",
        f"cd {layout.checkout} && {sys.executable} -c \"{fetch}\"",
        f"cd {layout.checkout} && tree=$(git merge-tree --write-tree origin/main {pr_head})"
        f" && git {' '.join(IDENTITY)} commit-tree $tree -p origin/main -p {pr_head} -m train",
        f"python3 -c \"import fcntl; f = open('{common}/merge-gate/lock', 'a'); "
        "fcntl.flock(f, fcntl.LOCK_EX); f.write('x')\"",
    )
    for result in results:
        assert code(result) == 0, stderr(result)
    assert (common / "merge-gate").is_dir()
    assert results[1]["structuredContent"]["stdout"].strip() == "fetched"
    assert not (common / "FETCH_HEAD").exists()
    assert origin.is_dir()


@pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
def test_each_child_gets_a_short_private_tmux_dir(layout: Layout) -> None:
    """S1-f (B4, N2): the production dir, both labels fit, siblings are kept out, cleanup."""
    work = layout.t / "fake" / "work"
    work.mkdir()
    settings = Settings()
    token = uuid.uuid4().hex
    first_key = token
    second_key = hashlib.sha256(f"{token}:sibling".encode()).hexdigest()[:32]
    assert len(first_key) == 32 and len(second_key) == 32

    def build(child_key: str) -> ChildWriteScope:
        return child_write_scope(
            work, layout.home, layout.zeta_home, settings, layout.zeta_file,
            production_temp_roots(), child_key,
        )

    first = enforced(build(first_key))
    second: ChildWriteScope | None = None
    base = f"{TMP}/zt-{os.getuid()}"
    labels = [
        f"zeta-uxtest-{os.getpid()}-{token[:6]}",
        (f"zeta-{os.getpid()}-{token[:8]}-" + "x" * 35)[:40],
    ]
    assert len(labels[1]) == 40
    probe_child: str | None = None
    probe_base = f"{base}/probe-{token[:8]}"
    try:
        second = build(second_key)
        assert first.tmux_dir is not None and os.path.dirname(first.tmux_dir) == base
        probe_child = f"{first.tmux_dir}/probe-{token[:8]}"
        for directory in (base, first.tmux_dir):
            info = os.lstat(directory)
            assert info.st_uid == os.getuid() and info.st_mode & 0o777 == 0o700
        started = run(
            layout, first, work,
            *(
                f"tmux -L {label} new-session -d 'sleep 30' && tmux -L {label} display -p '#{{socket_path}}'"
                for label in labels
            ),
        )
        paths = [result["structuredContent"]["stdout"].strip() for result in started]
        for result, path in zip(started, paths, strict=True):
            assert code(result) == 0, stderr(result)
            assert path.startswith(first.tmux_dir + "/") and len(path.encode()) < 104
        assert os.path.isdir(first.tmux_dir), "a live server keeps its dir after the child closes"
        # Linux: the tmux base and sibling dirs in /tmp are a residual (D14), so no touch probes.
        probes = [] if LINUX else [f"touch {probe_child}", f"touch {probe_base}"]
        *denials, reached = run(layout, second, work, *probes, f"tmux -S {paths[0]} ls")
        for denied in denials:
            assert code(denied) != 0 and EPERM in stderr(denied)
        assert code(reached) == 0, stderr(reached)
        # kill-server returns before the server exits; the child waits until it refuses connections.
        stopped = run(layout, first, work, *(
            f"tmux -L {label} kill-server && while tmux -L {label} has-session 2>/dev/null; do sleep 0.05; done"
            for label in labels
        ))
        for result in stopped:
            assert code(result) == 0, stderr(result)
        assert not os.path.exists(first.tmux_dir)
    finally:
        if first.tmux_dir is not None:
            for label in labels:
                subprocess.run(["tmux", "-L", label, "kill-server"], env={**os.environ, "TMUX_TMPDIR": first.tmux_dir},
                               capture_output=True, timeout=hang_guard(30), check=False)
        for probe in (probe_child, probe_base):
            if probe is not None:
                with contextlib.suppress(OSError):
                    os.unlink(probe)
        first.release()
        if second is not None:
            second.release()


def test_a_tmux_base_another_user_could_reach_is_not_used(layout: Layout) -> None:
    """S1-f: a pre-created base with group bits gives a mkdtemp dir and says so."""
    if process_is_sandboxed():
        pytest.skip("nested Seatbelt: the scope is inherited and has no tmux dir (CI covers this)")
    work = layout.t / "fake" / "work"
    work.mkdir()
    base = layout.tmux_root / f"zt-{os.getuid()}"
    base.mkdir(parents=True)
    base.chmod(0o770)
    scope = layout.scope(work)
    assert scope.tmux_dir is not None and os.path.dirname(scope.tmux_dir) == str(layout.tmux_root)
    assert "tmux dir not isolated" in (scope.reason or "")
    scope.release()


@macos_only
def test_host_tmux_dir_is_protected_and_tmp_stays_writable(tmp_path: Path) -> None:
    """S1-g (M5) and S1-n (N4) with the production temp roots and TMPDIR unset."""
    layout = make_layout(tmp_path)
    work = layout.t / "fake" / "work"
    work.mkdir()
    scope = enforced(child_write_scope(
        work, layout.home, layout.zeta_home, Settings(), layout.zeta_file, production_temp_roots(), "g",
    ))
    probe = f"/private/tmp/zeta-probe-{os.getpid()}"
    # The host tmux server's socket dir; CI runners may not have one yet.
    os.makedirs(f"/private/tmp/tmux-{os.getuid()}", mode=0o700, exist_ok=True)
    try:
        results = run(
            layout, scope, work,
            f"touch /private/tmp/tmux-{os.getuid()}/zeta-probe",
            f"touch {probe}",
            "env -u TMPDIR sh -c 'd=$(mktemp -d) && rmdir \"$d\" && f=$(mktemp /tmp/zeta-s1.XXXXXX) && rm \"$f\""
            " && python3 -c \"import tempfile; tempfile.mkstemp()\"'",
        )
        assert code(results[0]) != 0 and EPERM in stderr(results[0])
        for result in results[1:]:
            assert code(result) == 0, stderr(result)
    finally:
        if os.path.exists(probe):
            os.unlink(probe)


def test_hard_links_out_of_a_protected_tree_fail(layout: Layout) -> None:
    """S1-k (P10)."""
    work = layout.t / "fake" / "work"
    work.mkdir()
    secret = layout.home / ".ssh" / "id"
    secret.write_text("key")
    scope = enforced(layout.scope(work))
    [result] = run(layout, scope, work, f"ln {secret} ./id")
    # landlock: REFER is not granted on the protected source dir, so the link is EXDEV.
    assert code(result) != 0 and ("Invalid cross-device link" if LINUX else EPERM) in stderr(result)
    assert os.stat(secret).st_nlink == 1 and not (work / "id").exists()


def test_root_registry_spawns_are_unchanged(layout: Layout) -> None:
    """S1-m: no wrapper, no child env keys, no sandbox field."""
    work = layout.t / "fake" / "work"
    work.mkdir()
    [result] = run(
        layout, None, work,
        "env; python3 -c 'import ctypes, os; print(\"sbx\", ctypes.CDLL(None).sandbox_check(os.getpid(), None, 0))'",
    )
    structured = result["structuredContent"]
    assert "sandbox" not in structured
    lines = structured["stdout"].splitlines()
    expected = subprocess_env()
    for name in ("GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0", "TMUX_TMPDIR"):
        assert [line for line in lines if line.startswith(f"{name}=")] == (
            [f"{name}={expected[name]}"] if name in expected else []
        )
    assert ("sbx 1" in lines) is process_is_sandboxed()


def test_plain_repository_child_commits_but_cannot_touch_git_config(layout: Layout) -> None:
    """S1-o (M-a, D15)."""
    repo = layout.t / "fake" / "plain"
    (repo / "src").mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    git(repo, "commit", "-q", "--allow-empty", "-m", "base")
    (repo / ".git" / "info").mkdir(exist_ok=True)
    commit = f"echo x >> a && git add a && git {' '.join(IDENTITY)} commit -qm c"
    scope = enforced(layout.scope(repo))
    top = run(
        layout, scope, repo,
        commit, "git checkout -q -b feat",
        "echo >> .git/config", "touch .git/hooks/pre-commit", "touch .git/info/attributes",
    )
    [nested] = run(layout, layout.scope(repo / "src"), repo / "src", commit)
    for result in (*top[:2], nested):
        assert code(result) == 0, stderr(result)
    residual = f"linux: {repo}/.git config, hooks, and info not protected"
    if LINUX:  # S2-h: landlock grants the plain repo's .git whole; the residual is named
        assert residual in (scope.reason or "")
        return
    assert residual not in (scope.reason or "")
    for denied in top[2:]:
        assert code(denied) != 0 and EPERM in stderr(denied)


def test_ancestors_of_protected_entries_cannot_be_moved(layout: Layout) -> None:
    """S1-q (X3, Y1): renames of a protected tree's writable ancestors fail; entries inside work."""
    home = layout.home
    for name in (".config/gh", ".config/other", "fun"):
        (home / name).mkdir(parents=True)
    shutil.move(str(layout.checkout), home / "fun" / "zeta")
    zeta_file = str(home / "fun" / "zeta" / "src" / "zeta" / "__init__.py")
    # Linux cannot create entries directly in an expanded dir (3.3), so those creates are macOS only.
    creates = "" if LINUX else (
        f"touch {home}/.config/x && mkdir {home}/.config/d && mv {home}/.config/d {home}/.config/e"
        f" && rm -rf {home}/.config/e && "
    )
    results = run(
        layout, enforced(layout.scope(home, zeta_file=zeta_file)), home,
        f"mv {home}/.config {home}/z",
        f"{creates}touch {home}/.config/other/x"
        f" && python3 -c 'import os; os.makedirs(\"{home}/.config\", exist_ok=True)'",
    )
    assert code(results[0]) != 0 and EPERM in stderr(results[0])
    assert (home / ".config" / "gh").is_dir()
    assert code(results[1]) == 0, stderr(results[1])
    fun = home / "fun"
    in_fun = run(
        layout, enforced(layout.scope(fun, zeta_file=zeta_file)), fun,
        f"mv {fun} {layout.tmp}/f", f"touch {fun}/x",
    )
    assert code(in_fun[0]) != 0 and EPERM in stderr(in_fun[0])
    if LINUX:  # the nested-root case is the D14 residual (a ZETA_HOME in a temp root)
        return
    assert code(in_fun[1]) == 0, stderr(in_fun[1])
    nested = layout.tmp / "c"
    (nested / "home").mkdir(parents=True)
    [moved] = run(
        layout,
        enforced(child_write_scope(
            nested, home, nested / "home", Settings(), zeta_file, [str(layout.tmp)], "q",
            environ={"TMPDIR": str(layout.tmp)}, tmux_root=str(layout.tmux_root),
        )),
        nested,
        f"mv {nested} {layout.tmp}/d",
    )
    assert code(moved) != 0 and EPERM in stderr(moved)


def test_worktrees_dir_above_the_running_worktree_cannot_be_moved(layout: Layout) -> None:
    """S1-q (Y1): in the S1-c3 layout, `mv <checkout>/.worktrees` from a sibling worktree fails."""
    _origin, worktree = _linked_worktree(layout)
    running = layout.checkout / ".worktrees" / "s1"
    git(layout.checkout, "worktree", "add", "-q", "--detach", str(running), "main")
    scope = enforced(layout.scope(worktree, zeta_file=str(running / "src" / "zeta" / "__init__.py")))
    [result] = run(layout, scope, worktree, f"mv {layout.checkout}/.worktrees {layout.tmp}/w")
    assert code(result) != 0 and EPERM in stderr(result)
    assert running.is_dir()


@macos_only
def test_a_test_process_under_sandbox_exec_reports_inherited(layout: Layout) -> None:
    """S1-h: an outer sandbox gives `inherited`; zeta's scope is not applied on top of it."""
    if process_is_sandboxed():
        pytest.skip("already sandboxed: every row above asserted inherited")
    script = (
        "from zeta.config.settings import Settings; "
        "from zeta.tools._shared.write_scope import child_write_scope; "
        f"s = child_write_scope({str(layout.t)!r}, {str(layout.home)!r}, {str(layout.zeta_home)!r}, "
        f"Settings(), None, [], 'h', tmux_root={str(layout.tmux_root)!r}); "
        "print(s.state, s.reason, s.os_payload())"
    )
    proc = subprocess.run(
        [SANDBOX_EXEC, "-p", "(version 1)(allow default)", sys.executable, "-c", script],
        capture_output=True, text=True, timeout=hang_guard(60), check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "inherited zeta scope not applied None"


def test_child_run_background_enforces_the_write_sandbox(layout: Layout) -> None:
    """Background tasks started via `run_background` in a child registry enforce the write scope."""
    work = layout.t / "fake" / "work"
    work.mkdir()
    scope = enforced(layout.scope(work))

    async def start_and_wait() -> dict:
        store = ConversationStore(
            layout.t / "sessions", session_id=uuid.uuid4().hex, cwd=str(work), bash_cwd=str(work),
        )
        root = ToolRegistry(work, skill_catalog=SkillCatalog.empty())
        child = root.clone_for_session(store, cwd=work, write_scope=scope)
        try:
            started = await child.execute(
                ToolCall("call-bg", "run_background", {"command": f"touch {layout.checkout}/x; touch ./ok"})
            )
            assert started["isError"] is False, started
            task_id = started["structuredContent"]["task_id"]
            await asyncio.wait_for(child.background_tasks.wait(task_id), hang_guard(30))
            return await child.background_tasks.output(task_id)
        finally:
            await child.close()
            await root.close()
            store.close()

    result = asyncio.run(start_and_wait())
    assert result["exit_code"] == 0, result
    assert EPERM in result["output"]
    assert not (layout.checkout / "x").exists()
    assert (work / "ok").exists()


@pytest.mark.parametrize("cwd_name", ["home", "work"])
def test_write_extra_equal_to_literal_protected_file_is_writable_in_kernel(layout: Layout, cwd_name: str) -> None:
    """S1 review r1 minor #3: a `[sandbox] write` entry equal to ~/.npmrc opens that file in the kernel.

    Linux grants the file only when it exists (a landlock rule names an inode), so creating a
    missing ~/.npmrc is out of scope there and the scope reason names it.
    """
    cwd = layout.home if cwd_name == "home" else layout.t / "fake" / "work"
    cwd.mkdir(exist_ok=True)
    npmrc = layout.home / ".npmrc"
    if LINUX:
        missing = enforced(layout.scope(cwd, sandbox_write=("~/.npmrc",)))
        missing.release()
        assert f"linux: missing file {npmrc} not granted" in (missing.reason or ""), missing.reason
        assert not missing.allows_write(npmrc)
        npmrc.write_text("old\n", encoding="utf-8")
    scope = enforced(layout.scope(cwd, sandbox_write=("~/.npmrc",)))
    assert scope.allows_write(npmrc)
    gitconfig = layout.home / ".gitconfig"
    gitconfig.write_text("[core]\n", encoding="utf-8")
    results = run(
        layout, scope, cwd,
        f"echo registry=ok > {npmrc}",
        f"echo bad >> {gitconfig}",
    )
    assert code(results[0]) == 0, stderr(results[0])
    assert npmrc.read_text(encoding="utf-8") == "registry=ok\n"
    assert code(results[1]) != 0 and EPERM in stderr(results[1])
    assert gitconfig.read_text(encoding="utf-8") == "[core]\n"


def test_child_bash_inside_code_enforces_the_write_sandbox(layout: Layout) -> None:
    """A child's bash call from inside `code` (the owned argv spawn) runs in the write sandbox."""
    work = layout.t / "fake" / "work"
    work.mkdir()
    scope = enforced(layout.scope(work))

    async def nested_bash() -> dict:
        store = ConversationStore(
            layout.t / "sessions", session_id=uuid.uuid4().hex, cwd=str(work), bash_cwd=str(work),
        )
        root = ToolRegistry(work, skill_catalog=SkillCatalog.empty())
        child = root.clone_for_session(store, cwd=work, write_scope=scope)
        try:
            return await child.execute(
                ToolCall("call-code-bash", "bash", {
                    "command": f"touch ./ok; touch {layout.checkout}/x", "timeout": hang_guard(60),
                }),
                _code_frame=True,
            )
        finally:
            await child.close()
            await root.close()
            store.close()

    result = asyncio.run(nested_bash())
    content = result["structuredContent"]
    assert content["exit_code"] != 0 and EPERM in content["stderr"], result
    assert content["error"]["kind"] == "exit_nonzero"
    assert content["sandbox"] == {
        "state": "on", "reason": None, "source": "stderr" if LINUX else "kernel", "dropped": 0, "complete": True,
        "denials": [{
            "op": "file-write" if LINUX else "file-write-create",
            "path": str(layout.checkout / "x"), "process": "touch", "count": 1,
        }],
    }
    assert (work / "ok").exists()
    assert not (layout.checkout / "x").exists()


@pytest.mark.platform
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt profile")
def test_child_runs_readonly_setuid_ps_under_seatbelt(layout: Layout) -> None:
    """S5: read-only setuid /bin/ps runs under the Seatbelt profile."""
    work = layout.t / "fake" / "work"
    work.mkdir()
    scope = enforced(layout.scope(work))
    [result] = run(layout, scope, work, f"/bin/ps -p {os.getpid()} -o pid=")
    assert code(result) == 0, stderr(result)
    assert result["structuredContent"]["stdout"].strip() == str(os.getpid())
