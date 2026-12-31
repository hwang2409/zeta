"""The Linux child write scope (ZETA-620 S2): landlock grants, expansion, residuals, the cap.

These rows build the scope with ``platform="linux"`` and a faked landlock ABI, so they run
on every OS; ``tests/test_child_write_landlock.py`` applies the grants to a real kernel.
"""

from __future__ import annotations

import errno
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.support.child_sandbox import Layout, git, make_checkout, make_layout
from zeta.config.settings import Settings
from zeta.core.process import os_sandbox
from zeta.tools._shared.write_scope import ChildWriteScope, child_write_scope

REFER, TRUNCATE, IOCTL_DEV = 1 << 13, 1 << 14, 1 << 15


@pytest.fixture
def abi(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[int, int]]]:
    """The faked ``landlock_create_ruleset`` version result: (ABI or -1, errno)."""

    result = [(3, 0)]
    # test-contract: seam the kernel's landlock version syscall; the rows check the scope decision.
    monkeypatch.setattr(os_sandbox, "_ruleset_version", lambda: result[0])
    os_sandbox.landlock_abi.cache_clear()
    try:
        yield result
    finally:
        os_sandbox.landlock_abi.cache_clear()


@pytest.fixture
def layout(tmp_path: Path, abi: list[tuple[int, int]]) -> Layout:
    return make_layout(tmp_path)


def scope(
    layout: Layout, cwd: Path, *, zeta_file: str | None = None, settings: Settings | None = None,
    temp_roots: list[str] | None = None, zeta_home: Path | None = None, home: Path | None = None,
) -> ChildWriteScope:
    layout.tmux_root.mkdir(exist_ok=True)
    built = child_write_scope(
        cwd, home or layout.home, zeta_home or layout.zeta_home, settings or Settings(),
        layout.zeta_file if zeta_file is None else zeta_file,
        [str(layout.tmp)] if temp_roots is None else temp_roots, "child-session",
        environ={"TMPDIR": str(layout.tmp)}, platform="linux", tmux_root=str(layout.tmux_root),
    )
    built.release()
    return built


def grants(built: ChildWriteScope) -> tuple[str, ...]:
    assert built.state == "on" and built.landlock is not None, built.reason
    return built.landlock.grants


def linked_worktree(layout: Layout, name: str) -> Path:
    path = layout.checkout / ".worktrees" / name
    git(layout.checkout, "worktree", "add", "-q", "--detach", str(path), "main")
    return path


@pytest.mark.parametrize(
    ("result", "reason"),
    [
        ((1, 0), "landlock abi 1"),
        ((-1, errno.ENOSYS), "no landlock (ENOSYS)"),
        ((-1, errno.EOPNOTSUPP), f"no landlock ({errno.errorcode[errno.EOPNOTSUPP]})"),
    ],
)
def test_a_kernel_without_landlock_abi_2_is_unavailable(
    layout: Layout, abi: list[tuple[int, int]], result: tuple[int, int], reason: str
) -> None:
    """S2-b (M6, D4): ABI 1 cannot handle REFER, so the child runs unsandboxed and says why."""
    abi[0] = result
    built = scope(layout, layout.t)
    assert (built.state, built.reason) == ("unavailable", reason)
    assert built.os_payload() is None
    assert built.model_line() == f"zeta sandbox: unavailable ({reason}); writes are not restricted."


@pytest.mark.parametrize(("version", "truncate", "ioctl"), [(2, False, False), (3, True, False), (5, True, True)])
def test_every_root_grants_every_handled_write_right(
    layout: Layout, abi: list[tuple[int, int]], version: int, truncate: bool, ioctl: bool
) -> None:
    """M6: REFER always, TRUNCATE from ABI 3, IOCTL_DEV from ABI 5; reads and exec are never handled."""
    abi[0] = (version, 0)
    payload = scope(layout, layout.t).os_payload()
    assert isinstance(payload, os_sandbox.LandlockSandbox)
    argv, (rights, file_rights, granted) = payload.launch(("/bin/sh", "sh", "-c", "true"))
    assert argv == ("/bin/sh", "sh", "-c", "true")
    assert rights & REFER and bool(rights & TRUNCATE) is truncate and bool(rights & IOCTL_DEV) is ioctl
    assert rights & 0b1101 == 0  # EXECUTE, READ_FILE, READ_DIR
    assert file_rights == rights & (2 | TRUNCATE | IOCTL_DEV)
    assert granted == list(payload.grants)


def test_a_root_that_holds_a_protected_entry_is_expanded_to_any_depth(layout: Layout) -> None:
    """S2-e (M6): cwd = $HOME with protected <home>/a/b/c; every dir on the way is expanded."""
    home = layout.home
    checkout = make_checkout(home / "a" / "b" / "c")
    (home / "a" / "x").mkdir()
    (home / "a" / "b" / "y").write_text("")
    (home / "notes.txt").write_text("")
    (home / ".ssh" / "known_hosts").write_text("")
    built = scope(layout, home, zeta_file=str(checkout / "src" / "zeta" / "__init__.py"))
    granted = grants(built)
    for path in (home / "a" / "x", home / "a" / "b" / "y", home / "notes.txt", layout.zeta_home / "scratch"):
        assert str(path) in granted
    for path in (home, home / "a", home / "a" / "b", checkout, home / ".ssh", layout.zeta_home):
        assert str(path) not in granted
    assert built.allows_write(home / "a" / "x" / "f") and built.allows_write(home / "a" / "b" / "y")
    assert not built.allows_write(checkout / "f") and not built.allows_write(home / "a" / "new")
    assert not built.allows_write(home / ".ssh" / "id") and not built.allows_write(home / ".gitconfig")
    assert not built.allows_write(home / ".ssh" / "known_hosts") and str(checkout / "src") not in granted
    assert built.reason is None


def test_temp_roots_are_one_grant_whatever_they_hold(layout: Layout) -> None:
    """S2-g (N4, D14): a temp root is never expanded, so its entry count does not move the rule count."""
    before = grants(scope(layout, layout.t / "fake"))
    for index in range(600):
        (layout.tmp / f"entry-{index}").mkdir()
    after = grants(scope(layout, layout.t / "fake"))
    assert after == before and str(layout.tmp) in after


def test_protected_entries_in_a_temp_root_are_a_named_residual(layout: Layout) -> None:
    """S2-j (X2): a ZETA_HOME and a checkout in a temp root stay writable on Linux; `reason` says so."""
    zeta_home = layout.tmp / "home" / ".zeta"
    (zeta_home / "sessions").mkdir(parents=True)
    checkout = make_checkout(layout.tmp / "checkout")
    built = scope(layout, layout.t / "fake", zeta_home=zeta_home, zeta_file=str(checkout / "src" / "zeta" / "__init__.py"))
    assert f"linux: {zeta_home} inside temp root {layout.tmp} not protected" in built.reason
    assert f"linux: {checkout} inside temp root {layout.tmp} not protected" in built.reason
    assert f"{checkout}/.git" not in built.reason  # named once, at the top of the tree
    assert built.allows_write(zeta_home / "sessions" / "x")


def test_the_running_worktree_is_a_named_linux_residual(layout: Layout) -> None:
    """Y2, r5-m2, r5-m3: `.worktrees` is granted whole; the main checkout stays protected."""
    running = linked_worktree(layout, "s1")
    sibling = linked_worktree(layout, "w")
    zeta_file = str(running / "src" / "zeta" / "__init__.py")
    residual = f"linux: running worktree {running} inside {layout.checkout}/.worktrees not protected"
    from_sibling = scope(layout, sibling, zeta_file=zeta_file)
    assert residual in from_sibling.reason
    assert str(layout.checkout / ".worktrees") in grants(from_sibling)
    assert from_sibling.allows_write(running / "x") and from_sibling.allows_write(sibling / "x")
    assert not from_sibling.allows_write(layout.checkout / "x")
    assert not from_sibling.allows_write(layout.checkout / ".git" / "config")
    assert not any(path.endswith("packed-refs") for path in grants(from_sibling))
    in_running = scope(layout, running / "src", zeta_file=zeta_file)
    assert residual in in_running.reason and "cwd not writable" not in in_running.reason
    from_main = scope(layout, layout.checkout / "src", zeta_file=zeta_file)
    assert f"cwd not writable: inside protected {layout.checkout}" in from_main.reason
    assert not from_main.allows_write(layout.checkout / "src" / "x")


def test_zeta_owned_roots_are_created_and_a_missing_extra_is_named(layout: Layout) -> None:
    """S2-k (m1): a landlock rule needs an existing dir; zeta makes its own, skips the rest."""
    repo = make_checkout(layout.t / "fake" / "repo")
    worktree = layout.t / "fake" / "wt"
    git(repo, "worktree", "add", "-q", "--detach", str(worktree), "main")
    missing = layout.t / "fake" / "missing-extra"
    built = scope(layout, worktree, settings=Settings(sandbox_write=(str(missing),)))
    common = repo / ".git"
    for owned in (common / "merge-gate", common / "worktree-receipts", repo / ".worktrees"):
        assert owned.is_dir() and str(owned) in grants(built)
    assert f"linux: missing root {missing} not granted" in built.reason
    assert not missing.exists()


def test_a_plain_repository_git_dir_is_granted_whole(layout: Layout) -> None:
    """S2-h (D15): config, hooks, and info cannot be kept out of a granted .git; `reason` names it."""
    repo = layout.t / "fake" / "plain"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    built = scope(layout, repo)
    assert built.allows_write(repo / ".git" / "config") and built.allows_write(repo / "a")
    assert f"linux: {repo}/.git config, hooks, and info not protected" in built.reason


def test_a_cwd_too_wide_to_expand_is_unavailable(layout: Layout) -> None:
    """The rule cap (512): a cwd whose expansion needs more rules runs unsandboxed and says so."""
    home = layout.home
    for index in range(520):
        (home / f"entry-{index}").write_text("")
    built = scope(layout, home)
    assert (built.state, built.reason) == ("unavailable", "cwd too wide")
    assert built.tmux_dir is None


def test_a_root_cwd_never_grants_the_whole_filesystem(layout: Layout) -> None:
    """cwd = / must expand around protected trees rather than granting / whole."""
    built = scope(layout, Path("/"))
    if built.state == "on":
        assert built.reason is None
        assert built.landlock is not None and "/" not in built.landlock.grants
    else:
        assert (built.state, built.reason) == ("unavailable", "cwd too wide")
        assert built.landlock is None
    assert not built.allows_write(layout.zeta_home / "sessions" / "x")
    assert not built.allows_write(layout.home / ".ssh" / "id")
    assert not built.allows_write(layout.checkout / "x")
    assert os_sandbox.LandlockSandbox(("/",), 0).allows(str(layout.zeta_home / "sessions" / "x"))
