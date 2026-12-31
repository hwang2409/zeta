"""The child write scope's rules, without the kernel (ZETA-620 S1-c, S1-c3 unit part).

The darwin rules run on every OS: the tests stand in for ``sandbox-exec`` and the
nested-sandbox probe, so Linux CI checks the same "most specific wins" decisions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tests.support.child_sandbox import Layout, git, make_layout
from zeta.config.settings import Settings
from zeta.tools._shared import sandbox
from zeta.tools._shared.sandbox import ChildWriteScope, child_write_scope


@pytest.fixture
def layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Layout:
    # test-contract: seam the kernel probes; these rows check the scope decision only.
    monkeypatch.setattr(sandbox, "SANDBOX_EXEC", sys.executable)
    monkeypatch.setattr(sandbox, "process_is_sandboxed", lambda: False)
    return make_layout(tmp_path)


def scope(
    layout: Layout, cwd: Path, *, zeta_file: str | None = None, environ: dict[str, str] | None = None,
    settings: Settings | None = None, temp_roots: list[str] | None = None, home: Path | None = None,
    zeta_home: Path | None = None,
) -> ChildWriteScope:
    layout.tmux_root.mkdir(exist_ok=True)
    built = child_write_scope(
        cwd, home or layout.home, zeta_home or layout.zeta_home, settings or Settings(),
        layout.zeta_file if zeta_file is None else zeta_file,
        [str(layout.tmp)] if temp_roots is None else temp_roots, "child-session",
        environ={"TMPDIR": str(layout.tmp)} if environ is None else environ,
        platform="darwin", tmux_root=str(layout.tmux_root),
    )
    built.release()
    return built


def linked_worktree(layout: Layout, name: str = "w") -> Path:
    path = layout.checkout / ".worktrees" / name
    git(layout.checkout, "worktree", "add", "-q", "--detach", str(path), "main")
    return path


def test_most_specific_entry_wins(layout: Layout) -> None:
    """S1-c: a root inside a protected entry, a protected entry inside a root, equal paths."""
    zeta_home, home = layout.zeta_home, layout.home
    (home / ".config" / "gh").mkdir(parents=True)
    built = scope(layout, home, settings=Settings(sandbox_write=(str(home / ".config" / "gh"),)))
    assert built.state == "on"
    assert built.allows_write(zeta_home / "scratch" / "lane.md")  # root in a protected entry
    assert not built.allows_write(zeta_home / "sessions" / "s")
    assert built.allows_write(home / "notes.txt")  # cwd = $HOME is a root
    assert not built.allows_write(home / ".ssh" / "id")  # protected in a root
    assert not built.allows_write(home / ".gitconfig")
    assert built.allows_write(home / ".config" / "gh" / "hosts.yml")  # equal path: the extra wins
    assert str(home) in built.ancestors  # the home dir itself cannot be renamed (r5-m1)
    refused = scope(layout, home, settings=Settings(sandbox_write=(str(zeta_home / "sessions" / "x"),)))
    assert not refused.allows_write(zeta_home / "sessions" / "x")
    assert f"write extra {zeta_home / 'sessions' / 'x'} refused" in refused.reason


def test_write_extra_equal_to_literal_protected_file_opens_it(layout: Layout) -> None:
    """S1 review r1 minor #3 (design 4.1/m6): an extra equal to ~/.npmrc opens it."""
    home = layout.home
    built = scope(layout, home, settings=Settings(sandbox_write=("~/.npmrc",)))
    assert built.state == "on"
    assert built.allows_write(home / ".npmrc")
    assert not built.allows_write(home / ".gitconfig")
    assert not built.allows_write(home / ".netrc")
    payload = built.os_payload()
    assert payload is not None
    npmrc = str(home / ".npmrc")
    assert any(layer.allow and npmrc in layer.literals for layer in payload.layers)
    assert not any((not layer.allow) and npmrc in layer.literals for layer in payload.layers)


def test_too_deep_nesting_is_unavailable(layout: Layout) -> None:
    """S1-c: five alternating levels give `unavailable (scope too deep)`."""
    zeta_home = layout.tmp / "z"
    home = zeta_home / "scratch" / "h"
    (home / ".ssh" / "k").mkdir(parents=True)
    built = scope(
        layout, layout.tmp, home=home, zeta_home=zeta_home,
        settings=Settings(sandbox_write=(str(home / ".ssh" / "k"),)),
    )
    assert (built.state, built.reason) == ("unavailable", "scope too deep")


@pytest.mark.parametrize("relative", ["checkout/src", "checkout", "home/.zeta/agents", "home/.zeta/projects/p1"])
def test_a_cwd_inside_a_protected_entry_gets_no_root(layout: Layout, relative: str) -> None:
    """S1-c (N3): the cwd root is dropped and the reason names the protected entry."""
    cwd = layout.t / "fake" / relative
    cwd.mkdir(parents=True, exist_ok=True)
    built = scope(layout, cwd)
    entry = layout.checkout if relative.startswith("checkout") else layout.zeta_home
    assert not built.allows_write(cwd / "x")
    assert f"cwd not writable: inside protected {entry}" in built.reason
    assert f"use a worktree under {layout.checkout}/.worktrees/ for writes" in built.model_line()


def test_kept_cwd_roots_and_a_protected_tmpdir(layout: Layout) -> None:
    """S1-c (N3): a sibling worktree and scratch keep the cwd root; TMPDIR in sessions is dropped."""
    worktree = linked_worktree(layout)
    (worktree / "src").mkdir(exist_ok=True)
    (layout.zeta_home / "scratch" / "x").mkdir()
    for cwd in (worktree / "src", layout.zeta_home / "scratch" / "x"):
        built = scope(layout, cwd)
        assert built.allows_write(cwd / "f") and built.reason is None
    sessions = layout.zeta_home / "sessions"
    built = scope(layout, layout.tmp, environ={"TMPDIR": str(sessions)}, temp_roots=[])
    assert not built.allows_write(sessions / "f")
    assert f"$TMPDIR not writable: inside protected {layout.zeta_home}" in built.reason


def test_zeta_running_from_a_linked_worktree(layout: Layout) -> None:
    """S1-c3 (X1): the main checkout and the running worktree are protected, siblings are not."""
    running = linked_worktree(layout, "s1")
    sibling = linked_worktree(layout)
    zeta_file = str(running / "src" / "zeta" / "__init__.py")
    src = layout.checkout / "src"
    built = scope(layout, src, zeta_file=zeta_file)
    # From a sibling worktree, `.worktrees` is a layer-3 root, so the running worktree is layer 4.
    from_sibling = scope(layout, sibling, zeta_file=zeta_file)
    layer_of = {entry.path: number for number, layer in enumerate(from_sibling.layers, 1) for entry in layer}
    assert layer_of[str(layout.checkout)] == 2
    assert layer_of[str(running)] == 4
    assert not built.allows_write(running / "x") and not from_sibling.allows_write(running / "x")
    assert not built.allows_write(src / "x")
    assert not built.allows_write(layout.checkout / ".git" / "HEAD")  # no D15 <common> root
    assert f"cwd not writable: inside protected {layout.checkout}" in built.reason
    assert not scope(layout, running / "src", zeta_file=zeta_file).allows_write(running / "src" / "x")
    assert scope(layout, sibling, zeta_file=zeta_file).allows_write(sibling / "x")
    outside = layout.t / "wheel" / "zeta" / "__init__.py"
    outside.parent.mkdir(parents=True)
    outside.write_text("")
    plain = scope(layout, sibling, zeta_file=str(outside))
    assert str(running) not in {entry.path for entry in plain.entries if not entry.allow}
    assert str(layout.checkout) not in {entry.path for entry in plain.entries if not entry.allow}


def test_transient_git_failure_is_reported_and_not_cached(
    layout: Layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient git failure in `_zeta_checkout` is reported in reason and retried on the next scope."""
    from zeta import worktrees

    real_git = worktrees.git
    calls = 0

    def flaky_git(cwd: Path, *args: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise worktrees.Refused("git rev-parse timed out after 120s")
        return real_git(cwd, *args)

    monkeypatch.setattr(worktrees, "git", flaky_git)
    first = scope(layout, layout.checkout)
    assert first.allows_write(layout.checkout / "x")
    assert "zeta checkout not found: git rev-parse timed out after 120s" in (first.reason or "")

    second = scope(layout, layout.checkout)
    assert not second.allows_write(layout.checkout / "x")
    assert "zeta checkout not found" not in (second.reason or "")


@pytest.mark.parametrize(
    ("platform", "children", "expected"),
    [
        ("linux", True, ("unavailable", "linux support not shipped")),
        ("darwin", False, ("off", None)),
        ("win32", True, ("unavailable", "win32 not supported")),
    ],
)
def test_states_without_enforcement(layout: Layout, platform: str, children: bool, expected: tuple) -> None:
    built = child_write_scope(
        layout.checkout, layout.home, layout.zeta_home, Settings(sandbox_children=children),
        layout.zeta_file, [], "k", platform=platform,
    )
    assert (built.state, built.reason) == expected
    assert built.os_payload() is None
    assert built.model_line() == f"zeta sandbox: {expected[0]}" + (
        f" ({expected[1]})" if expected[1] else ""
    ) + "; writes are not restricted."


def test_sandbox_settings_parse(tmp_path: Path) -> None:
    from zeta.config.settings import load_settings

    (tmp_path / "settings.toml").write_text('[sandbox]\nchildren = false\nwrite = ["~/data", "rel", "/abs"]\n')
    loaded = load_settings(home=tmp_path)
    assert loaded.settings.sandbox_children is False
    assert loaded.settings.sandbox_write == ("~/data", "/abs")
    assert any("sandbox.write entry 'rel'" in notice for notice in loaded.notices)
