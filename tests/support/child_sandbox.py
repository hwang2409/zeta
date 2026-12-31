"""A fake home, zeta home, and zeta checkout for child write-sandbox tests.

Every fake lives in ``<t>/fake`` and the only temp root is ``<t>/tmp``, so the rows
do not depend on the host's temp dirs (and run unchanged where a temp root is
granted whole).
"""

from __future__ import annotations

import subprocess
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from zeta.config.settings import Settings
from zeta.core.store import ConversationStore
from zeta.protocol.types import ToolCall
from zeta.skills import SkillCatalog
from zeta.tools._shared.write_scope import ChildWriteScope, child_write_scope
from zeta.tools.registry import ToolRegistry

GUARD = 60
IDENTITY = ("-c", "user.name=sandbox-test", "-c", "user.email=sandbox@example.com")


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *IDENTITY, *args], cwd=cwd, check=True, timeout=GUARD, capture_output=True, text=True
    ).stdout.strip()


def make_checkout(path: Path) -> Path:
    """A git checkout whose ``src/zeta/__init__.py`` stands in for the running zeta."""

    (path / "src" / "zeta").mkdir(parents=True)
    (path / "src" / "zeta" / "__init__.py").write_text("")
    git(path, "init", "-q", "-b", "main")
    git(path, "add", ".")
    git(path, "commit", "-qm", "base")
    return path


@dataclass
class Layout:
    t: Path
    tmp: Path
    home: Path
    zeta_home: Path
    checkout: Path
    zeta_file: str
    settings: Settings = field(default_factory=Settings)

    @property
    def tmux_root(self) -> Path:
        return self.t / "tmuxroot"

    def scope(
        self,
        cwd: Path,
        *,
        zeta_file: str | None = None,
        environ: Mapping[str, str] | None = None,
        **settings: object,
    ) -> ChildWriteScope:
        self.tmux_root.mkdir(exist_ok=True)
        return child_write_scope(
            cwd, self.home, self.zeta_home, Settings(**settings) if settings else self.settings,
            self.zeta_file if zeta_file is None else zeta_file, [str(self.tmp)], "child-session",
            environ={"TMPDIR": str(self.tmp)} if environ is None else environ,
            tmux_root=str(self.tmux_root),
        )


def make_layout(tmp_path: Path) -> Layout:
    t = tmp_path.resolve()
    home = t / "fake" / "home"
    zeta_home = home / ".zeta"
    for directory in (t / "tmp", zeta_home / "sessions", zeta_home / "agents", zeta_home / "scratch", home / ".ssh"):
        directory.mkdir(parents=True)
    (zeta_home / "settings.toml").write_text("")
    checkout = make_checkout(t / "fake" / "checkout")
    return Layout(t, t / "tmp", home, zeta_home, checkout, str(checkout / "src" / "zeta" / "__init__.py"))


async def child_bash(
    sessions: Path, scope: ChildWriteScope | None, cwd: Path, commands: Sequence[str]
) -> list[dict]:
    """Run each command through a child registry's bash tool; return each tool result."""

    store = ConversationStore(sessions, session_id=uuid.uuid4().hex, cwd=str(cwd), bash_cwd=str(cwd))
    root = ToolRegistry(cwd, skill_catalog=SkillCatalog.empty())
    child = root.clone_for_session(store, cwd=cwd, write_scope=scope)
    try:
        return [
            await child.execute(ToolCall(f"call-{index}", "bash", {"command": command, "timeout": GUARD}))
            for index, command in enumerate(commands)
        ]
    finally:
        await child.close()
        await root.close()
        store.close()
