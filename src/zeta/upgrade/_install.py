"""The editable Git install an upgrade moves: refs, the source, its tool, and the target worker.

Only the coordinator calls this, under the home upgrade lock. Reads use an
isolated Git environment; `fetch` uses the user's own (remotes, credentials).
The checkout only fast-forwards to the target, or resets back to the exact old
commit on abort; it never carries local edits (a dirty checkout is refused).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

_EPOCH = re.compile(rb"^WRITER_EPOCH: Final = (\d+)\b", re.MULTILINE)
_SHA = re.compile(r"[0-9a-f]{40}")
_DEPENDENCIES = ("pyproject.toml", "uv.lock")
TARGET_REF = "origin/main"


class InstallError(RuntimeError):
    pass


@dataclass(frozen=True)
class Install:
    checkout: Path
    # The interpreter whose environment runs zeta (the tool venv for the installed command).
    python: str = sys.executable
    prefix: Path = Path(sys.prefix)

    @classmethod
    def running(cls) -> Install:
        import zeta

        return cls(Path(zeta.__file__).resolve().parents[2])

    def _git(self, *args: str, isolated: bool = True, timeout: float = 30, detail: bool = True) -> str:
        env = ({"PATH": "/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
               if isolated else {**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        try:
            done = subprocess.run(["git", "-C", str(self.checkout), *args], env=env, capture_output=True,
                                  timeout=timeout, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            if not detail:
                raise InstallError(f"git {args[0]} failed ({type(exc).__name__})") from None
            raise InstallError(f"git {args[0]} failed: {exc}") from None
        if done.returncode != 0:
            lines = done.stderr.decode(errors="replace").strip().splitlines() if detail else []
            raise InstallError(f"git {args[0]} failed" + (f": {lines[-1]}" if lines else f" (exit {done.returncode})"))
        return done.stdout.decode(errors="replace").strip()

    def problem(self) -> str | None:
        """Why this install cannot be upgraded in place, or None."""
        git = self.checkout / ".git"
        if not (self.checkout / "src" / "zeta" / "__init__.py").is_file() or not git.is_dir() or git.is_symlink():
            return "zeta does not run from an editable Git checkout with its own .git directory"
        try:
            if self._git("status", "--porcelain", "--untracked-files=no"):
                return f"{self.checkout} has tracked changes"
            branch = self._git("symbolic-ref", "-q", "--short", "HEAD")
        except InstallError:
            return f"{self.checkout} is not on a branch"
        if branch != TARGET_REF.removeprefix("origin/"):
            return f"{self.checkout} is on branch {branch}, not main"
        return None

    def head(self) -> str:
        return self._git("rev-parse", "--verify", "HEAD^{commit}")

    def resolve(self, ref: str = TARGET_REF) -> str | None:
        try:
            return self._git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
        except InstallError:
            return None

    def fetch(self) -> None:
        # Its stderr can name the remote URL, which plan notes would show to every client.
        self._git("fetch", "--quiet", "origin", isolated=False, timeout=300, detail=False)

    def fast_forwards(self, old: str, target: str) -> bool:
        try:
            self._git("merge-base", "--is-ancestor", old, target)
        except InstallError:
            return False
        return True

    def epoch(self, sha: str) -> int:
        """The storage writer epoch that the build at `sha` writes."""
        source = self._git("show", f"{sha}:src/zeta/storage_format.py").encode()
        match = _EPOCH.search(source)
        if match is None:
            raise InstallError(f"cannot read the storage epoch of {sha[:12]}")
        return int(match[1])

    def dependencies_changed(self, old: str, target: str) -> bool:
        return bool(self._git("diff", "--name-only", old, target, "--", *_DEPENDENCIES))

    def tool_problem(self) -> str | None:
        """Why the dependencies cannot be reinstalled here, or None."""
        if shutil.which("uv") is None:
            return "dependencies changed and `uv` is not on PATH"
        try:
            self._tool_spec()
        except (OSError, ValueError, KeyError, TypeError, tomllib.TOMLDecodeError):
            return "dependencies changed and zeta is not a uv tool install of this checkout"
        return None

    def _tool_spec(self) -> str:
        receipt = tomllib.loads((self.prefix / "uv-receipt.toml").read_text(encoding="utf-8"))
        (requirement,) = [item for item in receipt["tool"]["requirements"] if item["name"] == "zeta"]
        if Path(requirement["editable"]).resolve() != self.checkout:
            raise ValueError("the uv tool installs another checkout")
        extras = requirement.get("extras", [])
        return f"{self.checkout}[{','.join(extras)}]" if extras else str(self.checkout)

    def move(self, old: str, new: str) -> None:
        """Move the branch and source from `old` to `new`: fast-forward, or back to `old` exactly."""
        if self.head() != old:
            raise InstallError(f"{self.checkout} moved during the upgrade")
        if self.fast_forwards(old, new):
            self._git("merge", "--ff-only", "--quiet", new)
        else:
            self._git("reset", "--keep", "--quiet", new)
        if self.head() != new:
            raise InstallError(f"{self.checkout} did not reach {new[:12]}")

    def reinstall_tool(self) -> None:
        uv = shutil.which("uv")
        if uv is None:
            raise InstallError("`uv` is not on PATH")
        try:
            done = subprocess.run([uv, "tool", "install", "--quiet", "--force", "--editable", self._tool_spec()],
                                  capture_output=True, timeout=900, check=False)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
            raise InstallError(f"uv tool install failed: {exc}") from None
        if done.returncode != 0:
            detail = done.stderr.decode(errors="replace").strip().splitlines()
            raise InstallError("uv tool install failed" + (f": {detail[-1]}" if detail else ""))

    def worker(self, home: Path, *, expected_epoch: int, target_epoch: int) -> list[str]:
        """The checkout's current build runs the backup-required storage transaction."""
        entry = ("import sys; sys.path.insert(0, sys.argv.pop(1)); "
                 "from zeta.upgrade._backup import main; raise SystemExit(main(sys.argv[1:]))")
        return [self.python, "-I", "-c", entry, str(self.checkout / "src"), "--home", str(home),
                "--expected-epoch", str(expected_epoch), "--target-epoch", str(target_epoch)]


def is_sha(value: object) -> bool:
    return isinstance(value, str) and _SHA.fullmatch(value) is not None
