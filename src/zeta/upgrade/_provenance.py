"""Verify a fenced editable launch once; never infer actual build at receipt read time."""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from importlib.machinery import NamespaceLoader, SourceFileLoader
from pathlib import Path

import zeta


@dataclass(frozen=True, slots=True)
class Build:
    sha: str
    origin: str
    executable: str

    def __post_init__(self):
        if not isinstance(self.sha, str) or not re.fullmatch(r"[0-9a-f]{40}", self.sha):
            raise ValueError("upgrade needs an exact Git SHA")
        for value in (self.origin, self.executable):
            if not isinstance(value, str) or not value.startswith("/") or "\0" in value or len(value) > 4096:
                raise ValueError("invalid build location")


def process_identity() -> tuple[int, str]:
    pid = os.getpid()
    return pid, birth_of(pid)


def birth_of(pid: int) -> str:
    """Start identity of `pid`; it survives exec, so a parked host keeps it."""
    from zeta.subscription_proxy.status import _start_identity

    birth = _start_identity(pid).decode("ascii")
    if sys.platform == "linux":
        birth = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip() + ":" + birth
    return birth


def _executable() -> str:
    if sys.platform == "linux":
        path = os.readlink("/proc/self/exe")
    elif sys.platform == "darwin":
        call = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pidpath
        call.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
        call.restype = ctypes.c_int
        buffer = ctypes.create_string_buffer(4096)
        if not 0 < call(os.getpid(), buffer, len(buffer)) < len(buffer):
            raise OSError("cannot identify upgrade process executable")
        path = os.fsdecode(buffer.value)
    else:
        raise ValueError("unsupported upgrade launch platform")
    return str(Path(path).resolve(strict=True))


# Git must compare file contents itself: no fsmonitor, untracked cache, or stat shortcut.
_EXACT = ("-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false", "-c", "core.ignoreStat=false",
          "-c", "core.checkStat=default", "-c", "core.trustctime=true")


def _git(checkout: Path, *args: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        ["/usr/bin/git", "--no-replace-objects", "--no-optional-locks", *_EXACT, "-C", str(checkout), *args],
        env={"PATH": "/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull},
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )


def _output(git: subprocess.Popen[bytes]) -> bytes:
    with git:
        try:
            out, _ = git.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            git.kill()
            raise
    if git.returncode:
        raise subprocess.CalledProcessError(git.returncode, git.args)
    return out


def _verify_tree(checkout: Path) -> str:
    """The HEAD commit whose `src/zeta` the checkout holds exactly.

    A clean `git status` is the same proof as hashing every file: Git compares
    the content of each file whose stat changed, so this reads no source itself.
    The index entries must be plain files that Git checks (no assume-unchanged or
    skip-worktree bit), and nothing untracked or ignored may sit in the package
    but bytecode caches.
    """
    # Both run at once: each Git start costs about as much as its work.
    index = _git(checkout, "ls-files", "-z", "--stage", "-v", "--", "src/zeta")
    try:
        status = _output(_git(checkout, "status", "--porcelain=v2", "-z", "--branch", "--untracked-files=all",
                              "--ignored=matching", "--", "src/zeta"))
    finally:
        entries = _output(index)
    tracked = False
    for row in entries.split(b"\0")[:-1]:
        meta, name = row.split(b"\t", 1)
        tag, mode, _digest, stage = meta.split()
        if (tag != b"H" or mode not in {b"100644", b"100755"} or stage != b"0"
                or name.endswith((b".pyc", b".so", b".pyd"))):
            raise ValueError("unverified package entry")
        tracked = tracked or name == b"src/zeta/__init__.py"
    if not tracked:
        raise ValueError("package is not tracked")
    sha = None
    for row in status.split(b"\0")[:-1]:
        if row.startswith(b"# branch.oid "):
            sha = row.removeprefix(b"# branch.oid ").decode("ascii")
        elif row.startswith(b"# "):
            continue
        # Bytecode caches are derived: the interpreter checks each against its
        # verified source's size and mtime, so they are not part of the build.
        elif not (row.startswith((b"? ", b"! ")) and b"/__pycache__/" in row):
            raise ValueError("dirty package source")
    if sha is None:
        raise ValueError("no HEAD commit")
    return sha


def verify_build() -> Build:
    """For the trusted entry seam, before host imports, under the install fence.

    The launcher must not redirect the bytecode cache, and must hold the source
    stable through host import. No caller supplies a SHA. Launcher admission,
    import-environment isolation and exec are not done here.
    """
    if sys.pycache_prefix is not None:
        raise ValueError("launch must not redirect the bytecode cache")
    init = Path(zeta.__file__)
    package = init.parent
    if init != init.resolve(strict=True) or list(zeta.__path__) != [str(package)]:
        raise ValueError("unsupported import origin")
    checkout = package.parents[1]
    if package != checkout / "src" / "zeta" or not (checkout / ".git").exists():
        raise ValueError("not an editable Git install")
    for name, module in tuple(sys.modules.items()):
        if name != "zeta" and not name.startswith("zeta."):
            continue
        if name == "zeta.cli.main" or name.startswith(("zeta.runtime", "zeta.server", "zeta.tui")):
            raise ValueError("launch verification is too late")
        spec = getattr(module, "__spec__", None)
        relative = Path(*name.split(".")[1:])
        if spec is not None and type(spec.loader) is NamespaceLoader:
            if spec.origin is not None or list(module.__path__) != [str(package / relative)]:
                raise ValueError("namespace package overlay")
            continue
        if spec is None or type(spec.loader) is not SourceFileLoader:
            raise ValueError("unsupported package loader")
        source = Path(spec.origin)
        if source not in {package / relative.with_suffix(".py") if relative.parts else init,
                          package / relative / "__init__.py"}:
            raise ValueError("preloaded package overlay")
        if spec.submodule_search_locations is not None and list(module.__path__) != [str(source.parent)]:
            raise ValueError("package path overlay")
    return Build(_verify_tree(checkout), str(init), _executable())
