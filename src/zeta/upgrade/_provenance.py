"""Verify a fenced editable launch once; never infer actual build at receipt read time."""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import stat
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


def _git(checkout: Path, *args: str) -> bytes:
    return subprocess.check_output(
        ["/usr/bin/git", "--no-replace-objects", "-C", str(checkout), *args],
        env={"PATH": "/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull},
        stderr=subprocess.DEVNULL, timeout=5,
    )


def _verify_tree(checkout: Path, package: Path, sha: str) -> None:
    tree = {}
    for row in _git(checkout, "ls-tree", "-rz", sha, "--", "src/zeta").split(b"\0")[:-1]:
        meta, name = row.split(b"\t", 1)
        mode, kind, digest = meta.split()
        if mode not in {b"100644", b"100755"} or kind != b"blob":
            raise ValueError("unsupported package entry")
        tree[checkout / os.fsdecode(name)] = digest
    if package / "__init__.py" not in tree:
        raise ValueError("package is not tracked")
    for base, dirs, files in package.walk():
        if any((base / name).is_symlink() for name in dirs):
            raise ValueError("linked package directory")
        # Bytecode caches are derived: the interpreter checks each against its
        # verified source's size and mtime, so they are not part of the build.
        dirs[:] = [name for name in dirs if name != "__pycache__"]
        for name in files:
            path = base / name
            expected = tree.pop(path, None)
            info = path.lstat()
            if (expected is None or not stat.S_ISREG(info.st_mode)
                    or path.suffix in {".pyc", ".so", ".pyd"}):
                raise ValueError("unverified package entry")
            data = path.read_bytes()
            digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest().encode()
            if digest != expected:
                raise ValueError("dirty package source")
    if tree:
        raise ValueError("incomplete package source")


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
    build = Build(_git(checkout, "rev-parse", "--verify", "HEAD^{commit}").decode("ascii").strip(), str(init),
                  _executable())
    _verify_tree(checkout, package, build.sha)
    return build
