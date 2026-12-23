"""Test-session guards: TCC-protected root blocker and live-home write ledger.

Installed automatically via ``PYTHONPATH`` (and ``home_guard.py``) for pytest
processes and their Python descendants. Must remain stdlib-only because
``tests/test_test_environment.py`` copies this file standalone into probe dirs.

Pure-Python TCC guard scope and unavoidable limits:
- Blocks Python filesystem reads, metadata probes, directory scans, and writes
  targeting macOS TCC-protected roots (``/Volumes``, ``/Network``, login-home
  ``Desktop``/``Documents``/``Downloads``/protected ``Library`` subtrees, etc.)
  before the syscall reaches the OS, via ``sys.addaudithook`` plus wrappers on
  non-audited ``os.stat``/``os.lstat``/``os.access``/``os.readlink``.
- Also checks ``executable``, ``cwd``, and path-like arguments at the Python
  subprocess launch boundary (``subprocess.Popen``, ``os.exec``,
  ``os.posix_spawn``, ``os.system``).
- Unavoidable limit: non-Python subprocesses (e.g., ``sh``, ``git``, ``tmux``,
  native binaries) do not load ``sitecustomize.py`` or Python audit hooks; once
  launched with safe arguments/cwd, this guard cannot intercept syscalls those
  processes make internally (such as shell globs, env-expanded paths, or direct
  OS traversals). Python children launched with ``-I``/``-S``/``-E`` or without
  ``tests/`` on ``PYTHONPATH``, raw C-extension/``ctypes`` syscalls, and opaque
  ``dir_fd``-relative lookups also fall outside a pure-Python guard.
"""

from __future__ import annotations

import json
import os
import pwd
import stat
import sys
import threading
from functools import wraps
from pathlib import Path

_LOGIN_HOME_TCC_SUBPATHS = (
    "Desktop",
    "Documents",
    "Downloads",
    "Library/Application Support/AddressBook",
    "Library/Application Support/CallHistoryDB",
    "Library/Application Support/CallHistoryTransactions",
    "Library/Application Support/MobileSync",
    "Library/Application Support/com.apple.TCC",
    "Library/Calendars",
    "Library/CloudStorage",
    "Library/Contacts",
    "Library/Containers",
    "Library/Cookies",
    "Library/Group Containers",
    "Library/HomeKit",
    "Library/Mail",
    "Library/Messages",
    "Library/Mobile Documents",
    "Library/Photos",
    "Library/Reminders",
    "Library/Safari",
    "Pictures/Photos Library.photoslibrary",
)

_SYSTEM_TCC_ROOTS = (
    "/Volumes",
    "/Network",
    "/Library/Application Support/com.apple.TCC",
    "/private/var/db/TCC",
    "/var/db/TCC",
)

_AUDIT_SINGLE_FOLLOW = frozenset({
    "open",
    "os.listdir",
    "os.scandir",
    "os.walk",
    "os.fwalk",
    "os.chdir",
    "os.mkdir",
    "os.rmdir",
    "os.chmod",
    "os.chown",
    "os.chflags",
    "os.truncate",
    "os.utime",
    "os.mkfifo",
    "os.mknod",
    "os.getxattr",
    "os.setxattr",
    "os.removexattr",
    "os.listxattr",
    "glob.glob",
    "glob.glob/2",
    "shutil.rmtree",
})

_AUDIT_PAIR_NOFOLLOW = frozenset({"os.rename", "os.replace"})
_AUDIT_PAIR_SRC_FOLLOW = frozenset({
    "os.link",
    "os.symlink",
    "shutil.copyfile",
    "shutil.copymode",
    "shutil.copystat",
    "shutil.copytree",
    "shutil.move",
})

_CASE_INSENSITIVE = sys.platform == "darwin"
_STATE_ATTR = "_zeta_test_sitecustomize_state"
_GUARD_ACTIVE = threading.local()


def _tcc_guard_enabled() -> bool:
    flag = os.environ.get("ZETA_TEST_TCC_GUARD")
    if flag == "0":
        return False
    return flag == "1" or bool(os.environ.get("ZETA_TEST_LIVE_HOME"))


def _norm_key(path: str) -> str:
    return path.lower() if _CASE_INSENSITIVE else path


def _raw_realpath(path: str, orig_lstat: object, orig_readlink: object) -> str:
    """Resolve symlinks using unwrapped lstat/readlink without re-entering guards."""
    remaining = [part for part in os.path.normpath(path).split("/") if part]
    cur = ""
    expansions = 0
    while remaining:
        part = remaining.pop(0)
        cur = f"{cur}/{part}" if cur != "/" else f"/{part}"
        try:
            st = orig_lstat(cur)  # type: ignore[operator]
        except OSError:
            if remaining:
                cur = f"{cur}/{'/'.join(remaining)}"
            break
        if stat.S_ISLNK(st.st_mode):
            expansions += 1
            if expansions > 40:
                break
            try:
                target = orig_readlink(cur)  # type: ignore[operator]
            except OSError:
                break
            raw_target = (
                target if os.path.isabs(target) else os.path.join(os.path.dirname(cur) or "/", target)
            )
            remaining = [p for p in os.path.normpath(raw_target).split("/") if p] + remaining
            cur = ""
    return cur or "/"


def _compute_blocked_roots(
    extra_raw: str, orig_lstat: object, orig_readlink: object
) -> tuple[tuple[str, str], ...]:
    raw_roots: list[str] = list(_SYSTEM_TCC_ROOTS)
    try:
        pw_dir = pwd.getpwuid(os.getuid()).pw_dir
    except (KeyError, OSError):
        pw_dir = None
    if pw_dir:
        homes = [os.path.normpath(pw_dir)]
        real_home = _raw_realpath(pw_dir, orig_lstat, orig_readlink)
        if real_home and real_home not in homes:
            homes.append(real_home)
        for home in list(homes):
            if home.startswith("/Users/"):
                data_mirror = f"/System/Volumes/Data{home}"
                if data_mirror not in homes:
                    homes.append(data_mirror)
        for home in homes:
            for sub in _LOGIN_HOME_TCC_SUBPATHS:
                raw_roots.append(f"{home.rstrip('/')}/{sub}")
    if extra_raw:
        for entry in extra_raw.split(os.pathsep):
            if entry:
                raw_roots.append(os.path.normpath(entry))

    seen: set[str] = set()
    roots: list[tuple[str, str]] = []
    for root in raw_roots:
        norm = os.path.normpath(root)
        key = _norm_key(norm)
        if key not in seen:
            seen.add(key)
            roots.append((norm, key))
    return tuple(roots)


def _get_state() -> dict[str, object]:
    state = getattr(sys, _STATE_ATTR, None)
    if isinstance(state, dict):
        return state
    state = {
        "installed": False,
        "orig_stat": os.stat,
        "orig_lstat": os.lstat,
        "orig_access": os.access,
        "orig_readlink": os.readlink,
        "roots_extra": None,
        "roots": (),
    }
    setattr(sys, _STATE_ATTR, state)
    return state


def _blocked_roots() -> tuple[tuple[str, str], ...]:
    state = _get_state()
    extra_raw = os.environ.get("ZETA_TEST_TCC_EXTRA_ROOTS", "")
    if state["roots_extra"] != extra_raw:
        state["roots"] = _compute_blocked_roots(
            extra_raw, state["orig_lstat"], state["orig_readlink"]
        )
        state["roots_extra"] = extra_raw
    return state["roots"]  # type: ignore[return-value]


def _match_blocked(norm_abs: str, roots: tuple[tuple[str, str], ...]) -> str | None:
    key = _norm_key(norm_abs)
    for display, root_key in roots:
        if key == root_key or key.startswith(root_key + "/"):
            return display
    return None


def _check_raw_prefixes(raw_abs: str, roots: tuple[tuple[str, str], ...]) -> str | None:
    parts = [part for part in raw_abs.split("/") if part and part != "."]
    if ".." not in parts:
        return None
    cur = ""
    for part in parts:
        if part == "..":
            cur = os.path.dirname(cur) if cur else "/"
        else:
            cur = f"{cur}/{part}" if cur != "/" else f"/{part}"
        if matched := _match_blocked(cur, roots):
            return matched
    return None


def _coerce_path_text(candidate: object) -> str | None:
    if candidate is None or isinstance(candidate, int):
        return None
    try:
        raw = os.fspath(candidate)  # type: ignore[arg-type]
    except TypeError:
        return None
    if isinstance(raw, bytes):
        text = os.fsdecode(raw)
    elif isinstance(raw, str):
        text = raw
    else:
        return None
    return text or None


def _check_tcc_path(
    candidate: object,
    *,
    follow_last: bool = True,
    cwd: str | None = None,
    operation: str = "access",
) -> None:
    if getattr(_GUARD_ACTIVE, "busy", False) or not _tcc_guard_enabled():
        return
    _GUARD_ACTIVE.busy = True
    try:
        _check_tcc_path_inner(candidate, follow_last=follow_last, cwd=cwd, operation=operation)
    finally:
        _GUARD_ACTIVE.busy = False


def _check_tcc_path_inner(
    candidate: object,
    *,
    follow_last: bool,
    cwd: str | None,
    operation: str,
) -> None:
    text = _coerce_path_text(candidate)
    if text is None:
        return
    roots = _blocked_roots()
    if not roots:
        return

    expanded = os.path.expanduser(text) if text.startswith("~") else text
    if os.path.isabs(expanded):
        raw_abs = expanded
    else:
        base_cwd = cwd
        if base_cwd is None:
            try:
                base_cwd = os.getcwd()
            except OSError:
                return
        raw_abs = os.path.join(base_cwd, expanded)

    norm_abs = os.path.normpath(raw_abs)
    matched = _match_blocked(norm_abs, roots) or _check_raw_prefixes(raw_abs, roots)
    if matched is not None:
        # Raise RuntimeError (not OSError/PermissionError) so os.path.exists(),
        # Path.exists(), and suppress(OSError) cannot silently swallow a violation.
        raise RuntimeError(
            f"test TCC guard blocked {operation} on protected root {matched!r} (path={text!r})"
        )

    # Walk existing prefixes using unwrapped lstat/readlink so symlinks pointing
    # into a TCC root are rejected before the kernel ever follows them.
    state = _get_state()
    orig_lstat = state["orig_lstat"]
    orig_readlink = state["orig_readlink"]
    remaining = [part for part in norm_abs.split("/") if part]
    cur = ""
    expansions = 0
    while remaining:
        part = remaining.pop(0)
        cur = f"{cur}/{part}" if cur != "/" else f"/{part}"
        if matched := _match_blocked(cur, roots):
            raise RuntimeError(
                f"test TCC guard blocked {operation} on protected root {matched!r} (path={text!r})"
            )
        if not remaining and not follow_last:
            break
        try:
            st = orig_lstat(cur)  # type: ignore[operator]
        except OSError:
            break
        if stat.S_ISLNK(st.st_mode):
            expansions += 1
            if expansions > 40:
                break
            try:
                target = orig_readlink(cur)  # type: ignore[operator]
            except OSError:
                break
            if os.path.isabs(target):
                raw_target = target
            else:
                raw_target = os.path.join(os.path.dirname(cur) or "/", target)
            norm_target = os.path.normpath(raw_target)
            if matched := (
                _match_blocked(norm_target, roots)
                or _check_raw_prefixes(raw_target, roots)
            ):
                raise RuntimeError(
                    f"test TCC guard blocked {operation} on protected root {matched!r} "
                    f"(symlink {cur!r} -> {target!r}, path={text!r})"
                )
            rest = [p for p in norm_target.split("/") if p]
            remaining = rest + remaining
            cur = ""


def _looks_like_path_token(token: str) -> bool:
    return (
        token.startswith(("/", "~", "./", "../"))
        or token == ".."
        or "/../" in token
        or token.endswith("/..")
    )


def _check_subprocess_arg(item: object, *, cwd: str | None, operation: str) -> None:
    text = _coerce_path_text(item)
    if text is None:
        return
    if _looks_like_path_token(text):
        _check_tcc_path(text, follow_last=True, cwd=cwd, operation=operation)
        return
    if "=" in text:
        _, value = text.split("=", 1)
        if _looks_like_path_token(value):
            _check_tcc_path(value, follow_last=True, cwd=cwd, operation=operation)


def _check_tcc_audit(event: str, args: tuple[object, ...]) -> None:
    if not _tcc_guard_enabled():
        return
    if event in _AUDIT_SINGLE_FOLLOW:
        if not args:
            return
        target = args[0]
        if target is None and event in {"os.listdir", "os.scandir"}:
            try:
                target = os.getcwd()
            except OSError:
                return
        _check_tcc_path(target, follow_last=True, operation=event)
    elif event == "os.remove":
        if args:
            _check_tcc_path(args[0], follow_last=False, operation=event)
    elif event in _AUDIT_PAIR_NOFOLLOW:
        for item in args[:2]:
            _check_tcc_path(item, follow_last=False, operation=event)
    elif event in _AUDIT_PAIR_SRC_FOLLOW:
        if args:
            _check_tcc_path(args[0], follow_last=True, operation=event)
        if len(args) > 1:
            _check_tcc_path(args[1], follow_last=False, operation=event)
    elif event in {"pathlib.Path.glob", "pathlib.Path.rglob"}:
        if args:
            _check_tcc_path(args[0], follow_last=True, operation=event)
            if len(args) > 1 and isinstance(args[1], str):
                base = _coerce_path_text(args[0])
                if base is not None:
                    _check_tcc_path(
                        os.path.join(base, args[1]), follow_last=True, operation=event
                    )
    elif event == "sqlite3.connect":
        if args:
            text = _coerce_path_text(args[0])
            if text and text != ":memory:":
                if text.startswith("file:"):
                    text = text[5:].split("?", 1)[0].removeprefix("//")
                _check_tcc_path(text, follow_last=True, operation=event)
    elif event == "subprocess.Popen":
        executable = args[0] if len(args) > 0 else None
        argv = args[1] if len(args) > 1 else None
        cwd_raw = args[2] if len(args) > 2 else None
        cwd_text = _coerce_path_text(cwd_raw)
        if cwd_text is not None:
            _check_tcc_path(cwd_text, follow_last=True, operation=event)
            if not os.path.isabs(cwd_text):
                try:
                    cwd_text = os.path.normpath(os.path.join(os.getcwd(), cwd_text))
                except OSError:
                    cwd_text = None
        if executable is not None:
            _check_tcc_path(executable, follow_last=True, cwd=cwd_text, operation=event)
        if isinstance(argv, (list, tuple)):
            for item in argv:
                _check_subprocess_arg(item, cwd=cwd_text, operation=event)
        elif isinstance(argv, (str, bytes)):
            for token in os.fsdecode(argv).split():
                _check_subprocess_arg(token, cwd=cwd_text, operation=event)
    elif event in {"os.exec", "os.posix_spawn"}:
        if args:
            _check_tcc_path(args[0], follow_last=True, operation=event)
        if len(args) > 1 and isinstance(args[1], (list, tuple)):
            for item in args[1]:
                _check_subprocess_arg(item, cwd=None, operation=event)
    elif event == "os.system":
        if args and isinstance(args[0], (str, bytes)):
            for token in os.fsdecode(args[0]).split():
                _check_subprocess_arg(token, cwd=None, operation=event)


def _write_event(event: str, args: tuple[object, ...]) -> None:
    ledger_value = os.environ.get("ZETA_TEST_AUDIT_LEDGER")
    if not ledger_value:
        return

    if event == "open":
        if not args or not isinstance(args[0], (str, bytes)):
            return
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        if (isinstance(mode, str) and "a" in mode) or (
            isinstance(flags, int) and flags & os.O_APPEND
        ):
            kind = "append"
        elif (
            isinstance(mode, str)
            and any(marker in mode for marker in "wax+")
        ) or (
            isinstance(flags, int)
            and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        ):
            kind = "write"
        else:
            return
        candidates = (args[0],)
    elif event in {"os.mkdir", "os.remove", "os.rename", "os.replace", "os.rmdir"}:
        kind = event.removeprefix("os.")
        candidates = args[:2]
    else:
        return

    homes = tuple(
        Path(value)
        for name in ("ZETA_TEST_LIVE_HOME", "ZETA_TEST_WATCHED_HOME")
        if (value := os.environ.get(name))
    )
    for candidate in candidates:
        _record_candidate(candidate, kind, homes, ledger_value)


def _record_candidate(
    candidate: object, kind: str, homes: tuple[Path, ...], ledger: str
) -> None:
    if not isinstance(candidate, (str, bytes)):
        return
    try:
        path = Path(candidate).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return
    if not any(path.is_relative_to(home) for home in homes):
        return
    record = {
        "path": str(path),
        "kind": kind,
        "ownership_token": os.environ.get("ZETA_TEST_OWNERSHIP_TOKEN"),
    }
    with Path(ledger).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def _audit(event: str, args: tuple[object, ...]) -> None:
    _check_tcc_audit(event, args)
    try:
        _write_event(event, args)
    except (OSError, RuntimeError, TypeError, ValueError):
        return


def _install_os_wrappers(state: dict[str, object]) -> None:
    orig_stat = state["orig_stat"]
    orig_lstat = state["orig_lstat"]
    orig_access = state["orig_access"]
    orig_readlink = state["orig_readlink"]

    @wraps(orig_stat)  # type: ignore[arg-type]
    def guarded_stat(path: object, *args: object, **kwargs: object) -> object:
        dir_fd = kwargs.get("dir_fd")
        text = _coerce_path_text(path)
        if dir_fd is None or (text is not None and os.path.isabs(text)):
            _check_tcc_path(
                path,
                follow_last=bool(kwargs.get("follow_symlinks", True)),
                operation="os.stat",
            )
        return orig_stat(path, *args, **kwargs)  # type: ignore[operator]

    @wraps(orig_lstat)  # type: ignore[arg-type]
    def guarded_lstat(path: object, *args: object, **kwargs: object) -> object:
        dir_fd = kwargs.get("dir_fd")
        text = _coerce_path_text(path)
        if dir_fd is None or (text is not None and os.path.isabs(text)):
            _check_tcc_path(path, follow_last=False, operation="os.lstat")
        return orig_lstat(path, *args, **kwargs)  # type: ignore[operator]

    @wraps(orig_access)  # type: ignore[arg-type]
    def guarded_access(path: object, *args: object, **kwargs: object) -> object:
        dir_fd = kwargs.get("dir_fd")
        text = _coerce_path_text(path)
        if dir_fd is None or (text is not None and os.path.isabs(text)):
            _check_tcc_path(
                path,
                follow_last=bool(kwargs.get("follow_symlinks", True)),
                operation="os.access",
            )
        return orig_access(path, *args, **kwargs)  # type: ignore[operator]

    @wraps(orig_readlink)  # type: ignore[arg-type]
    def guarded_readlink(path: object, *args: object, **kwargs: object) -> object:
        dir_fd = kwargs.get("dir_fd")
        text = _coerce_path_text(path)
        if dir_fd is None or (text is not None and os.path.isabs(text)):
            _check_tcc_path(path, follow_last=False, operation="os.readlink")
        return orig_readlink(path, *args, **kwargs)  # type: ignore[operator]

    os.stat = guarded_stat  # type: ignore[assignment]
    os.lstat = guarded_lstat  # type: ignore[assignment]
    os.access = guarded_access  # type: ignore[assignment]
    os.readlink = guarded_readlink  # type: ignore[assignment]


def _install() -> None:
    state = _get_state()
    if state["installed"]:
        return
    state["installed"] = True
    _blocked_roots()
    _install_os_wrappers(state)
    sys.addaudithook(_audit)


_install()
