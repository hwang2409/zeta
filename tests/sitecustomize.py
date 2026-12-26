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
  ``os.posix_spawn``).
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
from collections.abc import Callable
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

_CASE_INSENSITIVE = sys.platform == "darwin"
_STATE_ATTR = "_zeta_test_sitecustomize_state"
_GUARD_ACTIVE = threading.local()
_MISSING = object()


def _tcc_guard_enabled() -> bool:
    flag = os.environ.get("ZETA_TEST_TCC_GUARD")
    if flag == "0":
        return False
    return flag == "1" or bool(os.environ.get("ZETA_TEST_LIVE_HOME"))


def _norm_key(path: str) -> str:
    return path.lower() if _CASE_INSENSITIVE else path


def _match_blocked(norm_abs: str, roots: tuple[tuple[str, str], ...]) -> str | None:
    key = _norm_key(norm_abs)
    for display, root_key in roots:
        if key == root_key or key.startswith(root_key + "/"):
            return display
    return None


def _match_raw_or_norm(raw_abs: str, roots: tuple[tuple[str, str], ...]) -> str | None:
    if matched := _match_blocked(os.path.normpath(raw_abs), roots):
        return matched
    parts = [part for part in raw_abs.split("/") if part and part != "."]
    if ".." not in parts:
        return None
    cur = ""
    for part in parts:
        cur = os.path.dirname(cur) if part == ".." else f"{cur}/{part}"
        if matched := _match_blocked(cur or "/", roots):
            return matched
    return None


def _read_link_step(cur: str, orig_lstat: object, orig_readlink: object) -> str | None | object:
    try:
        st = orig_lstat(cur)  # type: ignore[operator]
    except OSError:
        return _MISSING
    if not stat.S_ISLNK(st.st_mode):
        return None
    try:
        target = orig_readlink(cur)  # type: ignore[operator]
    except OSError:
        return _MISSING
    return target if os.path.isabs(target) else os.path.join(os.path.dirname(cur) or "/", target)


def _resolve_path(
    raw_abs: str,
    orig_lstat: object,
    orig_readlink: object,
    *,
    roots: tuple[tuple[str, str], ...] = (),
    follow_last: bool = True,
) -> tuple[str, str | None]:
    """Single unwrapped path/symlink resolver; returns (resolved_path, matched_root)."""
    if roots and (matched := _match_raw_or_norm(raw_abs, roots)):
        return raw_abs, matched
    remaining = [part for part in os.path.normpath(raw_abs).split("/") if part]
    cur = ""
    expansions = 0
    while remaining:
        cur = f"{cur}/{remaining.pop(0)}"
        if roots and (matched := _match_blocked(cur, roots)):
            return cur, matched
        if not remaining and not follow_last:
            break
        target = _read_link_step(cur, orig_lstat, orig_readlink)
        if target is _MISSING:
            return (f"{cur}/{'/'.join(remaining)}" if remaining else cur), None
        if target is None:
            continue
        expansions += 1
        if expansions > 40:
            break
        assert isinstance(target, str)
        if roots and (matched := _match_raw_or_norm(target, roots)):
            return target, matched
        remaining = [part for part in os.path.normpath(target).split("/") if part] + remaining
        cur = ""
    return cur or "/", None


def _login_home_variants(orig_lstat: object, orig_readlink: object) -> list[str]:
    try:
        pw_dir = pwd.getpwuid(os.getuid()).pw_dir
    except (KeyError, OSError):
        return []
    if not pw_dir:
        return []
    real_home, _ = _resolve_path(pw_dir, orig_lstat, orig_readlink)
    homes = [os.path.normpath(pw_dir), real_home]
    homes.extend(f"/System/Volumes/Data{h}" for h in list(homes) if h.startswith("/Users/"))
    return list(dict.fromkeys(homes))


def _compute_blocked_roots(
    extra_raw: str, orig_lstat: object, orig_readlink: object
) -> tuple[tuple[str, str], ...]:
    raw_roots = list(_SYSTEM_TCC_ROOTS)
    for home in _login_home_variants(orig_lstat, orig_readlink):
        base = home.rstrip("/")
        raw_roots.extend(f"{base}/{sub}" for sub in _LOGIN_HOME_TCC_SUBPATHS)
    raw_roots.extend(entry for entry in extra_raw.split(os.pathsep) if entry)
    deduped: dict[str, str] = {}
    for root in raw_roots:
        norm = os.path.normpath(root)
        deduped.setdefault(_norm_key(norm), norm)
    return tuple((norm, key) for key, norm in deduped.items())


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


def _coerce_path_text(candidate: object) -> str | None:
    if candidate is None or isinstance(candidate, int):
        return None
    try:
        raw = os.fspath(candidate)  # type: ignore[arg-type]
    except TypeError:
        return None
    text = os.fsdecode(raw) if isinstance(raw, bytes) else raw
    return text if isinstance(text, str) and text else None


def _to_absolute(text: str, cwd: str | None) -> str | None:
    expanded = os.path.expanduser(text) if text.startswith("~") else text
    if os.path.isabs(expanded):
        return expanded
    base = cwd
    if base is None:
        try:
            base = os.getcwd()
        except OSError:
            return None
    return os.path.join(base, expanded)


def _check_tcc_path(
    candidate: object,
    *,
    follow_last: bool = True,
    cwd: str | None = None,
    operation: str = "access",
) -> None:
    if getattr(_GUARD_ACTIVE, "busy", False) or not _tcc_guard_enabled():
        return
    text = _coerce_path_text(candidate)
    if text is None:
        return
    _GUARD_ACTIVE.busy = True
    try:
        roots = _blocked_roots()
        raw_abs = _to_absolute(text, cwd)
        if not roots or raw_abs is None:
            return
        state = _get_state()
        _, matched = _resolve_path(
            raw_abs,
            state["orig_lstat"],
            state["orig_readlink"],
            roots=roots,
            follow_last=follow_last,
        )
        if matched is not None:
            # Raise RuntimeError (not OSError/PermissionError) so os.path.exists(),
            # Path.exists(), and suppress(OSError) cannot silently swallow a violation.
            raise RuntimeError(
                f"test TCC guard blocked {operation} on protected root {matched!r} (path={text!r})"
            )
    finally:
        _GUARD_ACTIVE.busy = False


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
    candidate = text.split("=", 1)[1] if "=" in text and not _looks_like_path_token(text) else text
    if _looks_like_path_token(candidate):
        _check_tcc_path(candidate, follow_last=True, cwd=cwd, operation=operation)


def _handle_first_follow(event: str, args: tuple[object, ...]) -> None:
    if not args:
        return
    target = args[0]
    if target is None and event in {"os.listdir", "os.scandir"}:
        target = "."
    _check_tcc_path(target, follow_last=True, operation=event)


def _handle_first_nofollow(event: str, args: tuple[object, ...]) -> None:
    if args:
        _check_tcc_path(args[0], follow_last=False, operation=event)


def _handle_pair_nofollow(event: str, args: tuple[object, ...]) -> None:
    for item in args[:2]:
        _check_tcc_path(item, follow_last=False, operation=event)


def _handle_pair_src_follow(event: str, args: tuple[object, ...]) -> None:
    if args:
        _check_tcc_path(args[0], follow_last=True, operation=event)
    if len(args) > 1:
        _check_tcc_path(args[1], follow_last=False, operation=event)


def _handle_glob_at_root(event: str, args: tuple[object, ...]) -> None:
    # glob.glob/2(pathname, recursive, root_dir, dir_fd); dir_fd is opaque.
    pathname, _, root_dir, _ = args
    _check_tcc_path(root_dir, operation=event)
    base = _coerce_path_text(root_dir)
    _check_tcc_path(pathname, cwd=_to_absolute(base, None) if base else None, operation=event)


def _handle_pathlib_glob(event: str, args: tuple[object, ...]) -> None:
    if not args:
        return
    _check_tcc_path(args[0], follow_last=True, operation=event)
    if len(args) > 1 and isinstance(args[1], str) and (base := _coerce_path_text(args[0])):
        _check_tcc_path(os.path.join(base, args[1]), follow_last=True, operation=event)


def _handle_popen(event: str, args: tuple[object, ...]) -> None:
    executable = args[0] if len(args) > 0 else None
    argv = args[1] if len(args) > 1 else None
    cwd_text = _coerce_path_text(args[2]) if len(args) > 2 else None
    if cwd_text is not None:
        _check_tcc_path(cwd_text, follow_last=True, operation=event)
        cwd_text = _to_absolute(cwd_text, None)
    if executable is not None:
        _check_tcc_path(executable, follow_last=True, cwd=cwd_text, operation=event)
    items: tuple[object, ...] | list[object] = (
        argv if isinstance(argv, (list, tuple))
        else os.fsdecode(argv).split() if isinstance(argv, (str, bytes))
        else ()
    )
    for item in items:
        _check_subprocess_arg(item, cwd=cwd_text, operation=event)


def _handle_exec_spawn(event: str, args: tuple[object, ...]) -> None:
    if args:
        _check_tcc_path(args[0], follow_last=True, operation=event)
    if len(args) > 1 and isinstance(args[1], (list, tuple)):
        for item in args[1]:
            _check_subprocess_arg(item, cwd=None, operation=event)


_AUDIT_HANDLERS: dict[str, Callable[[str, tuple[object, ...]], None]] = {
    **dict.fromkeys(
        (
            "open",
            "os.listdir",
            "os.scandir",
            "os.chdir",
            "os.mkdir",
            "os.rmdir",
            "os.chmod",
            "os.chown",
            "glob.glob",
            "shutil.rmtree",
        ),
        _handle_first_follow,
    ),
    "os.remove": _handle_first_nofollow,
    **dict.fromkeys(("os.rename", "os.replace"), _handle_pair_nofollow),
    **dict.fromkeys(
        ("os.link", "os.symlink", "shutil.copyfile", "shutil.copytree", "shutil.move"),
        _handle_pair_src_follow,
    ),
    "glob.glob/2": _handle_glob_at_root,
    "pathlib.Path.glob": _handle_pathlib_glob,
    "pathlib.Path.rglob": _handle_pathlib_glob,
    "subprocess.Popen": _handle_popen,
    "os.exec": _handle_exec_spawn,
    "os.posix_spawn": _handle_exec_spawn,
}


def _check_tcc_audit(event: str, args: tuple[object, ...]) -> None:
    if not _tcc_guard_enabled():
        return
    handler = _AUDIT_HANDLERS.get(event)
    if handler is not None:
        handler(event, args)


def _open_write_kind(args: tuple[object, ...]) -> str | None:
    if not args or not isinstance(args[0], (str, bytes)):
        return None
    mode = args[1] if len(args) > 1 else None
    flags = args[2] if len(args) > 2 else 0
    if (isinstance(mode, str) and "a" in mode) or (isinstance(flags, int) and flags & os.O_APPEND):
        return "append"
    if (isinstance(mode, str) and any(m in mode for m in "wax+")) or (
        isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
    ):
        return "write"
    return None


def _write_event(event: str, args: tuple[object, ...]) -> None:
    ledger_value = os.environ.get("ZETA_TEST_AUDIT_LEDGER")
    if not ledger_value:
        return
    if event == "open":
        kind = _open_write_kind(args)
        if kind is None:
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


def _wrap_os_probe(orig: object, operation: str, *, follow_default: bool) -> object:
    @wraps(orig)  # type: ignore[arg-type]
    def guarded(path: object, *args: object, **kwargs: object) -> object:
        text = _coerce_path_text(path)
        if kwargs.get("dir_fd") is None or (text is not None and os.path.isabs(text)):
            follow = bool(kwargs.get("follow_symlinks", follow_default)) if follow_default else False
            _check_tcc_path(path, follow_last=follow, operation=operation)
        return orig(path, *args, **kwargs)  # type: ignore[operator]

    # The stdlib checks these sets by callable identity.
    for supported in (os.supports_dir_fd, os.supports_fd, os.supports_follow_symlinks):
        if orig in supported:
            supported.add(guarded)
    return guarded


def _install() -> None:
    state = _get_state()
    if state["installed"]:
        return
    state["installed"] = True
    _blocked_roots()
    os.stat = _wrap_os_probe(state["orig_stat"], "os.stat", follow_default=True)  # type: ignore[assignment]
    os.lstat = _wrap_os_probe(state["orig_lstat"], "os.lstat", follow_default=False)  # type: ignore[assignment]
    os.access = _wrap_os_probe(state["orig_access"], "os.access", follow_default=True)  # type: ignore[assignment]
    os.readlink = _wrap_os_probe(state["orig_readlink"], "os.readlink", follow_default=False)  # type: ignore[assignment]
    sys.addaudithook(_audit)


_install()
