"""The child write scope: which real paths a child agent's processes may write.

Built once per child spawn or resume (:func:`child_write_scope`); the launcher applies
its OS payload (Seatbelt on macOS, landlock on Linux), and the in-process file tools
ask :meth:`ChildWriteScope.allows_write` through the shared sandbox policy.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import socket
import stat
import sys
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ...core.process.os_sandbox import (
    SANDBOX_EXEC,
    LandlockSandbox,
    OsSandbox,
    SandboxLayer,
    SeatbeltSandbox,
    darwin_user_dir,
    describe_sandbox,
    landlock_abi,
    landlock_rights,
    landlock_unavailable,
    path_beneath,
    process_is_sandboxed,
)
from ...core.process.sandbox_denials import (
    DenialMonitor,
    DenialWatch,
    SandboxDenials,
    classify_stderr,
    denial_monitor,
    sandbox_hints,
)

if TYPE_CHECKING:
    from ...config.settings import Settings


# One rule on both OSes: the deepest entry that contains a path decides it (a root
# allows, a protected entry denies, no entry denies). A derived root (cwd, $TMPDIR,
# cache dirs, a plain repository's git dir) is kept only when the deepest
# non-derived entry that contains or equals it is a root, so a caller-chosen cwd
# never re-opens a protected tree. macOS expresses the rule as ordered Seatbelt
# layers (last match wins) and ends with literal denies on every writable
# directory that is an ancestor of a protected entry, so a rename cannot move a
# protected tree. Linux grants roots with landlock: a root that holds a protected
# entry is expanded around it, and the entries a whole grant must cover (temp
# roots, roots inside a protected entry) are named residuals in `reason`.

_HARD_ZETA_HOME_ENTRIES = (
    "sessions", "accounts", "accounts.json", "account-locks", "secrets", "settings.toml",
    "hooks.toml", "tools", "agents", "skills", "commands", "mcp.json", "acp.json",
    "storage-format.json", "run", "projects", "telemetry", "AGENTS.md",
)
_CREDENTIAL_DIRS = (
    ".ssh", ".gnupg", ".aws", ".azure", ".config/gcloud", ".config/gh", ".kube", ".docker",
    "Library/Keychains", ".config/git", "Library/LaunchAgents",
)
_CREDENTIAL_FILES = (
    ".netrc", ".git-credentials", ".pypirc", ".npmrc", ".zshrc", ".zprofile", ".zshenv",
    ".bashrc", ".bash_profile", ".profile", ".gitconfig",
)
_CACHE_DIRS = (
    ".cache", "Library/Caches", ".npm", ".cargo/registry", ".cargo/git", "go/pkg/mod",
    ".gradle/caches", ".m2/repository", ".local/share/uv/python",
)
_CACHE_ENV = ("UV_CACHE_DIR", "XDG_CACHE_HOME", "npm_config_cache")
# Every child gets these: git cannot record tracking config or gc from inside the sandbox.
_CHILD_GIT_CONFIG = (
    ("branch.autoSetupMerge", "false"), ("gc.auto", "0"), ("maintenance.auto", "false"),
)
_MAX_LAYER = 4
SandboxState = Literal["on", "inherited", "unavailable", "off"]


def _match_path(path: str) -> str:
    return path.casefold() if sys.platform == "darwin" else path


@dataclass(frozen=True, slots=True)
class _Entry:
    path: str
    allow: bool
    literal: bool = False
    derived: bool = False
    # Equal paths: a hard protected entry beats a `write` extra, which beats a
    # protected entry, which beats a built-in root.
    rank: int = 0
    label: str = ""

    def covers(self, path: str) -> bool:
        entry_path = _match_path(self.path)
        candidate = _match_path(path)
        if self.literal or candidate == entry_path:
            return candidate == entry_path
        return path_beneath(candidate, entry_path)


def _governing(path: str, entries: Iterable[_Entry]) -> _Entry | None:
    covering = [entry for entry in entries if entry.covers(path)]
    return max(covering, key=lambda e: (e.path.count("/"), e.literal, e.rank), default=None)


@dataclass(frozen=True, slots=True)
class ChildWriteScope:
    """One child's write scope; built once per spawn or resume, live only."""

    state: SandboxState
    reason: str | None
    entries: tuple[_Entry, ...] = ()
    layers: tuple[tuple[_Entry, ...], ...] = ()
    ancestors: tuple[str, ...] = ()
    tmux_dir: str | None = None
    fence_dir: str = "/private/tmp"
    worktree_hint: str | None = None
    landlock: LandlockSandbox | None = None  # Linux; macOS uses the layers
    # The live per-child denial counter shown by the agent tool (one list cell: the scope is frozen).
    _denials: list[int] = field(default_factory=lambda: [0], compare=False, repr=False)

    def os_payload(self) -> OsSandbox | None:
        """The launcher's rules, or ``None`` when the child runs unsandboxed."""

        if self.state != "on":
            return None
        if self.landlock is not None:
            return self.landlock
        layers = [
            SandboxLayer(
                allow=index % 2 == 0,
                subpaths=tuple(entry.path for entry in layer if not entry.literal),
                literals=tuple(entry.path for entry in layer if entry.literal),
            )
            for index, layer in enumerate(self.layers)
        ]
        layers.append(SandboxLayer(allow=False, literals=self.ancestors))
        return SeatbeltSandbox(tuple(layers), self.fence_dir)

    def apply_env(self, environment: dict[str, str]) -> None:
        """Append the child git config after the user's and point tmux at the child's dir."""

        try:
            count = max(0, int(environment.get("GIT_CONFIG_COUNT", "0")))
        except ValueError:
            count = 0
        for index, (key, value) in enumerate(_CHILD_GIT_CONFIG, start=count):
            environment[f"GIT_CONFIG_KEY_{index}"] = key
            environment[f"GIT_CONFIG_VALUE_{index}"] = value
        environment["GIT_CONFIG_COUNT"] = str(count + len(_CHILD_GIT_CONFIG))
        environment["GIT_OPTIONAL_LOCKS"] = "0"
        if self.tmux_dir is not None:
            environment["TMUX_TMPDIR"] = self.tmux_dir

    def allows_write(self, path: str | os.PathLike[str]) -> bool:
        """The kernel's answer for a real path when the state is ``on``."""

        real = os.path.realpath(path)
        if self.landlock is not None:
            return self.landlock.allows(real)
        candidate = _match_path(real)
        if any(_match_path(ancestor) == candidate for ancestor in self.ancestors):
            return False
        entry = _governing(real, self.entries)
        return entry is not None and entry.allow

    async def start_run(self) -> SandboxRun | None:
        """One sandboxed spawn: its profile, watched for denials; ``None`` when unsandboxed."""

        if (payload := self.os_payload()) is None:
            return None
        # Kernel denial reports exist only for Seatbelt (macOS); landlock runs use the classifier.
        monitor = denial_monitor() if isinstance(payload, SeatbeltSandbox) else None
        watch = await monitor.watch(payload) if monitor is not None else None
        return SandboxRun(self, payload, monitor if watch is not None else None, watch)

    @property
    def denial_count(self) -> int:
        return self._denials[0]

    def wire(self, denials: SandboxDenials | None = None) -> dict[str, object]:
        """A bash result's record: the state, plus this command's denials when it ran sandboxed."""

        record: dict[str, object] = {"state": self.state, "reason": self.reason}
        if denials is not None:
            record.update(denials.wire())
        return record

    def status_wire(self) -> dict[str, object]:
        """The agent tool's record of this child: the state and its live denial count."""

        return {"state": self.state, "reason": self.reason, "denials": self.denial_count}

    def model_line(
        self, denials: SandboxDenials | None = None, *, hints: Sequence[str] = ()
    ) -> str | None:
        """The model-facing lines, when the state or this command's denials are worth telling."""

        lines = []
        if self.state != "on" or self.reason is not None:
            line = f"zeta sandbox: {describe_sandbox(self.state, self.reason)}"
            if self.state in {"unavailable", "off"}:
                line = f"{line}; writes are not restricted."
            elif self.worktree_hint is not None:
                line = f"{line}. use a worktree under {self.worktree_hint} for writes."
            else:
                line = f"{line}."
            lines.append(line)
        if denials is not None and denials.denials:
            lines.append(self._denial_line(denials))
        lines.extend(hints)
        return " ".join(lines) or None

    def _denial_line(self, denials: SandboxDenials) -> str:
        total = denials.total
        shown = ", ".join(
            str(item["path"]) + (f" ({item['process']})" if item["process"] else "") for item in denials.denials[:3]
        )
        more = f" (+{total - 3} more)" if total > 3 else ""
        verb = "denied" if denials.source == "kernel" else "probably denied"
        cwd = next((entry.path for entry in self.entries if entry.label == "cwd"), None)
        writable = ", ".join((*((cwd,) if cwd else ()), "temp dirs", "caches", "$ZETA_HOME/scratch"))
        noun = "write" if total == 1 else "writes"
        return f"zeta sandbox {verb} {total} {noun} outside this child's write roots: {shown}{more}. writable: {writable}."

    def release(self) -> None:
        """Remove the child's tmux dir unless a server still listens in it (blocking)."""

        if self.tmux_dir is None:
            return
        live = False
        with contextlib.suppress(OSError):
            # Listed first: unlinking while a scandir is open can skip entries (darwin).
            for socket_dir in list(os.scandir(self.tmux_dir)):
                if not socket_dir.is_dir(follow_symlinks=False):
                    continue
                for entry in list(os.scandir(socket_dir.path)):
                    if stat.S_ISSOCK(entry.stat(follow_symlinks=False).st_mode):
                        if _socket_is_live(entry.path):
                            live = True
                        else:
                            with contextlib.suppress(OSError):
                                os.unlink(entry.path)
                with contextlib.suppress(OSError):
                    os.rmdir(socket_dir.path)
            if not live:
                os.rmdir(self.tmux_dir)


@dataclass(slots=True)
class SandboxRun:
    """One sandboxed command: spawn it with ``payload``, then ``finish`` once it exits."""

    scope: ChildWriteScope
    payload: OsSandbox
    monitor: DenialMonitor | None
    watch: DenialWatch | None

    async def finish(self, output: str, cwd: str, exit_code: int | None) -> tuple[SandboxDenials, tuple[str, ...]]:
        """This command's denials (kernel reports, else probable ones from ``output``) and any hints."""

        denials = None
        if self.monitor is not None and self.watch is not None:
            denials = await self.monitor.finish(self.payload, self.watch)
            self.watch = None
            if not denials.complete and (self.monitor.dead or not denials.denials):
                denials = None  # the stream died, or missed the fence with no denials
        if denials is None:
            allows = self.scope.allows_write
            denials = await asyncio.to_thread(classify_stderr, output, cwd, lambda path: not allows(path))
        self.scope._denials[0] += denials.total
        hints = (
            await asyncio.to_thread(sandbox_hints, exit_code or 0, output)
            if isinstance(self.payload, SeatbeltSandbox)
            else ()
        )
        return denials, hints

    def discard(self) -> None:
        """Forget a command that ended without ``finish`` (cancelled, or failed to start)."""

        if self.monitor is not None and self.watch is not None:
            self.monitor.discard(self.payload.token)
            self.watch = None


def _socket_is_live(path: str) -> bool:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        try:
            probe.connect(path)
        except (ConnectionRefusedError, FileNotFoundError):
            return False
        except OSError:
            return True
    return True


def production_temp_roots() -> tuple[str, ...]:
    """The OS temp roots children may write (the per-user folder holds macOS ``$TMPDIR``)."""

    if sys.platform == "darwin":
        user = darwin_user_dir()
        return ("/private/tmp", "/private/var/tmp", *((user,) if user else ()))
    return ("/tmp", "/var/tmp", "/dev/shm")


_ZETA_CHECKOUT_CACHE: dict[str, tuple[str, str | None, None]] = {}


def _zeta_checkout(zeta_file: str) -> tuple[str | None, str | None, str | None]:
    """(main checkout, running linked worktree, reason) for the zeta that runs; cached on success."""

    if (cached := _ZETA_CHECKOUT_CACHE.get(zeta_file)) is not None:
        return cached
    from ...worktrees import Refused, git

    directory = Path(zeta_file).parent
    try:
        output = git(
            directory, "rev-parse", "--path-format=absolute",
            "--git-common-dir", "--show-toplevel",
        ).splitlines()
    except (Refused, OSError) as exc:
        detail = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
        if "not a git repository" in detail.lower():
            return None, None, None  # an installed wheel: no checkout to protect
        return None, None, f"zeta checkout not found: {detail}"
    if len(output) != 2:
        return None, None, "zeta checkout not found: unexpected git rev-parse output"
    common = Path(output[0]).resolve()
    top = os.path.realpath(output[1])
    if common.name != ".git":
        return None, None, f"zeta checkout {top} not protected: its git dir is not named .git"
    main = str(common.parent)
    result = (main, (top if top != main else None), None)
    _ZETA_CHECKOUT_CACHE[zeta_file] = result
    return result


def _git_layout(cwd: str) -> tuple[str, str, str] | None:
    from ...worktrees import Refused, git

    try:
        output = git(
            Path(cwd), "rev-parse", "--path-format=absolute",
            "--git-dir", "--git-common-dir", "--show-toplevel",
        ).splitlines()
    except (Refused, OSError):
        return None
    if len(output) != 3:
        return None
    gitdir, common, top = (os.path.realpath(line) for line in output)
    return gitdir, common, top


def _private_dir(path: str) -> bool:
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    info = os.lstat(path)
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077


def _tmux_dir(tmux_root: str, child_key: str) -> tuple[str, bool]:
    """The child's short ``TMUX_TMPDIR`` and whether siblings are kept out of it."""

    base = os.path.join(tmux_root, f"zt-{os.getuid()}")
    try:
        if _private_dir(base):
            own = os.path.join(base, hashlib.sha256(child_key.encode()).hexdigest()[:10])
            if _private_dir(own):
                return own, True
    except OSError:
        pass
    return tempfile.mkdtemp(prefix="zt-", dir=tmux_root), False


def _refused_extra(path: str, home: str, zeta_home: str) -> str | None:
    candidate = _match_path(path)
    if candidate in {"/", _match_path(home), _match_path(zeta_home)}:
        return "it is /, $HOME, or $ZETA_HOME"
    for name in _HARD_ZETA_HOME_ENTRIES:
        hard = os.path.join(zeta_home, name)
        matched_hard = _match_path(hard)
        if (
            candidate == matched_hard
            or candidate.startswith(matched_hard + "/")
            or matched_hard.startswith(candidate + "/")
        ):
            return f"it overlaps {hard}"
    return None


def child_write_scope(
    cwd: str | os.PathLike[str],
    home: str | os.PathLike[str],
    zeta_home: str | os.PathLike[str],
    settings: Settings,
    zeta_file: str | None,
    temp_roots: Sequence[str],
    child_key: str,
    *,
    environ: Mapping[str, str] = os.environ,
    platform: str = sys.platform,
    tmux_root: str | None = None,
) -> ChildWriteScope:
    """Build one child's write scope. Blocking (git, mkdir, scandir): call it in a worker thread."""

    if (unenforced := _unenforced(settings, platform)) is not None:
        return unenforced
    linux = platform == "linux"
    real = os.path.realpath
    cwd, home, zeta_home = real(cwd), real(home), real(zeta_home)
    tmux_root = tmux_root or ("/tmp" if linux else "/private/tmp")
    main, running, checkout_reason = (
        _zeta_checkout(zeta_file) if zeta_file is not None else (None, None, None)
    )
    reasons = [checkout_reason] if checkout_reason is not None else []
    fixed = _fixed_entries(home, zeta_home, main, running, temp_roots, tmux_root)
    derived = [_Entry(cwd, True, derived=True, label="cwd")]
    layout = _git_layout(cwd)
    if layout is not None:
        git_fixed, git_derived = _git_entries(layout, {main, running}, linux=linux)
        fixed += git_fixed
        derived += git_derived
    tmux_dir, isolated = _tmux_dir(tmux_root, child_key)
    if not isolated:
        reasons.append("tmux dir not isolated")
    fixed.append(_allow(tmux_dir, rank=2))
    extras, refused = _extra_entries(settings.sandbox_write, home, zeta_home, fixed)
    fixed += extras
    reasons += refused
    derived += _derived_entries(environ, home)
    if linux:
        fixed, residuals = _linux_residuals(fixed, temp_roots)
        reasons += residuals
    kept, dropped = _kept_derived(derived, fixed)
    reasons[:0] = dropped
    entries = _deduplicated([*fixed, *kept])
    hint = os.path.join(main, ".worktrees/") if main is not None and kept[:1] != derived[:1] else None
    if linux:
        if layout is not None:
            _create_owned_roots(layout)
        reasons += [
            f"linux: {entry.path} config, hooks, and info not protected"
            for entry in kept if entry.label.startswith("git dir ")
        ]
        granted = _landlock_grants(entries)
        if granted is None:
            return _unavailable_after_build(tmux_dir, "cwd too wide")
        grants, missing = granted
        return ChildWriteScope(
            "on", "; ".join([*reasons, *missing]) or None, entries=tuple(entries),
            tmux_dir=tmux_dir, worktree_hint=hint,
            landlock=LandlockSandbox(grants, landlock_rights(landlock_abi())),
        )
    layers = _layers(entries)
    if layers is None:
        return _unavailable_after_build(tmux_dir, "scope too deep")
    return ChildWriteScope(
        "on",
        "; ".join(reasons) or None,
        entries=tuple(entries),
        layers=layers,
        ancestors=_ancestors(entries),
        tmux_dir=tmux_dir,
        fence_dir=real(environ.get("TMPDIR") or tempfile.gettempdir()),
        worktree_hint=hint,
    )


def _unenforced(settings: Settings, platform: str) -> ChildWriteScope | None:
    """The state of a child whose writes this host cannot or must not restrict."""

    if not settings.sandbox_children:
        return ChildWriteScope("off", None)
    if platform == "linux":
        why = landlock_unavailable(landlock_abi())
        return None if why is None else ChildWriteScope("unavailable", why)
    if platform != "darwin":
        return ChildWriteScope("unavailable", f"{platform} not supported")
    if not os.path.exists(SANDBOX_EXEC):
        return ChildWriteScope("unavailable", "no sandbox-exec")
    if process_is_sandboxed():
        return ChildWriteScope("inherited", "zeta scope not applied")
    return None


def _unavailable_after_build(tmux_dir: str, reason: str) -> ChildWriteScope:
    with contextlib.suppress(OSError):
        os.rmdir(tmux_dir)
    return ChildWriteScope("unavailable", reason)


def _protect(path: str, *, literal: bool = False, label: str = "") -> _Entry:
    return _Entry(os.path.realpath(path), False, literal=literal, rank=1, label=label)


def _allow(path: str, *, literal: bool = False, rank: int = 0, label: str = "") -> _Entry:
    return _Entry(os.path.realpath(path), True, literal=literal, rank=rank, label=label)


def _fixed_entries(
    home: str, zeta_home: str, main: str | None, running: str | None,
    temp_roots: Sequence[str], tmux_root: str,
) -> list[_Entry]:
    """Live zeta state, zeta's own checkout, credentials, and the built-in roots."""

    entries = [
        _protect(zeta_home, label="zeta home"),
        _allow(os.path.join(zeta_home, "scratch")),
        _allow(os.path.join(home, ".zeta", "scratch")),
    ]
    if main is not None:
        entries.append(_protect(main, label="zeta checkout"))
    if running is not None:
        entries.append(_protect(running, label="running worktree"))
    if main is not None:
        entries.append(_protect(os.path.join(main, ".git")))
    entries += [_protect(os.path.join(tmux_root, f"{name}-{os.getuid()}")) for name in ("tmux", "zt")]
    entries += [_protect(os.path.join(home, name)) for name in _CREDENTIAL_DIRS]
    entries += [_protect(os.path.join(home, name), literal=True) for name in _CREDENTIAL_FILES]
    entries += [_allow(root) for root in (*temp_roots, "/dev")]
    return entries


def _git_entries(
    layout: tuple[str, str, str], zeta_checkouts: set[str | None], *, linux: bool
) -> tuple[list[_Entry], list[_Entry]]:
    """(fixed, derived) entries for the repository that holds the cwd."""

    gitdir, common, top = layout
    if gitdir != common:
        fixed = [_protect(common)]
        if os.path.basename(common) == ".git":
            fixed.append(_allow(os.path.join(os.path.dirname(common), ".worktrees")))
        fixed.append(_allow(gitdir))
        fixed += [
            _allow(os.path.join(common, name))
            for name in ("worktrees", "worktree-receipts", "objects", "refs", "logs/refs", "merge-gate")
        ]
        if not linux:  # landlock rules name directories, not files that git replaces by rename
            fixed += [
                _allow(os.path.join(common, name), literal=True)
                for name in ("packed-refs", "packed-refs.lock", "packed-refs.new")
            ]
        return fixed, []
    if top in zeta_checkouts:
        return [], []
    derived = [_Entry(common, True, derived=True, label=f"git dir {common}")]
    if linux:  # a landlock grant cannot keep files out of the dir it grants (residual, in `reason`)
        return [], derived
    return [
        _protect(os.path.join(common, "config"), literal=True),
        _protect(os.path.join(common, "hooks")),
        _protect(os.path.join(common, "info")),
    ], derived


def _extra_entries(
    raw_extras: Sequence[str], home: str, zeta_home: str, fixed: Sequence[_Entry],
) -> tuple[list[_Entry], list[str]]:
    """The `[sandbox] write` roots, and why any of them is refused."""

    entries: list[_Entry] = []
    reasons: list[str] = []
    for raw in raw_extras:
        extra = os.path.realpath(
            home + raw[1:] if raw == "~" or raw.startswith("~/") else os.path.expanduser(raw)
        )
        if (refusal := _refused_extra(extra, home, zeta_home)) is not None:
            reasons.append(f"write extra {raw} refused: {refusal}")
        else:
            # An extra naming a protected file (e.g. ~/.gitconfig) grants that file only.
            extra_key = _match_path(extra)
            is_protected_literal = any(
                not entry.allow and entry.literal and _match_path(entry.path) == extra_key
                for entry in fixed
            )
            entries.append(_allow(extra, literal=is_protected_literal, rank=2, label="write extra"))
    return entries, reasons


def _derived_entries(environ: Mapping[str, str], home: str) -> list[_Entry]:
    """$TMPDIR and the tool caches that exist; each is kept only outside protected trees."""

    tmpdir = environ.get("TMPDIR")
    candidates = [
        *([(tmpdir, "$TMPDIR")] if tmpdir else []),
        *((environ[name], f"${name}") for name in _CACHE_ENV if environ.get(name)),
        *((os.path.join(home, name), f"~/{name}") for name in _CACHE_DIRS),
    ]
    return [
        _Entry(os.path.realpath(path), True, derived=True, label=label)
        for path, label in candidates
        if os.path.isdir(path)
    ]


def _kept_derived(derived: Sequence[_Entry], fixed: Sequence[_Entry]) -> tuple[list[_Entry], list[str]]:
    """Keep a derived root only when no protected entry is the deepest fixed entry above it."""

    kept: list[_Entry] = []
    dropped: list[str] = []
    for entry in derived:
        governing = _governing(entry.path, fixed)
        if governing is None or governing.allow:
            kept.append(entry)
        else:
            dropped.append(f"{entry.label} not writable: inside protected {governing.path}")
    return kept, dropped


def _ancestors(entries: Sequence[_Entry]) -> tuple[str, ...]:
    """macOS: every existing writable dir above a protected entry; it must not be renamed."""

    return tuple(sorted({
        parent
        for entry in entries
        if not entry.allow
        for parent in _proper_ancestors(entry.path)
        if (governing := _governing(parent, entries)) is not None
        and governing.allow
        and os.path.isdir(parent)
    }))


# Linux: landlock can only allow. A root is granted whole unless it holds a protected
# entry; then the dirs on the way down to that entry are expanded instead: each child
# that is neither protected nor above a protected entry gets its own grant.
_LANDLOCK_RULE_CAP = 512


def _linux_residuals(fixed: Sequence[_Entry], temp_roots: Sequence[str]) -> tuple[list[_Entry], list[str]]:
    """Drop the protected entries that a whole grant covers; name the ones worth telling.

    Temp roots are granted whole (expanding /tmp would stop every new /tmp entry), and so
    is each root inside a protected entry (expanding `<main>/.worktrees` would stop every
    new worktree there), so an entry inside one is a Linux residual.
    """

    temp = {os.path.realpath(root) for root in temp_roots}
    whole = sorted(
        (
            entry for entry in fixed
            if entry.allow and not entry.literal
            and (
                entry.path in temp
                or _inside_protected(entry, fixed)
            )
        ),
        key=lambda entry: entry.path not in temp,
    )
    kept: list[_Entry] = []
    reasons: list[str] = []
    reported: list[str] = []
    for entry in fixed:
        container = None if entry.allow else next(
            (root for root in whole if root.path != entry.path and root.covers(entry.path)), None
        )
        if container is None:
            kept.append(entry)
            continue
        if not entry.label or any(path_beneath(entry.path, path) for path in reported):
            continue
        reported.append(entry.path)
        if container.path in temp:
            reasons.append(f"linux: {entry.path} inside temp root {container.path} not protected")
        elif entry.label == "running worktree":
            reasons.append(f"linux: running worktree {entry.path} inside {container.path} not protected")
        else:
            reasons.append(f"linux: {entry.path} inside {container.path} not protected")
    return kept, reasons


def _inside_protected(entry: _Entry, entries: Sequence[_Entry]) -> bool:
    governing = _governing(entry.path, [other for other in entries if other is not entry])
    return governing is not None and not governing.allow


def _create_owned_roots(layout: tuple[str, str, str]) -> None:
    """Linux: a grant needs an existing dir, so make the zeta-owned ones a worktree child uses."""

    gitdir, common, _top = layout
    if gitdir == common:
        return
    owned = [os.path.join(common, "merge-gate"), os.path.join(common, "worktree-receipts")]
    if os.path.basename(common) == ".git":
        owned.append(os.path.join(os.path.dirname(common), ".worktrees"))
    for path in owned:
        with contextlib.suppress(FileExistsError):
            os.mkdir(path, 0o755)


def _landlock_grants(entries: Sequence[_Entry]) -> tuple[tuple[str, ...], list[str]] | None:
    """(grants, reasons for missing `write` extras), or ``None`` above the rule cap.

    A missing built-in root (no scratch dir, no /dev/shm) is skipped silently. A literal
    root (a `write` extra naming a protected file, e.g. ~/.npmrc) is granted as that one
    file when it is a regular file now: a landlock rule names an existing inode, so a
    missing file stays not creatable and its reason says so.
    """

    protected = {
        entry.path for entry in entries
        if not entry.allow and not _governing(entry.path, entries).allow
    }
    grants: set[str] = set()
    missing: list[str] = []
    for root in entries:
        if not root.allow or not _governing(root.path, entries).allow:
            continue
        if root.literal:
            if _regular_file(root.path):
                grants.add(root.path)
            elif root.label == "write extra":
                missing.append(f"linux: missing file {root.path} not granted")
            continue
        if not os.path.exists(root.path):
            if root.label == "write extra":
                missing.append(f"linux: missing root {root.path} not granted")
            continue
        inside = [path for path in protected if path_beneath(path, root.path)]
        if inside:
            _expand(root.path, inside, protected, grants)
        else:
            grants.add(root.path)
    pruned = tuple(
        grant for grant in sorted(grants)
        if not any(parent in grants for parent in _proper_ancestors(grant))
    )
    return None if len(pruned) > _LANDLOCK_RULE_CAP else (pruned, missing)


def _expand(directory: str, inside: Sequence[str], protected: set[str], grants: set[str]) -> None:
    """Grant each child of ``directory`` but the protected ones; recurse toward them."""

    toward: dict[str, list[str]] = {}
    for path in inside:
        toward.setdefault(os.path.relpath(path, directory).split("/", 1)[0], []).append(path)
    try:
        with os.scandir(directory) as listing:
            children = list(listing)
    except OSError:
        return  # grant nothing that cannot be listed
    for child in children:
        path = os.path.join(directory, child.name)
        if path in protected:
            continue
        try:
            if child.is_symlink():
                continue  # the link's target is governed by its own path
            is_dir = child.is_dir(follow_symlinks=False)
            if child.name in toward:
                if is_dir:
                    _expand(path, toward[child.name], protected, grants)
            elif is_dir or child.is_file(follow_symlinks=False):
                grants.add(path)
        except OSError:
            continue


def _deduplicated(entries: Sequence[_Entry]) -> list[_Entry]:
    best: dict[tuple[str, bool], _Entry] = {}
    for entry in entries:
        key = (_match_path(entry.path), entry.literal)
        if key not in best or entry.rank > best[key].rank:
            best[key] = entry
    return list(best.values())


def _layers(entries: Sequence[_Entry]) -> tuple[tuple[_Entry, ...], ...] | None:
    """Group entries into alternating allow (1, 3) and deny (2, 4) layers; None if deeper."""

    placed: list[tuple[_Entry, int]] = []
    for entry in sorted(entries, key=lambda e: (e.path.count("/"), e.literal, e.rank)):
        base = max(
            (layer for other, layer in placed if other.allow != entry.allow and other.covers(entry.path)),
            default=0,
        )
        layer = base + 1 if (base % 2 == 0) == entry.allow else base + 2
        if layer > _MAX_LAYER:
            return None
        placed.append((entry, layer))
    return tuple(
        tuple(entry for entry, layer in placed if layer == number)
        for number in range(1, _MAX_LAYER + 1)
    )


def _proper_ancestors(path: str) -> Iterator[str]:
    while (parent := os.path.dirname(path)) != path:
        yield parent
        path = parent


def _regular_file(path: str) -> bool:
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False
