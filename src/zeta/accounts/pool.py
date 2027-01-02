"""The machine-wide account pool: ``accounts/pool.json`` under the leaf lock ``accounts/pool.lock``.

Every zeta process on the machine shares one pool file. It records which accounts
were picked in the last ``PICK_TTL_SECONDS`` (so concurrent spawns spread over
accounts with equal headroom), which accounts a provider refused (``marks``,
``extra_usage``, ``login``), and the one class-exhausted alert. A session's own
in-memory hold stays its gate; the pool only makes ``choose`` skip an account.

Rules:
- ``pool.lock`` is a leaf: usage, listings, and credential mtimes are read before
  it is taken; under it only ``pool.json`` (and ``pool.wake``) are read and
  replaced (temp, fsync, rename). Nothing else is locked or called inside.
- every file call runs off the event loop. Session code only enqueues facts into
  ``PoolMarks``; one short-lived worker thread drains them.
- ``pool.wake`` changes only on a usable-again fact (a mark, extra-usage, or login
  flag removed) or when a review closes an alert item shared by several classes,
  never on a pick, a new mark, a filed alert, or a write that changes nothing.
- below ``StorageFeature.ACCOUNT_POOL``'s epoch nothing is read or written and
  ``choose`` ranks by cached usage alone, as before the pool.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ..core.session_files import SessionFileTooLarge, child_directory, open_session_file
from ..storage_format import (
    StorageFeature,
    StorageFormatError,
    feature_enabled,
    open_writer,
    reject_unknown_keys,
    require_closed_variant,
)
from .files import fsync_directory, read_optional_bytes
from .publication import atomic_publish
from .registry import AccountError, AccountId

if TYPE_CHECKING:
    from .availability import AccountDisplay
    from .store import AccountStore

logger = logging.getLogger(__name__)

POOL_FILE = "pool.json"
POOL_LOCK = "pool.lock"
POOL_WAKE = "pool.wake"
PICK_TTL_SECONDS = 120.0
# a live pick costs this much headroom, more than the tie band, so a second spawn spreads
PICK_PENALTY_POINTS = 10.0
# a busy lock past this ranks by usage alone and records nothing
POOL_LOCK_TIMEOUT_SECONDS = 2.0
MAX_POOL_BYTES = 256 * 1024
MAX_POOL_ACCOUNTS = 256
MAX_PICKS_PER_ACCOUNT = 16
MAX_ALERT_CLASSES = 32
MAX_QUEUED_FACTS = 64
_MAX_TEXT = 128
_POOL_PROVIDERS = frozenset({"anthropic", "codex"})
type MarkCause = Literal["rate_limit", "usage_limit"]
type FactField = Literal["mark", "extra_usage", "login"]


@dataclass(frozen=True, slots=True)
class Pick:
    at: float
    model: str


@dataclass(frozen=True, slots=True)
class Mark:
    cause: MarkCause
    until: float


@dataclass(frozen=True, slots=True)
class PoolState:
    picks: Mapping[str, tuple[Pick, ...]] = field(default_factory=dict)
    marks: Mapping[str, Mark] = field(default_factory=dict)
    extra_usage: frozenset[str] = frozenset()
    login: Mapping[str, float] = field(default_factory=dict)
    alert: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True)
class PoolFact:
    """One write-behind change; ``value`` None removes the flag (a usable-again fact)."""

    account: str
    field: FactField
    value: Mark | float | bool | None


@dataclass(frozen=True, slots=True)
class Choice:
    account: AccountId
    model: str


@dataclass(frozen=True, slots=True)
class PoolAccountRow:
    account: AccountId
    label: str
    headroom: float | None
    picks: int
    mark: Mark | None
    login_since: float | None
    extra_usage: bool


@dataclass(frozen=True, slots=True)
class PoolStatus:
    accounts: tuple[PoolAccountRow, ...]
    alert: Mapping[str, object] | None


class PoolLockTimeout(AccountError):
    """Another process held ``pool.lock`` past the timeout."""


def pool_wake_stamp(home: Path) -> tuple[int, int] | None:
    """One stat of ``accounts/pool.wake``; it changes only when an account became usable again."""
    try:
        info = os.stat(home / "accounts" / POOL_WAKE, follow_symlinks=False)
    except OSError:
        return None
    return info.st_ino, info.st_mtime_ns


def clear_login_mark(credential_path: Path) -> bool:
    """After a login published ``credential_path``: drop that account's login flag and bump the wake.

    Every login path publishes through ``core.login_flow.run_login``, which calls this
    off the event loop. The account comes from the account-scoped credential path
    ``<home>/accounts/<provider>/<name>/oauth.json``; any other path is no pool account.
    Never raises: the login is saved either way, and ``choose`` already treats a login
    flag older than ``oauth.json`` as stale.
    """
    accounts = credential_path.parent.parent.parent
    provider, name = credential_path.parent.parent.name, credential_path.parent.name
    if credential_path.name != "oauth.json" or accounts.name != "accounts" or provider not in _POOL_PROVIDERS:
        return False
    from .store import AccountStore

    try:
        account = AccountId(provider, name)
        return AccountStore(accounts.parent).pool.commit([PoolFact(str(account), "login", None)])
    except (AccountError, OSError, StorageFormatError, ValueError) as exc:
        logger.warning("account pool login clear failed: %s", type(exc).__name__)
        return False


def prune(state: PoolState, now: float) -> PoolState:
    """Drop picks past their TTL and marks past their end; an expiry never wakes anyone."""
    picks = {
        account: kept
        for account, items in state.picks.items()
        if (kept := tuple(item for item in items if now - item.at < PICK_TTL_SECONDS)[-MAX_PICKS_PER_ACCOUNT:])
    }
    marks = {account: mark for account, mark in state.marks.items() if mark.until > now}
    return replace(state, picks=picks, marks=marks)


def apply_facts(state: PoolState, facts: Sequence[PoolFact], now: float) -> tuple[PoolState, bool]:
    """The state after ``facts`` and whether one removed a flag (an account usable again)."""
    marks, login = dict(state.marks), dict(state.login)
    extra = set(state.extra_usage)
    woke = False
    for fact in facts:
        if fact.field == "mark":
            if isinstance(fact.value, Mark):
                held = marks.get(fact.account)
                if held is None or held.until < fact.value.until:
                    marks[fact.account] = fact.value
            elif marks.pop(fact.account, None) is not None:
                woke = True
        elif fact.field == "extra_usage":
            if fact.value:
                extra.add(fact.account)
            elif fact.account in extra:
                extra.discard(fact.account)
                woke = True
        elif isinstance(fact.value, float):
            # the newest logout counts: an older since would stay stale after a missed clear
            if fact.value > login.get(fact.account, -math.inf):
                login[fact.account] = fact.value
        elif login.pop(fact.account, None) is not None:
            woke = True
    after = replace(state, marks=marks, extra_usage=frozenset(extra), login=login)
    return _bounded(after), woke


def _bounded(state: PoolState) -> PoolState:
    def first(mapping):
        return dict(list(mapping.items())[:MAX_POOL_ACCOUNTS])

    return replace(
        state, picks=first(state.picks), marks=first(state.marks), login=first(state.login),
        extra_usage=frozenset(sorted(state.extra_usage)[:MAX_POOL_ACCOUNTS]),
    )


class AccountPool:
    """The pool for one account store; ``marks`` is this process's write-behind queue."""

    def __init__(self, store: AccountStore) -> None:
        self._store = store
        self.marks = PoolMarks(self)
        # the extra-usage flags this process last read; a success clears one without I/O
        self._seen_extra: frozenset[str] = frozenset()

    # -- reads ---------------------------------------------------------------

    def enabled(self, feature: StorageFeature = StorageFeature.ACCOUNT_POOL) -> bool:
        """Whether the home is at the pool's epoch (or ``feature``'s, a later pool feature)."""
        with open_writer(self._store.home, expected_identity=self._store._expected_identity) as lease:
            return feature_enabled(lease.observed_epoch, feature)

    def read(self) -> PoolState | None:
        """The stored pool without the lock; None below the epoch. Off the event loop."""
        if not self.enabled():
            return None
        try:
            with self._store._read_home() as home_fd, child_directory(home_fd, "accounts") as accounts_fd:
                state = self._read(accounts_fd)
        except FileNotFoundError:
            state = PoolState()
        return prune(state, time.time())

    def status(self, displays: Sequence[AccountDisplay] | None = None) -> PoolStatus | None:
        """Pool and account rows for ``/accounts`` and ``account_pool_status``; None below the epoch."""
        from .status import live_windows

        state = self.read()
        if state is None:
            return None
        now = datetime.now(UTC)
        rows = []
        for item in self._store.list_display() if displays is None else displays:
            if item.account.provider not in _POOL_PROVIDERS:
                continue
            key = str(item.account)
            usage = item.usage
            fresh = usage is not None and usage.freshness == "now" and not usage.auth_failed
            since = state.login.get(key)
            # the same stale rule as ``choose``: a newer login hides the flag
            if since is not None and (mtime := _mtime(self._store.credential_path(item.account))) is not None:
                since = None if mtime > since else since
            rows.append(PoolAccountRow(
                item.account, item.label,
                100.0 - max(live_windows(usage, now), default=0.0) if fresh else None,
                len(state.picks.get(key, ())), state.marks.get(key), since,
                key in state.extra_usage,
            ))
        return PoolStatus(tuple(rows), state.alert)

    # -- choose --------------------------------------------------------------

    def choose(
        self, models: Sequence[str], current: AccountId, exclude: Collection[AccountId] = (),
    ) -> Choice | None:
        """The first model in ``models`` with an eligible account, and that account; records a pick.

        Off the event loop. Per model: accounts of its provider with fresh cached usage,
        credentials, and room, minus ``exclude``, pool marks, extra-usage flags, login
        flags (stale once ``oauth.json`` is newer), and accounts whose fresh listing omits
        the model; ranked by headroom less ``PICK_PENALTY_POINTS`` per live pick. None
        when no model has one; the caller keeps its account then.
        """
        from ..models.catalog import provider_for_model
        from .model_admission import account_refusal
        from .pins import account_provider

        store = self._store
        displays = store.list_display()
        options = []
        for model in models:
            try:
                provider = provider_for_model(model)
            except ValueError:
                continue
            canonical = account_provider(provider)
            if canonical not in _POOL_PROVIDERS:
                continue
            accounts = [item.account for item in displays if item.account.provider == canonical]
            if current.provider == canonical and current not in accounts:
                accounts.append(current)
            refusals = {account: account_refusal(store, store.home, provider, model, account) for account in accounts}
            anchor = current if current.provider == canonical else store.default(canonical)
            options.append((model, canonical, anchor, refusals, store.default(canonical)))
        credentials = {
            str(account): _mtime(store.credential_path(account))
            for _, _, _, refusals, _ in options for account in refusals
        }
        try:
            with self._locked() as accounts_fd:
                if accounts_fd is None:
                    return self._rank(options, displays, PoolState(), exclude, credentials)
                state = prune(self._read(accounts_fd), time.time())
                choice = self._rank(options, displays, state, exclude, credentials)
                if choice is not None:
                    key = str(choice.account)
                    picks = (*state.picks.get(key, ()), Pick(time.time(), choice.model))
                    self._write(accounts_fd, replace(state, picks={**state.picks, key: picks[-MAX_PICKS_PER_ACCOUNT:]}))
        except PoolLockTimeout:
            logger.warning("account pool lock busy; ranking by cached usage only")
            return self._rank(options, displays, PoolState(), exclude, credentials)
        if choice is not None and state.alert is not None and str(choice.account) in state.alert["accounts"]:
            # an exhausted account serves again: the alert's next reader closes or narrows its item
            self._review_alert()
        return choice

    def _rank(self, options, displays, state: PoolState, exclude, credentials) -> Choice | None:
        from .status import failover_target_blocked, pick_child_account

        now = datetime.now(UTC)
        blocked = {str(account) for account in exclude} | set(state.extra_usage) | set(state.marks)
        blocked |= {
            account for account, since in state.login.items()
            if (mtime := credentials.get(account)) is None or mtime <= since
        }
        identities = {str(item.account): item.identity for item in displays if item.identity is not None}
        shared = {identities[account] for account in blocked if account in identities}
        blocked |= {account for account, identity in identities.items() if identity in shared}
        penalty = {
            AccountId(*account.split(":", 1)): PICK_PENALTY_POINTS * len(items)
            for account, items in state.picks.items()
        }
        for model, _, anchor, refusals, default in options:
            if anchor is None:
                continue
            eligible = {account for account, refusal in refusals.items() if refusal is None and str(account) not in blocked}
            refused = refusals.get(anchor)
            listed = [
                account for name in (refused.available_on if refused else ())
                if str(account := AccountId(*name.split(":", 1))) not in blocked
            ]
            if (
                refused is None and str(anchor) not in blocked and anchor in refusals
                and not failover_target_blocked(displays, anchor, now)
            ):
                # no account has fresh usage: the anchor (the caller's or the default) still serves
                listed.append(anchor)
            chosen = pick_child_account(
                anchor, displays, now, default=default, eligible=eligible,
                fallback=sorted(listed, key=lambda account: account != default), penalty=penalty,
            )
            if chosen is not None:
                return Choice(chosen, model)
        return None

    # -- writes --------------------------------------------------------------

    def commit(self, facts: Sequence[PoolFact]) -> bool:
        """Apply ``facts`` under the lock; False when below the epoch or nothing changed.

        A usable-again fact with an open class-exhausted alert then reviews that alert,
        after the lock is released.
        """
        with self._locked() as accounts_fd:
            if accounts_fd is None:
                return False
            now = time.time()
            base = prune(self._read(accounts_fd), now)
            after, woke = apply_facts(base, facts, now)
            if after == base:
                return False
            self._write(accounts_fd, after)
            if woke:
                _bump_wake(accounts_fd)
        if woke and after.alert is not None:
            # this commit already woke every held child
            self._review_alert(wake=False)
        return True

    def wake(self) -> None:
        """Bump ``pool.wake`` so every held child re-decides (a shared alert item closed)."""
        with self._locked() as accounts_fd:
            if accounts_fd is not None:
                _bump_wake(accounts_fd)

    def update_alert[T](self, decide: Callable[[PoolState], tuple[Mapping[str, object] | None, T]]) -> T | None:
        """Replace the alert with ``decide``'s under the lock; None below the epoch.

        ``decide`` is pure: it sees the pruned state and returns the new alert and a result.
        Attention I/O happens only after this returns, with the lock free.
        """
        with self._locked() as accounts_fd:
            if accounts_fd is None:
                return None
            state = prune(self._read(accounts_fd), time.time())
            alert, result = decide(state)
            if alert != state.alert:
                self._write(accounts_fd, replace(state, alert=alert))
            return result

    def _review_alert(self, *, wake: bool = True) -> None:
        from .pool_alert import review

        review(self._store, wake=wake)

    @contextmanager
    def _locked(self) -> Iterator[int | None]:
        """``accounts/`` with ``pool.lock`` held; None below the epoch or with no accounts directory."""
        from .store import AccountLoopThreadLockError

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise AccountLoopThreadLockError("account pool lock requested on an asyncio event-loop thread")
        store = self._store
        with open_writer(store.home, expected_identity=store._expected_identity) as lease, ExitStack() as stack:
            if not feature_enabled(lease.observed_epoch, StorageFeature.ACCOUNT_POOL):
                yield None
                return
            try:
                accounts_fd = stack.enter_context(child_directory(lease.directory_fd, "accounts"))
            except FileNotFoundError:
                yield None
                return
            fd = open_session_file(accounts_fd, POOL_LOCK, os.O_RDWR | os.O_CREAT)
            stack.callback(os.close, fd)
            os.fchmod(fd, 0o600)
            deadline = time.monotonic() + POOL_LOCK_TIMEOUT_SECONDS
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise PoolLockTimeout("account pool lock busy") from None
                    time.sleep(0.01)
            yield accounts_fd

    def _read(self, accounts_fd: int) -> PoolState:
        raw = _read_bounded(accounts_fd, POOL_FILE)
        if raw is None:
            state = PoolState()
        else:
            try:
                state = decode_pool(raw)
            except ValueError:
                _warn_malformed(accounts_fd)
                state = PoolState()
        self._seen_extra = state.extra_usage
        return state

    def _write(self, accounts_fd: int, state: PoolState) -> None:
        atomic_publish(accounts_fd, POOL_FILE, encode_pool(state))
        fsync_directory(accounts_fd)
        self._seen_extra = state.extra_usage


# the malformed pool files (device, inode, mtime) this process warned about: lock-free reads
# (``status`` polls) leave the file as it is until the next write, so each read must not warn again
_MALFORMED_WARNED: set[tuple[int, int, int]] = set()


def _warn_malformed(accounts_fd: int) -> None:
    try:
        info = os.stat(POOL_FILE, dir_fd=accounts_fd, follow_symlinks=False)
        key = (info.st_dev, info.st_ino, info.st_mtime_ns)
    except OSError:
        key = None
    if key is not None and key in _MALFORMED_WARNED:
        return
    if key is not None:
        if len(_MALFORMED_WARNED) >= 64:
            _MALFORMED_WARNED.clear()
        _MALFORMED_WARNED.add(key)
    logger.warning("account pool file is malformed; starting it empty")


def _read_bounded(accounts_fd: int, name: str) -> bytes | None:
    try:
        return read_optional_bytes(accounts_fd, name, limit=MAX_POOL_BYTES)
    except SessionFileTooLarge:
        return b""  # oversized decodes as malformed


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


class PoolMarks:
    """This process's write-behind queue: newest fact per (account, field), at most 64.

    ``put`` is memory only and safe on the event loop; a worker thread drains the
    queue into ``pool.json``. No caller awaits a drain; a failed write logs once
    and the facts are dropped (the session's own hold still gates it).
    """

    def __init__(self, pool: AccountPool) -> None:
        self._pool = pool
        self._lock = threading.Lock()
        self._facts: dict[tuple[str, FactField], PoolFact] = {}
        self._worker: threading.Thread | None = None
        self._failure_logged = False

    def mark(self, account: AccountId, cause: MarkCause, until: datetime) -> None:
        self._put(PoolFact(str(account), "mark", Mark(cause, until.timestamp())), account)

    def extra_usage(self, account: AccountId) -> None:
        self._put(PoolFact(str(account), "extra_usage", True), account)

    def logged_out(self, account: AccountId) -> None:
        """The provider refused this account's login; ``choose`` skips it until a newer login."""
        self._put(PoolFact(str(account), "login", time.time()), account)

    def served(self, account: AccountId, *, held: bool, extra_cleared: Collection[AccountId]) -> None:
        """A request on ``account`` succeeded: clear what this process knows was flagged. Memory only."""
        if held:
            self._put(PoolFact(str(account), "mark", None), account)
        seen = self._pool._seen_extra
        for other in {*extra_cleared, *((account,) if str(account) in seen else ())}:
            self._put(PoolFact(str(other), "extra_usage", None), other)

    def wait_idle(self, timeout: float) -> bool:
        """Join the current drain; for tests and short-lived processes. Off the event loop."""
        with self._lock:
            worker = self._worker
        if worker is not None:
            worker.join(timeout)
        return worker is None or not worker.is_alive()

    def _put(self, fact: PoolFact, account: AccountId) -> None:
        if account.provider not in _POOL_PROVIDERS:
            return
        with self._lock:
            self._facts.pop((fact.account, fact.field), None)
            self._facts[(fact.account, fact.field)] = fact
            while len(self._facts) > MAX_QUEUED_FACTS:
                del self._facts[next(iter(self._facts))]
            if self._worker is None:
                self._worker = threading.Thread(target=self._drain, name="zeta-account-pool", daemon=True)
                self._worker.start()

    def _drain(self) -> None:
        try:
            while True:
                with self._lock:
                    facts = list(self._facts.values())
                    self._facts.clear()
                    if not facts:
                        self._worker = None
                        return
                try:
                    self._pool.commit(facts)
                except (AccountError, OSError, StorageFormatError, ValueError) as exc:
                    if not self._failure_logged:
                        self._failure_logged = True
                        logger.warning("account pool write failed: %s", type(exc).__name__)
        finally:
            # an unexpected exit must not leave a dead worker that blocks every later drain
            with self._lock:
                if self._worker is threading.current_thread():
                    self._worker = None


# -- stored format -------------------------------------------------------------


def encode_pool(state: PoolState) -> bytes:
    value = {
        "version": 1,
        "picks": {
            account: [{"at": item.at, "model": item.model} for item in items]
            for account, items in sorted(state.picks.items())
        },
        "marks": {
            account: {"cause": mark.cause, "until": mark.until}
            for account, mark in sorted(state.marks.items())
        },
        "extra_usage": {account: True for account in sorted(state.extra_usage)},
        "login": dict(sorted(state.login.items())),
        "alert": None if state.alert is None else dict(state.alert),
    }
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def decode_pool(raw: bytes) -> PoolState:
    """Parse exactly version 1; anything else raises ValueError."""
    try:
        value = _dict(json.loads(raw))
        reject_unknown_keys(value, "account_pool")
        if type(value["version"]) is not int:
            raise ValueError
        require_closed_variant("account_pool.version", value["version"])
        picks = {
            _account(key): tuple(_pick(item) for item in _list(items, MAX_PICKS_PER_ACCOUNT))
            for key, items in _mapping(value["picks"]).items()
        }
        marks = {_account(key): _mark(item) for key, item in _mapping(value["marks"]).items()}
        extra = {_account(key): item for key, item in _mapping(value["extra_usage"]).items()}
        if any(item is not True for item in extra.values()):
            raise ValueError
        login = {_account(key): _number(item) for key, item in _mapping(value["login"]).items()}
        alert = None if value["alert"] is None else _alert(value["alert"])
    except (KeyError, TypeError, StorageFormatError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("malformed account pool") from exc
    return PoolState(picks, marks, frozenset(extra), login, alert)


def _bump_wake(accounts_fd: int) -> None:
    raw = _read_bounded(accounts_fd, POOL_WAKE)
    try:
        seq = _decode_wake(raw) if raw is not None else 0
    except ValueError:
        seq = 0
    atomic_publish(accounts_fd, POOL_WAKE, json.dumps({"version": 1, "seq": seq + 1}).encode())
    fsync_directory(accounts_fd)


def _decode_wake(raw: bytes) -> int:
    try:
        value = _dict(json.loads(raw))
        reject_unknown_keys(value, "account_pool_wake")
        if type(value["version"]) is not int:
            raise ValueError
        require_closed_variant("account_pool_wake.version", value["version"])
    except (KeyError, TypeError, StorageFormatError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("malformed pool wake") from exc
    seq = value["seq"]
    if type(seq) is not int or not 0 <= seq < 2**53:
        raise ValueError("malformed pool wake")
    return seq


def _dict(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError("not an object")
    return value


def _mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or len(value) > MAX_POOL_ACCOUNTS:
        raise ValueError
    return value


def _list(value: object, limit: int) -> list[object]:
    if not isinstance(value, list) or len(value) > limit:
        raise ValueError
    return value


def _account(key: str) -> str:
    provider, _, name = key.partition(":")
    account = AccountId(provider, name)
    if account.provider not in _POOL_PROVIDERS or str(account) != key:
        raise ValueError
    return key


def _number(value: object) -> float:
    if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
        raise ValueError
    return float(value)


def _text(value: object) -> str:
    if not isinstance(value, str) or not value or len(value) > _MAX_TEXT:
        raise ValueError
    return value


def _pick(value: object) -> Pick:
    value = _dict(value)
    reject_unknown_keys(value, "account_pool.pick")
    return Pick(_number(value["at"]), _text(value["model"]))


def _mark(value: object) -> Mark:
    value = _dict(value)
    reject_unknown_keys(value, "account_pool.mark")
    return Mark(require_closed_variant("account_pool.mark_cause", value["cause"]), _number(value["until"]))


def _alert(value: object) -> dict[str, object]:
    value = _dict(value)
    reject_unknown_keys(value, "account_pool.alert")
    accounts = [_account(item) for item in _list(value["accounts"], MAX_POOL_ACCOUNTS)]
    classes = [_text(item) for item in _list(value["classes"], MAX_ALERT_CLASSES)]
    refs = {_account(key): _text(item) for key, item in _mapping(value["refs"]).items()}
    optional = {name: None if value[name] is None else _text(value[name]) for name in ("session_id", "attention_id")}
    return {
        "episode": _text(value["episode"]), "accounts": accounts, "classes": classes, "refs": refs,
        **optional, "opened_at": _number(value["opened_at"]),
    }
