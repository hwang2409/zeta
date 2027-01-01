"""One host-wide attention item while model classes have no usable account (ZETA-630 S6).

```
 Exhausted (any process)                      a usable-again fact (login clear, mark clear,
   class_exhausted(store, session_dir, ...)      a pick of a listed account): review(store)
          \\                                        /
           v                                      v
   pool.update_alert under pool.lock (leaf): read accounts and usage first; inside only
   pool.json; mint, extend, narrow, or close the one alert; returns File/Resolve actions
          |  lock released
          v
   AttentionStore.request(<recorded id>) in the recorded root session (idempotent),
   revise on a change, or AttentionReplies.resolve_local; then re-read the alert:
   an episode closed meanwhile resolves the item just filed (the orphan race)
```

The alert is keyed on the exhausted account set, not a class: every class that runs
out on the same accounts extends one item. The item is ``deferred`` (only the operator
can log in or wait). Its ``why`` names the classes and, per account, the reset time or
"needs login" with host commands, plus a web login link ``<web origin>/#/login/<ref>``
only when a running serve has a web origin and offers device pairing and remote login.
A ref grants nothing; it dies when its account logs in or the episode closes. No token,
code, callback URL, user code, or login identity enters the item, a log, or an event.

Any listed account usable again closes the item (some class can run again); a waiting
child whose class is still out files a new episode on its next Deciding pass. A status
change that frees nothing (a login whose usage is still spent) revises the text.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from ..storage_format import (
    StorageFeature,
    StorageFormatError,
    feature_enabled,
    open_reader,
)
from .pool import MAX_ALERT_CLASSES, MAX_POOL_ACCOUNTS, PoolState
from .registry import AccountError

if TYPE_CHECKING:
    from .availability import AccountDisplay
    from .store import AccountStore

logger = logging.getLogger(__name__)

ALERT_LANE = "account_pool"
# the held child's own refusal is written behind; wait this long for it before the claim
DRAIN_WAIT_SECONDS = 2.0
MAX_DISCOVERY_BYTES = 64 * 1024
_MAX_ORIGIN = 200
_MAX_CLASS = 128
_MORE_TAIL = " +256 more: see /accounts."
_POOL_PROVIDERS = frozenset({"anthropic", "codex"})


@dataclass(frozen=True, slots=True)
class Blocked:
    """Why an account cannot serve: a required login, and when its spent usage resets (if known)."""

    login: bool
    until: float | None


@dataclass(frozen=True, slots=True)
class File:
    session_id: str
    attention_id: str
    episode: str


@dataclass(frozen=True, slots=True)
class Resolve:
    session_id: str
    attention_id: str
    decision: str


type Status = Blocked | None
type Action = File | Resolve


def alert_attention_id(episode: str) -> str:
    return hashlib.sha256(f"account_pool\0{episode}".encode()).hexdigest()[:32]


def root_session(store: AccountStore, session_dir: Path) -> str | None:
    """The root session id of a session or child directory in the account home, else None.

    The alert records only a session id, so every item lives in the account home's
    sessions: a process of another zeta home sharing this account home files nothing.
    """
    try:
        relative = session_dir.resolve().relative_to((store.home / "sessions").resolve())
    except (OSError, ValueError):
        return None
    return relative.parts[0] if relative.parts else None


# -- entry points (off the event loop; never raise) -----------------------------


def class_exhausted(store: AccountStore, session_dir: Path, class_name: str, models: Sequence[str]) -> None:
    """The Exhausted hook: file or extend the one item for ``class_name``'s spent accounts."""
    root = root_session(store, session_dir)
    if root is None:
        return
    try:
        store.pool.marks.wait_idle(DRAIN_WAIT_SECONDS)
        # pool.json bounds each stored class name
        _run(store, (root, _providers(models), _clip(class_name, _MAX_CLASS)))
    except (AccountError, OSError, ValueError, StorageFormatError) as exc:
        logger.warning("account pool alert failed: %s", type(exc).__name__)


def review(store: AccountStore, *, wake: bool) -> None:
    """A pool reader saw a usable-again fact: close or narrow the open alert's item.

    With ``wake`` (the caller woke no one), closing an item that lists several classes
    bumps ``pool.wake`` once, so held children of a class still out re-decide and file
    a new item. Filing never wakes, so this cannot loop.
    """
    try:
        state = store.pool.read()
        if state is not None and state.alert is not None and _run(store, None) and wake:
            store.pool.wake()
    except (AccountError, OSError, ValueError, StorageFormatError) as exc:
        logger.warning("account pool alert review failed: %s", type(exc).__name__)


# -- the lock transaction -------------------------------------------------------


type Claim = tuple[str, frozenset[str], str]


def _run(store: AccountStore, claim: Claim | None, *, retry: bool = True) -> bool:
    """One alert transaction and its attention I/O; True when it closed an item listing several classes."""
    from .pool import _mtime

    sessions_dir = store.home / "sessions"
    displays = [item for item in store.list_display() if item.account.provider in _POOL_PROVIDERS]
    credentials = {str(item.account): _mtime(store.credential_path(item.account)) for item in displays}
    now = time.time()

    def decide(state: PoolState):
        statuses = account_statuses(displays, state, credentials, now)
        alert, actions = next_alert(state.alert, statuses, claim, now)
        shared = state.alert is not None and len(_strings(state.alert["classes"])) > 1 and (
            alert is None or alert["episode"] != state.alert["episode"]
        )
        return alert, (alert, actions, statuses, shared)

    outcome = store.pool.update_alert(decide)
    if outcome is None:
        return False
    alert, actions, statuses, shared = outcome
    for action in actions:
        if isinstance(action, Resolve):
            _resolve(sessions_dir, action)
            continue
        assert alert is not None
        filed = _file(sessions_dir, action, alert, statuses)
        if filed is None:
            # the recorded session is gone or someone else closed the item: end that episode
            store.pool.update_alert(lambda state, episode=action.episode: (
                None if state.alert is not None and state.alert["episode"] == episode else state.alert, None,
            ))
            if claim is not None and retry and _still_out(store, claim):
                _run(store, claim, retry=False)
            continue
        current = store.pool.read()
        if current is None or current.alert is None or current.alert["episode"] != action.episode:
            # a reviewer closed this episode between the claim and the request: no orphan item
            _resolve(sessions_dir, Resolve(action.session_id, action.attention_id, "accounts available again"))
    return shared


def account_statuses(
    displays: Sequence[AccountDisplay], state: PoolState, credentials: Mapping[str, float | None], now: float,
) -> dict[str, Status]:
    """Per pool account: why it cannot serve, or None when nothing in the pool or usage blocks it."""
    moment = datetime.fromtimestamp(now, UTC)
    statuses: dict[str, Status] = {}
    for item in displays:
        key = str(item.account)
        since = state.login.get(key)
        # the same stale rule as ``choose``: a login newer than the flag clears it
        login = not item.available or (
            since is not None and ((mtime := credentials.get(key)) is None or mtime <= since)
        )
        ends = [state.marks[key].until] if key in state.marks else []
        spent = item.usage.exhausted_until(moment) if item.usage is not None else None
        if spent is not None:
            ends.append(spent.timestamp())
        out = key in state.extra_usage or item.extra_usage_rejected
        statuses[key] = Blocked(login, max(ends) if ends else None) if login or ends or out else None
    # usage belongs to the provider login: a blocked name blocks every name of that login
    for item in displays:
        key = str(item.account)
        if statuses[key] is None and item.identity is not None:
            statuses[key] = next((
                statuses[str(other.account)] for other in displays
                if other.identity == item.identity and statuses[str(other.account)] is not None
            ), None)
    return statuses


def next_alert(
    alert: Mapping[str, object] | None, statuses: Mapping[str, Status], claim: Claim | None, now: float,
) -> tuple[Mapping[str, object] | None, list[Action]]:
    """The pure alert step: close it when a listed account serves again, then file or extend a claim."""
    alert, actions = _close_or_narrow(alert, statuses, refile=claim is None)
    if claim is None:
        return alert, actions
    return _extend(alert, actions, statuses, claim, now)


def _close_or_narrow(
    alert: Mapping[str, object] | None, statuses: Mapping[str, Status], *, refile: bool,
) -> tuple[Mapping[str, object] | None, list[Action]]:
    """Close the alert when a listed account serves again (or none is left), else drop dead accounts and refs."""
    actions: list[Action] = []
    if alert is not None:
        listed = [account for account in _strings(alert["accounts"]) if account in statuses]
        recovered = [account for account in listed if statuses[account] is None]
        session_id, attention_id = alert["session_id"], alert["attention_id"]
        if recovered or not listed:
            if isinstance(session_id, str) and isinstance(attention_id, str):
                decision = f"accounts available again: {', '.join(recovered)}" if recovered else "accounts removed"
                actions.append(Resolve(session_id, attention_id, decision))
            alert = None
        else:
            refs = _refs(alert)
            alert = {
                **alert, "accounts": listed,
                # a ref dies when its account logs in
                "refs": {account: ref for account, ref in refs.items() if _needs_login(statuses.get(account))},
            }
            if refile and isinstance(session_id, str) and isinstance(attention_id, str):
                actions.append(File(session_id, attention_id, str(alert["episode"])))
    return alert, actions


def _extend(
    alert: Mapping[str, object] | None, actions: list[Action], statuses: Mapping[str, Status], claim: Claim, now: float,
) -> tuple[Mapping[str, object] | None, list[Action]]:
    """Mint an episode or add the claimer's spent accounts and class to the open one."""
    owner, providers, class_name = claim
    spent = sorted(
        account for account, status in statuses.items()
        if status is not None and account.partition(":")[0] in providers
    )
    if not spent:
        return alert, actions
    if alert is None:
        episode = uuid.uuid4().hex
        alert = {
            "episode": episode, "accounts": [], "classes": [], "refs": {},
            "session_id": owner, "attention_id": alert_attention_id(episode), "opened_at": now,
        }
    accounts = sorted({*_strings(alert["accounts"]), *spent})[:MAX_POOL_ACCOUNTS]
    classes = _strings(alert["classes"])
    if class_name not in classes and len(classes) < MAX_ALERT_CLASSES:
        classes = [*classes, class_name]
    refs = _refs(alert)
    refs.update({
        account: uuid.uuid4().hex[:16] for account in accounts
        if account not in refs and _needs_login(statuses.get(account))
    })
    session_id = alert["session_id"] if isinstance(alert["session_id"], str) else owner
    episode = str(alert["episode"])
    alert = {
        **alert, "accounts": accounts, "classes": classes, "refs": refs,
        "session_id": session_id, "attention_id": alert_attention_id(episode),
    }
    actions.append(File(session_id, alert_attention_id(episode), episode))
    return alert, actions


def _still_out(store: AccountStore, claim: Claim) -> bool:
    """Whether every account of the claimer's providers is still blocked (fresh reads)."""
    from .pool import _mtime

    state = store.pool.read()
    if state is None:
        return False
    displays = [item for item in store.list_display() if item.account.provider in claim[1]]
    credentials = {str(item.account): _mtime(store.credential_path(item.account)) for item in displays}
    statuses = account_statuses(displays, state, credentials, time.time())
    return bool(statuses) and all(status is not None for status in statuses.values())


# -- attention I/O (pool.lock is free) -------------------------------------------


def _file(sessions_dir: Path, action: File, alert: Mapping[str, object], statuses: Mapping[str, Status]):
    """Request the recorded item (idempotent) and keep its why current; None when it cannot stand."""
    from ..attention_records import AttentionStore, observed_epoch_for_session
    from ..core.session import SessionError, read_session_metadata

    try:
        metadata = read_session_metadata(sessions_dir, action.session_id)
    except SessionError:
        return None
    session_dir = sessions_dir / action.session_id
    title, why = alert_text(alert, statuses, web_origin(sessions_dir.parent))
    attention = AttentionStore(session_dir, writer_epoch=observed_epoch_for_session(session_dir))
    record = attention.request(
        session_id=action.session_id, project_id=metadata.project_id, entry_id=None, entry_seq=None,
        title=title, why=why, lane=ALERT_LANE, kind="deferred", attention_id=action.attention_id,
    )
    if record.status != "open":
        return None
    if (record.title, record.why) == (title, why):
        return record
    return attention.revise(action.attention_id, title=title, why=why)


def _resolve(sessions_dir: Path, action: Resolve) -> None:
    from ..attention_records import AttentionStore, Loaded, observed_epoch_for_session
    from ..attention_replies import AttentionReplies, ReplyConflict

    session_dir = sessions_dir / action.session_id
    if not (session_dir / "meta.json").is_file():
        return
    state = AttentionStore(session_dir, writer_epoch=observed_epoch_for_session(session_dir)).record_state(
        action.attention_id,
    )
    if not isinstance(state, Loaded) or state.value.status != "open":
        return  # never filed (a crash between the claim and the request), or closed already
    try:
        AttentionReplies(sessions_dir.parent, action.session_id).resolve_local(action.attention_id, action.decision)
    except (ReplyConflict, RuntimeError) as exc:
        logger.warning("account pool alert stays open: %s", type(exc).__name__)


def alert_text(
    alert: Mapping[str, object], statuses: Mapping[str, Status], origin: str | None,
) -> tuple[str, str]:
    """The item's one-line ask and its bounded why."""
    from ..attention_records import MAX_ASK_CHARS, MAX_WHY_CHARS

    classes = ", ".join(_strings(alert["classes"]))
    refs = _refs(alert)
    title = _clip(f"deferred: no usable account for model class {classes}", MAX_ASK_CHARS)
    parts = [
        _clip(f"Every account of model class {classes} is out.", MAX_WHY_CHARS // 3),
        "Waiting children continue by themselves once one is usable.",
    ]
    lines = []
    for account in _strings(alert["accounts"]):
        status = statuses.get(account)
        if status is None:
            continue
        provider, _, name = account.partition(":")
        if status.login:
            link = f"{origin}/#/login/{refs[account]} or " if origin and account in refs else ""
            lines.append(
                f"{account} needs login: {link}on the host `zeta login {provider} --account {name} --replace`"
                f" or TUI `/accounts login {provider} {name}`."
            )
        elif status.until is not None:
            lines.append(f"{account} resets {datetime.fromtimestamp(status.until, UTC):%Y-%m-%d %H:%M} UTC.")
        else:
            lines.append(f"{account} is out of usage.")
    if not any(_needs_login(statuses.get(account)) for account in _strings(alert["accounts"])):
        parts.append("To add an account on the host: `zeta login <provider> --account <name>` or TUI `/accounts login`.")
    why = " ".join(parts)
    for index, line in enumerate(lines):
        # room for the tail is kept while lines remain, so the tail always fits
        tail = _MORE_TAIL if index < len(lines) - 1 else ""
        if len(why) + 1 + len(line) + len(tail) > MAX_WHY_CHARS:
            why += f" +{len(lines) - index} more: see /accounts."
            break
        why += " " + line
    return title, why


def web_origin(home: Path) -> str | None:
    """The web login origin of a running serve on ``home``, or None.

    Only when its discovery record names a ``web_origin``, offers device pairing
    (``web_devices_v1``), and the home is at the pool epoch (``account_login_remote_v1``).
    Reads three keys of the record; nothing from it is logged.
    """
    try:
        with open_reader(home) as epoch:
            if not feature_enabled(epoch, StorageFeature.ACCOUNT_POOL):
                return None
        fd = os.open(home / "run" / "serve.ws.json", os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            raw = stream.read(MAX_DISCOVERY_BYTES + 1)
        value = json.loads(raw) if len(raw) <= MAX_DISCOVERY_BYTES else None
    except (OSError, ValueError, StorageFormatError):
        return None
    if not isinstance(value, dict):
        return None
    origin, auth, pid = value.get("web_origin"), value.get("ws_auth"), value.get("pid")
    if not isinstance(auth, list) or "device" not in auth or type(pid) is not int or not _alive(pid):
        return None
    return _origin(origin)


def _origin(value: object) -> str | None:
    if not isinstance(value, str) or len(value) > _MAX_ORIGIN or not value.isprintable():
        return None
    try:
        parts = urlsplit(value)
    except ValueError:
        return None
    if (
        parts.scheme not in {"http", "https"} or not parts.hostname or "@" in parts.netloc
        or parts.path not in {"", "/"} or parts.query or parts.fragment
    ):
        return None
    return f"{parts.scheme}://{parts.netloc}"


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _providers(models: Sequence[str]) -> frozenset[str]:
    from ..models.catalog import provider_for_model
    from .pins import account_provider

    providers = set()
    for model in models:
        try:
            providers.add(account_provider(provider_for_model(model)))
        except ValueError:
            continue
    return frozenset(providers & _POOL_PROVIDERS)


def _needs_login(status: Status) -> bool:
    return status is not None and status.login


def _refs(alert: Mapping[str, object]) -> dict[str, str]:
    refs = alert["refs"]
    return {str(key): str(value) for key, value in refs.items()} if isinstance(refs, Mapping) else {}


def _strings(value: object) -> list[str]:
    return [str(item) for item in value] if isinstance(value, Collection) and not isinstance(value, str) else []


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"
