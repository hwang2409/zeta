"""The one owner of advisory writes into ``accounts/<provider>/<name>/`` (ZETA-648)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from .registry import AccountId
from .store import (
    AccountCredentialLockTimeoutError,
    AccountStore,
    _bounded_guard,
    _open_account_directory,
)

logger = logging.getLogger(__name__)

# An advisory account file (usage, model listing) waits at most this long for the
# registry lock; registry holders never wait on the network, so this is only a stuck holder.
ACCOUNT_FILE_WAIT_SECONDS = 5.0


def write_account_file(
    store: AccountStore,
    account: AccountId,
    write: Callable[[int, int, dict[str, Any]], bool],
) -> bool:
    """Run ``write(home_fd, account_fd, registry)`` under the registry lock.

    Login, logout, and credential publication change the account directory under
    the registry lock. Every other writer (usage, model listings) runs here, under
    the same lock and only while the account is registered, so logout never sees a
    file appear or vanish while it validates and removes the directory, and a write
    after logout never recreates it. The data is advisory: after
    ``ACCOUNT_FILE_WAIT_SECONDS`` without the lock, or for an account that is gone,
    nothing is written and this returns False. Off the event loop only.
    """

    try:
        with _bounded_guard(lambda: _registry_home(store), ACCOUNT_FILE_WAIT_SECONDS) as home_fd:
            registry = store._read_registry(home_fd)
            if str(account) not in registry["accounts"]:
                return False  # logged out: never recreate its directory
            with _open_account_directory(home_fd, account) as account_fd:
                return write(home_fd, account_fd, registry)
    except AccountCredentialLockTimeoutError:
        logger.warning("skipped an account file write: the account registry stayed locked")
        return False
    except FileNotFoundError:
        return False  # its directory is gone: never recreate it


@contextmanager
def _registry_home(store: AccountStore) -> Iterator[int]:
    with store._home() as home_fd, store._lock_at(home_fd, ".accounts.lock", wait=False):
        yield home_fd
