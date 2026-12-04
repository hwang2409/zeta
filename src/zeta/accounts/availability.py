from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .store import AccountId, AccountStore


@dataclass(frozen=True, slots=True)
class AccountDisplay:
    account: AccountId
    label: str
    detail: str | None = None
    usage: Any = None
    available: bool = True

    def __str__(self) -> str:
        return f"{self.account.provider}:{self.label}"


def catalog_display(value: Mapping[str, Any]) -> list[AccountDisplay]:
    from .store import AccountId

    labels = value["labels"]
    labels_get = labels.get
    result: list[AccountDisplay] = []
    append = result.append
    for key in value["accounts"]:
        provider, name = key.split(":", 1)
        append(AccountDisplay(AccountId(provider, name), labels_get(key, name)))
    return result


def list_display(store: AccountStore) -> list[AccountDisplay]:
    from .store import _listed_tokens
    from .usage import read_usage

    result: list[AccountDisplay] = []
    append = result.append
    catalog = store.list_catalog()
    with store._home() as home_fd:
        for item in catalog:
            tokens = _listed_tokens(home_fd, item.account)
            if tokens:
                email = tokens.email
                workspace = tokens.workspace
                if email and workspace:
                    detail: str | None = f"{email} · {workspace}"
                else:
                    detail = email or workspace or None
            else:
                detail = None
            append(
                AccountDisplay(
                    item.account,
                    item.label,
                    detail,
                    read_usage(store, item.account),
                    tokens is not None,
                )
            )
    return result
