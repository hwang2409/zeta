"""Compact named-account picker for ``/accounts``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from rich.console import Group
from rich.panel import Panel
from rich.text import Text

from ...accounts import AccountId
from ...accounts.pool import PoolAccountRow, PoolStatus
from ...accounts.usage import UsageState, format_usage_lines
from ...providers.rate_limit_hold import local_stamp
from .. import theme
from ..cards.picker_card import HINT_MARKER, SELECTED_MARKER

HINT = f"{HINT_MARKER} · enter · l login · x logout · r refresh · d default · n rename · esc"
VIEW_ONLY_HINT = f"{HINT_MARKER} · r refresh · esc"


@dataclass
class AccountsPicker:
    accounts: tuple[AccountId, ...]
    selected: dict[str, AccountId]
    defaults: dict[str, AccountId]
    details: dict[AccountId, str] | None = None
    labels: dict[AccountId, str] | None = None
    usages: dict[AccountId, UsageState] | None = None
    unavailable: set[AccountId] | None = None
    switching_unavailable: str | None = None
    background_notice: str | None = None
    refreshing: bool = False
    logout_confirmation: AccountId | None = None
    pool: PoolStatus | None = None
    classes: tuple[tuple[str, tuple[str, ...]], ...] = ()
    index: int = 0

    @property
    def highlighted(self) -> AccountId:
        return self.accounts[self.index]

    def move(self, delta: int) -> None:
        self.index = (self.index + delta) % len(self.accounts)
        self.logout_confirmation = None

    def _render_account_row(self, account: AccountId, position: int) -> list[Text]:
        highlighted = position == self.index
        label = (self.labels or {}).get(account, account.name)
        line = Text.assemble(
            (SELECTED_MARKER if highlighted else "  ", theme.ACCENT),
            (
                f"{account.provider}:{label}",
                theme.COMMAND if highlighted else theme.BODY,
            ),
        )
        if self.details and (detail := self.details.get(account)):
            line.append(f"  {detail}", style=theme.DIM)
        if self.unavailable and account in self.unavailable:
            line.append("  unavailable: credentials missing", style=theme.WARNING)
        markers = []
        if self.selected.get(account.provider) == account:
            markers.append("● current")
        if self.defaults.get(account.provider) == account:
            markers.append("★ default")
        if markers:
            line.append(f"  {'  '.join(markers)}", style=theme.DIM)
        rows = [line]
        pool_row = next((row for row in self.pool.accounts if row.account == account), None) if self.pool else None
        if pool_row is not None and (facts := pool_facts(pool_row)):
            rows.append(Text(f"    pool: {facts}", style=theme.DIM))
        if self.usages and (usage := self.usages.get(account)):
            rows.extend(
                Text(f"    {usage_line}", style=theme.DIM)
                for usage_line in format_usage_lines(usage)
            )
        return rows

    def render(self) -> Panel:
        rows: list[Text] = [Text("select an account", style=theme.COMMAND)]
        if self.pool is not None:
            rows.append(Text(pool_summary(self.pool), style=theme.DIM))
            rows.extend(Text(class_row(name, models, self.pool), style=theme.DIM) for name, models in self.classes)
        for position, account in enumerate(self.accounts):
            rows.extend(self._render_account_row(account, position))
        if self.refreshing:
            rows.append(Text("refreshing stale accounts…", style=theme.DIM))
        if self.logout_confirmation is not None:
            rows.append(
                Text(
                    f"press x again to log out {self.logout_confirmation}",
                    style=theme.WARNING,
                )
            )
        if self.switching_unavailable is not None:
            rows.append(Text(f"view only · {self.switching_unavailable}", style=theme.WARNING))
        elif self.background_notice is not None:
            rows.append(Text(self.background_notice, style=theme.DIM))
        rows.append(
            Text(
                VIEW_ONLY_HINT if self.switching_unavailable is not None else HINT,
                style=theme.AFFORDANCE,
            )
        )
        return Panel(
            Group(*rows),
            border_style=theme.ACCENT,
            style=theme.CARD_BG,
            padding=(0, 1),
            expand=True,
        )


def _count(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def pool_facts(row: PoolAccountRow) -> str:
    """What the machine-wide pool knows about one account, or "" when nothing."""
    facts = []
    if row.mark is not None:
        kind = "rate-limited" if row.mark.cause == "rate_limit" else "usage limit"
        facts.append(f"{kind} until {local_stamp(datetime.fromtimestamp(row.mark.until, UTC))}")
    if row.login_since is not None:
        facts.append("login required")
    if row.extra_usage:
        facts.append("extra usage refused")
    if row.picks:
        facts.append(_count(row.picks, "live pick"))
    return " · ".join(facts)


def class_row(name: str, models: tuple[str, ...], pool: PoolStatus) -> str:
    """One model class in failover order, with how many accounts each model could move to now."""
    from ...accounts.pins import account_provider
    from ...models.catalog import provider_for_model

    def ready(model: str) -> int:
        try:
            provider = account_provider(provider_for_model(model))
        except ValueError:
            return 0
        return sum(
            1 for row in pool.accounts
            if row.account.provider == provider and row.mark is None and row.login_since is None
            and not row.extra_usage and (row.headroom is None or row.headroom > 0)
        )

    walk = " -> ".join(f"{model} ({ready(model)} ready)" for model in models) or "no usable model"
    return f"class {name} · {walk}"


def pool_summary(pool: PoolStatus) -> str:
    """The pool row: accounts, live picks, and accounts automatic choices skip."""
    picks = sum(row.picks for row in pool.accounts)
    skipped = sum(
        1 for row in pool.accounts if row.mark is not None or row.login_since is not None or row.extra_usage
    )
    parts = ["pool", _count(len(pool.accounts), "account"), _count(picks, "live pick"), f"{skipped} skipped"]
    if pool.alert is not None:
        parts.append("a model class is exhausted")
    return " · ".join(parts)
