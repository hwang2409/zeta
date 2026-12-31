"""``zeta usage`` and the one projection that CLI, TUI ``/usage``, and serve share.

Every surface renders the same allowlisted payload of a ``query_usage`` result:
typed counters and identifier labels only, never paths, text, or accounts.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import textwrap
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal

from .usage_query import TokenStats, UsageResult

UsageBy = Literal["session", "model", "project"]
USAGE_GROUPS: tuple[UsageBy, ...] = ("session", "model", "project")
DEFAULT_SINCE = "7d"
ACCOUNT_NOTE = "observed only · historical account attribution unavailable"
_SINCE = re.compile(r"([1-9][0-9]{0,4})([mhdw])")
_UNITS = {"m": "minutes", "h": "hours", "d": "days", "w": "weeks"}
STAT_FIELDS = (
    "requests", "observed_input_tokens", "input_tokens", "cache_read_input_tokens",
    "cache_creation_input_tokens", "output_tokens", "reasoning_output_tokens", "total_tokens",
    "missing_input", "missing_output",
)
COVERAGE_FIELDS = (
    "readable_logs", "unreadable_logs", "capped_logs", "directory_gaps", "metadata_gaps",
    "inherited_rows", "unverified_origin_rows", "undated", "unknown_model", "unknown_project",
)


def parse_since(text: str | None) -> timedelta | None:
    """``7d``-style window up to 365 days; ``all`` (None) is lifetime. Raise ``ValueError``."""
    if text == "all":
        return None
    match = _SINCE.fullmatch(text) if isinstance(text, str) else None
    if match is None:
        raise ValueError("since must look like 30m, 24h, 7d, or 2w (or all for one session)")
    window = timedelta(**{_UNITS[match[2]]: int(match[1])})
    if window > timedelta(days=365):
        raise ValueError("since is at most 365d")
    return window


@dataclass(frozen=True, slots=True)
class UsageArgs:
    """The shared ``/usage`` grammar: ``[fleet] [--since 7d] [--by session|model|project]``."""

    fleet: bool = False
    since: str = DEFAULT_SINCE
    by: UsageBy = "session"

    def command(self) -> str:
        return f"/usage{' fleet' if self.fleet else ''} --since {self.since} --by {self.by}"


SLASH_USAGE = "usage: /usage [fleet] [--since 7d] [--by session|model|project]"


def parse_usage_args(args: str) -> UsageArgs | str:
    """Parse slash arguments; a string is the usage error to show."""
    words = args.split()
    fleet = since = by = None
    while words:
        word = words.pop(0)
        if word == "fleet" and fleet is None:
            fleet = True
        elif word in ("--since", "--by") and words:
            value = words.pop(0)
            if word == "--since" and since is None:
                since = value
            elif word == "--by" and by is None and value in USAGE_GROUPS:
                by = value
            else:
                return SLASH_USAGE
        else:
            return SLASH_USAGE
    try:
        if parse_since(since or DEFAULT_SINCE) is None and fleet:
            return "usage: lifetime (--since all) needs one session, not fleet"
    except ValueError as exc:
        return f"{SLASH_USAGE}\n{exc}"
    return UsageArgs(bool(fleet), since or DEFAULT_SINCE, by or "session")


def _key(by: str, key: tuple[str | None, ...]) -> dict[str, str | None]:
    if by == "model":
        return {"provider": key[0], "model": key[1]}
    return {"session_id" if by == "session" else "project_id": key[0]}


def _stats(stats: TokenStats) -> dict[str, int | None]:
    return {name: getattr(stats, name) for name in STAT_FIELDS}


def ordered_rows(result: UsageResult) -> list[dict[str, Any]]:
    """Rows with their sort keys: observed tokens descending, then label descending."""
    rows = []
    for row in result.rows:
        stats = _stats(row.stats)
        rows.append({
            "key": _key(result.group, row.key), **stats,
            "sort_tokens": (stats["observed_input_tokens"] or 0) + (stats["output_tokens"] or 0),
            "sort_key": json.dumps(list(row.key)),
        })
    rows.sort(key=lambda row: (row["sort_tokens"], row["sort_key"]), reverse=True)
    return rows


def public_row(row: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in row.items() if not name.startswith("sort_")}


def usage_payload(
    result: UsageResult, *, scope: str, since: str, rows: list[dict[str, Any]] | None = None,
    scope_unresolved: bool = False,
) -> dict[str, Any]:
    """The allowlisted wire and ``--json`` shape. ``scope_unresolved`` marks rows withheld for unknown authorization."""
    coverage = {name: getattr(result.coverage, name) for name in COVERAGE_FIELDS}
    partial = result.coverage.partial or scope_unresolved
    coverage["partial"] = partial
    total = _stats(result.total)
    if scope_unresolved:
        total["total_tokens"] = None
    return {
        "scope": scope,
        "since": since,
        "start": None if result.start is None else result.start.isoformat(),
        "as_of": result.as_of.isoformat(),
        "by": result.group,
        "rows": [public_row(row) for row in (ordered_rows(result) if rows is None else rows)],
        "total": total,
        "coverage": coverage,
        "account_attribution": "unavailable",
    }


_SCOPE_TITLES = {
    "session": "viewed session", "home": "local home", "project": "authorized project",
}


def _number(value: int | None) -> str:
    return "?" if value is None else f"{value:,}"


def _label(by: str, key: dict[str, str | None]) -> str:
    if by == "model":
        return "/".join(part or "unknown" for part in (key["provider"], key["model"]))
    value = next(iter(key.values()))
    return "unknown" if value is None else value[:12] if by == "session" else value


def short_handle(handle: str) -> str:
    root, _, children = handle.partition(":")
    return root[:8] + (f":{children}" if children else "")


def render_usage(
    payload: dict[str, Any], width: int, *, more: int = 0, target: str | None = None,
) -> list[tuple[str, str]]:
    """Styled text lines: ``title``, ``dim``, ``warn``, ``row``, ``total``. Warning and totals survive any width."""
    width = max(20, width)
    since = "lifetime" if payload["since"] == "all" else f"last {payload['since']}"
    scope = _SCOPE_TITLES[payload["scope"]] + ("" if target is None else f" {short_handle(target)}")
    lines = [("title", f"usage   [{scope}]   {since}   group: {payload['by']}")]
    lines.append(("dim", ACCOUNT_NOTE))
    coverage, total = payload["coverage"], payload["total"]
    if coverage["partial"]:
        gaps = [f"{coverage[name]} {name.replace('_', ' ')}" for name in COVERAGE_FIELDS[1:7] if coverage[name]]
        missing = total["missing_input"] + total["missing_output"]
        if missing:
            gaps.append(f"{missing} missing counters")
        warning = "partial coverage: totals are lower bounds, not exact" + (f" ({', '.join(gaps)})" if gaps else "")
        lines += [("warn", part) for part in textwrap.wrap(warning, width)]
    numbers = 33
    stacked = width < numbers + 10
    label_width = width if stacked else width - numbers - 1

    def table(style: str, label: str, values: tuple[int | None, ...]) -> list[tuple[str, str]]:
        cells = f"{_number(values[0]):>11}{_number(values[1]):>12}{_number(values[2]):>10}"
        if stacked:
            return [(style, label[:width]), (style, cells.strip().rjust(min(width, numbers)))]
        return [(style, f"{label[:label_width]:<{label_width}} {cells}")]

    lines.append(("dim", (
        "input / output / requests" if stacked
        else f"{payload['by']:<{label_width}} {'input':>11}{'output':>12}{'requests':>10}"
    )))
    for row in payload["rows"]:
        lines += table("row", _label(payload["by"], row["key"]),
                       (row["observed_input_tokens"], row["output_tokens"], row["requests"]))
    if more:
        lines.append(("dim", f"{more} more rows"))
    if not payload["rows"]:
        lines.append(("dim", "no retained completions in this window"))
    lines.append(("dim", "─" * min(width, label_width + numbers + 1)))
    label = "known usage (lower bound)" if coverage["partial"] else "known usage"
    lines += table("total", label, (total["observed_input_tokens"], total["output_tokens"], total["requests"]))
    if total["total_tokens"] is not None:
        lines.append(("total", f"total tokens {_number(total['total_tokens'])}"))
    split = (
        f"cache read {_number(total['cache_read_input_tokens'])} · cache write "
        f"{_number(total['cache_creation_input_tokens'])} · reasoning {_number(total['reasoning_output_tokens'])}"
    )
    lines += [("dim", part) for part in textwrap.wrap(split, width)]
    return lines


def add_subcommand(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "usage", help="retained token usage across this zeta home",
        description=f"Sum retained native completions in this zeta home. {ACCOUNT_NOTE}, so there is no --by account.",
    )
    parser.add_argument("--since", default=DEFAULT_SINCE, help="window such as 30m, 24h, 7d, or 2w (default 7d)")
    parser.add_argument("--by", choices=USAGE_GROUPS, default="session")
    parser.add_argument("--json", action="store_true")


def run(args: argparse.Namespace) -> int:
    from ..core.session import env_home
    from .usage_query import query_usage

    try:
        since = parse_since(args.since)
        if since is None:
            raise ValueError("lifetime needs one session: use zeta session stats")
    except ValueError as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return 2
    result = query_usage(env_home(), since=since, group=args.by)
    payload = usage_payload(result, scope="home", since=args.since)
    if args.json:
        print(json.dumps(payload, sort_keys=True))
    else:
        width = min(100, shutil.get_terminal_size((100, 24)).columns)
        print("\n".join(text for _style, text in render_usage(payload, width)))
    return 0
