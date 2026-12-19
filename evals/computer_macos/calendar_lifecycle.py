"""Scripted UI setup and teardown for the local ``zeta-eval`` Calendar."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .checks import check_calendar_export_local

CALENDAR_BUNDLE_ID = "com.apple.iCal"
EVAL_CALENDAR_NAME = "zeta-eval"
CALENDAR_SETUP_ICS = "zeta-eval-setup.ics"
CALENDAR_LIFECYCLE_MAX_TURNS = 15
CALENDAR_LIFECYCLE_TIMEOUT_S = 180.0

CALENDAR_SETUP_PROMPT_TEMPLATE = (
    "In Calendar, prepare a local calendar named `zeta-eval` under the `On My Mac` section:\n"
    "1. Inspect the Calendar sidebar. Never create, select, or modify any calendar under "
    "iCloud, Google, Exchange, Yahoo, or any other synced account.\n"
    "2. If `On My Mac` is not available (for example, File > New Calendar only offers synced "
    "accounts and no `On My Mac` option), stop immediately without creating a calendar and "
    "reply starting with `ACCOUNT_ONLY: <reason>`.\n"
    "3. Otherwise, create a new calendar named `zeta-eval` under `On My Mac` (if `zeta-eval` "
    "already exists under `On My Mac`, select it). Confirm it is listed directly under "
    "`On My Mac` and not under any synced account.\n"
    "4. Select `zeta-eval` under `On My Mac` and export it via File > Export > Export... to "
    "`{fixture_dir}/zeta-eval-setup.ics`.\n"
    "5. Once exported, reply starting with `LOCAL_OK: zeta-eval`. If blocked, reply starting "
    "with `BLOCKED: <reason>`."
)

CALENDAR_TEARDOWN_PROMPT = (
    "In Calendar, locate the local calendar named `zeta-eval` under the `On My Mac` section "
    "in the sidebar and delete it (confirming the delete prompt). Never delete or modify any "
    "calendar under iCloud, Google, or any other synced account. "
    "Reply starting with `DELETED_LOCAL: zeta-eval` when finished, or `BLOCKED: <reason>` "
    "if you cannot delete it."
)


@dataclass(frozen=True, slots=True)
class CalendarSessionOutcome:
    """Result returned by the runner's shared headless session helper."""

    ok: bool
    error: str | None
    final_message: str | None
    session_ran: bool = True
    quota_hold: bool = False
    account: str | None = None
    tokens: dict[str, int] | None = None


@dataclass(frozen=True, slots=True)
class CalendarSetupResult:
    """Outcome of creating and verifying the local ``zeta-eval`` calendar."""

    ok: bool
    reason: str | None
    needs_teardown: bool
    account: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "needs_teardown": self.needs_teardown,
            "account": self.account,
        }


@dataclass(frozen=True, slots=True)
class CalendarTeardownResult:
    """Outcome of deleting the local ``zeta-eval`` calendar after a run."""

    ok: bool
    reason: str | None
    account: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "account": self.account,
        }


def _clean_prefix(message: str | None) -> str:
    if not message:
        return ""
    return message.strip().lstrip("`").strip()


def is_account_only_reply(final_message: str | None) -> bool:
    """Return True when the setup session replied ``ACCOUNT_ONLY``."""
    upper = _clean_prefix(final_message).upper()
    return upper == "ACCOUNT_ONLY" or upper.startswith("ACCOUNT_ONLY:")


def verify_calendar_setup(
    final_message: str | None,
    ics_path: Path,
    *,
    calendar_name: str = EVAL_CALENDAR_NAME,
) -> str | None:
    """Validate both the agent's local-only confirmation and the exported setup ``.ics``."""
    cleaned = _clean_prefix(final_message)
    upper = cleaned.upper()
    if not cleaned:
        return "calendar setup produced no confirmation message"
    if is_account_only_reply(final_message):
        detail = cleaned.split(":", 1)[1].strip() if ":" in cleaned else ""
        return f"calendar would be account-backed: {detail or 'On My Mac calendar unavailable'}"
    if upper.startswith("BLOCKED:"):
        detail = cleaned.split(":", 1)[1].strip() or "blocked during setup"
        return f"calendar setup blocked: {detail}"
    if not upper.startswith("LOCAL_OK"):
        return f"calendar setup did not confirm On My Mac creation ({cleaned[:160]})"
    ics_err = check_calendar_export_local(ics_path, calendar_name=calendar_name)
    if ics_err is not None:
        return f"calendar export verification failed: {ics_err}"
    return None


def verify_calendar_teardown(final_message: str | None) -> str | None:
    """Validate the agent's confirmation that ``zeta-eval`` was deleted."""
    cleaned = _clean_prefix(final_message)
    upper = cleaned.upper()
    if not cleaned:
        return "calendar teardown produced no confirmation message"
    if upper.startswith("BLOCKED:"):
        detail = cleaned.split(":", 1)[1].strip() or "blocked during teardown"
        return f"calendar teardown blocked: {detail}"
    if not upper.startswith("DELETED_LOCAL"):
        return f"calendar teardown did not confirm deletion ({cleaned[:160]})"
    return None


SessionRunnerFn = Callable[
    [str, str, Callable[[Path, str | None], str | None] | None],
    CalendarSessionOutcome,
]


def run_calendar_setup(session_runner: SessionRunnerFn) -> CalendarSetupResult:
    """Run the scripted Calendar setup session and verify ``zeta-eval`` via ``.ics`` export."""
    verify_error: list[str] = []

    def _verify_in_fixture(fixture_dir: Path, final_message: str | None) -> str | None:
        err = verify_calendar_setup(
            final_message,
            fixture_dir / CALENDAR_SETUP_ICS,
            calendar_name=EVAL_CALENDAR_NAME,
        )
        if err is not None:
            verify_error.append(err)
        return err

    outcome = session_runner(
        "_calendar_setup",
        CALENDAR_SETUP_PROMPT_TEMPLATE,
        _verify_in_fixture,
    )
    needs_teardown = outcome.session_ran and not is_account_only_reply(outcome.final_message)
    if not outcome.ok:
        return CalendarSetupResult(
            ok=False,
            reason=f"calendar setup failed: {outcome.error or 'unknown error'}",
            needs_teardown=needs_teardown,
            account=outcome.account,
        )
    if verify_error:
        return CalendarSetupResult(
            ok=False,
            reason=verify_error[0],
            needs_teardown=needs_teardown,
            account=outcome.account,
        )
    return CalendarSetupResult(
        ok=True,
        reason=None,
        needs_teardown=True,
        account=outcome.account,
    )


def run_calendar_teardown(session_runner: SessionRunnerFn) -> CalendarTeardownResult:
    """Run the scripted Calendar teardown session to delete local ``zeta-eval``."""
    outcome = session_runner("_calendar_teardown", CALENDAR_TEARDOWN_PROMPT, None)
    if not outcome.ok:
        return CalendarTeardownResult(
            ok=False,
            reason=f"calendar teardown failed: {outcome.error or 'unknown error'}",
            account=outcome.account,
        )
    err = verify_calendar_teardown(outcome.final_message)
    if err is not None:
        return CalendarTeardownResult(
            ok=False,
            reason=err,
            account=outcome.account,
        )
    return CalendarTeardownResult(
        ok=True,
        reason=None,
        account=outcome.account,
    )
