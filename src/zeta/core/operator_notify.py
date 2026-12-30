"""Operator notifications: one closed signal when a root session needs the operator.

The kind is the only data. Every surface (terminal, serve, hooks) shows a fixed
text for it, so no tool, provider, or user text reaches a terminal escape.
"""

from __future__ import annotations

from typing import Literal

OperatorNotifyKind = Literal["completion", "approval", "error"]

OPERATOR_NOTIFY_TEXT: dict[OperatorNotifyKind, str] = {
    "completion": "zeta: turn finished",
    "approval": "zeta: approval needed",
    "error": "zeta: turn failed",
}


def turn_end_kind(outcome: str, *, settled: bool) -> OperatorNotifyKind | None:
    """The one signal for a root turn's AGENT_END, or None when the turn did not end its work.

    ``outcome`` is the turn's failure state; ``settled`` says its latest model step
    reached TURN_END. An error turn never also reports completion, and a
    turn stopped before its step (a wake deferred for context capacity, a refused dispatch)
    is not a completion: it resumes later and signals then.
    """

    if outcome != "finished":
        return "error"
    return "completion" if settled else None


def terminal_signal(kind: OperatorNotifyKind) -> str:
    """OSC 9 desktop notification (BEL terminated) followed by a standalone BEL."""

    return f"\x1b]9;{OPERATOR_NOTIFY_TEXT[kind]}\x07\x07"
