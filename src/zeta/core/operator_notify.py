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


def turn_end_kind(outcome: str) -> OperatorNotifyKind:
    """The one signal for a root turn that ended: an error turn never also reports completion."""

    return "completion" if outcome == "finished" else "error"


def terminal_signal(kind: OperatorNotifyKind) -> str:
    """OSC 9 desktop notification (BEL terminated) followed by a standalone BEL."""

    return f"\x1b]9;{OPERATOR_NOTIFY_TEXT[kind]}\x07\x07"
