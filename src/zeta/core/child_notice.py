"""Typed child notice facts and root delivery admission (never inspect prose)."""

from collections.abc import Mapping
from typing import Literal

CHILD_CATEGORY = "child_category"
CHILD_DISPOSITION = "child_disposition"

type ChildIdleCategory = Literal["idle", "note", "decision", "blocker", "scheduler_stall", "repository_stall"]
type ChildDisposition = Literal["deliver", "mirror", "board_only"]

_IDLE = frozenset({"idle", "note", "decision", "blocker", "scheduler_stall", "repository_stall"})
_BOARD = frozenset({"completed", "canceled", "idle", "note", "recovering_hold", "question_withdrawn"})


def completion_category(data: Mapping[str, object]) -> Literal["blocked", "failed", "completed", "canceled"]:
    if data.get("status") == "error" or data.get("report_status") == "failed":
        return "failed"
    if data.get("report_status") == "blocked":
        return "blocked"
    return "completed" if data.get("status") == "completed" else "canceled"


def validate_child_notice(data: Mapping[str, object]) -> None:
    """Validate optional fields after the underlying notification schema."""
    kind = data.get("kind")
    if CHILD_CATEGORY in data:
        category = data[CHILD_CATEGORY]
        if type(category) is not str or not (
            kind == "child_idle" and category in _IDLE
            and data.get("ask_parent_question_id") is None
            or kind == "agent_completion" and (
                category == completion_category(data)
                or category == "lost" and data.get("status") in {"error", "canceled"}
                and "report_status" not in data
            )
            or kind == "child_hold" and category in {"recovering_hold", "unrecovering_hold"}
            or kind == "child_question_withdrawn" and category == "question_withdrawn"
        ):
            raise ValueError("invalid child notice category")
    if CHILD_DISPOSITION in data and (
        data[CHILD_DISPOSITION] != "board_only"
        or recipient_disposition(data, root=True) != "board_only"
    ):
        raise ValueError("invalid child notice disposition")


def admit_child_notice(data: Mapping[str, object], *, enabled: bool, root: bool) -> dict[str, object]:
    """One recipient's copy of a typed notice: its category kept only at an epoch that
    stores it, and the board-only disposition set where that recipient admits it."""
    result = dict(data)
    result.pop(CHILD_DISPOSITION, None)
    if not enabled:
        result.pop(CHILD_CATEGORY, None)
    elif recipient_disposition(result, root=root) == "board_only":
        result[CHILD_DISPOSITION] = "board_only"
    return result


def recipient_disposition(data: Mapping[str, object], *, root: bool) -> ChildDisposition:
    """Apply to validated facts; missing category preserves legacy admission."""
    category = data.get(CHILD_CATEGORY)
    if root and type(category) is str and category in _BOARD:
        return "board_only"
    return "mirror" if data.get("display_only") is True else "deliver"


def board_only(data: Mapping[str, object]) -> bool:
    """The fold consumes the durable admission, not the producer's intent."""
    return data.get(CHILD_DISPOSITION) == "board_only"
