"""The exact result-only message stored by the watch input transaction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..core.store._validation import validate_watch_result_data
from ..protocol.types import Message, harness_notice
from .ledger import _encode

if TYPE_CHECKING:
    from ..core.checkpoints import ConversationEntry

MAX_INPUT_TOKENS = 4096
_MAX_MESSAGE_BYTES = 20 * 1024


class WatchInputTooLarge(ValueError):
    pass


def result_message(watch_id: str, result: dict[str, Any]) -> Message:
    evidence = _encode({"result_id": watch_id, "result": result}).decode("ascii")
    evidence = evidence.replace("<", r"\u003c").replace(">", r"\u003e")
    message = harness_notice(
        "watch result", f"<watch_result>\n{evidence}\n</watch_result>",
        event="agent_notifications", visible=False,
        metadata={"zeta.step_delivery": {"notification_ids": [watch_id]}},
    )
    if len(_encode(message.to_dict())) > _MAX_MESSAGE_BYTES:
        raise WatchInputTooLarge("watch result exceeds the singleton byte limit")
    return message


def validate_committed_input(entry: ConversationEntry, message: object) -> None:
    if not isinstance(message, Message) or set(entry.data) != {"message", "watch_input", "watch_route"}:
        raise ValueError("invalid watch input row")
    data = entry.data["watch_input"]
    validate_watch_result_data(data)
    route = entry.data["watch_route"]
    if (data["result_id"] != entry.id or data["result"].get("selector") not in {"gh_run", "pr_checks"}
        or type(route) is not list or len(route) != 2 or any(type(v) is not str or len(v) > 256 for v in route)
        or message != result_message(entry.id, data["result"])):
        raise ValueError("invalid committed watch singleton")
