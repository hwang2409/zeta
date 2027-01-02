"""The exact result-only message stored by the watch input transaction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..core.store._validation import validate_watch_result_data
from ..protocol.types import Message, harness_notice
from ..storage_format import ACCEPTED_KEY_SETS
from .ledger import WatchResultTooLarge, _encode, encode_watch_json, encode_watch_result

if TYPE_CHECKING:
    from ..core.checkpoints import ConversationEntry

_MAX_MESSAGE_BYTES = 20 * 1024


class WatchInputTooLarge(WatchResultTooLarge):
    pass


def result_message(watch_id: str, result: dict[str, Any]) -> Message:
    return _result_message(watch_id, result, legacy_ascii=False)


def _result_message(watch_id: str, result: dict[str, Any], *, legacy_ascii: bool) -> Message:
    if not legacy_ascii:
        try:
            encode_watch_result(result)
        except WatchResultTooLarge as exc:
            raise WatchInputTooLarge(str(exc)) from exc
    encode = _encode if legacy_ascii else encode_watch_json
    evidence = encode({"result_id": watch_id, "result": result}).decode("utf-8")
    evidence = evidence.replace("<", r"\u003c").replace(">", r"\u003e")
    message = harness_notice(
        "watch result", f"<watch_result>\n{evidence}\n</watch_result>",
        event="agent_notifications", visible=False,
        metadata={"zeta.step_delivery": {"notification_ids": [watch_id]}},
    )
    if len(encode(message.to_dict())) > _MAX_MESSAGE_BYTES:
        raise WatchInputTooLarge("watch result exceeds the singleton byte limit")
    return message


def validate_committed_input(entry: ConversationEntry, message: object) -> None:
    if not isinstance(message, Message) or set(entry.data) != ACCEPTED_KEY_SETS["watch_input_row"]:
        raise ValueError("invalid watch input row")
    data = entry.data["watch_input"]
    validate_watch_result_data(data)
    route = entry.data["watch_route"]
    if (data["result_id"] != entry.id or data["result"].get("selector") not in {"gh_run", "pr_checks"}
        or type(route) is not list or len(route) != 2 or any(type(v) is not str or len(v) > 256 for v in route)
        or not _matches_stored_message(entry.id, data["result"], message)):
        raise ValueError("invalid committed watch singleton")


def _matches_stored_message(watch_id: str, result: dict[str, Any], message: Message) -> bool:
    # Validate epoch-29 framing, including the original ASCII spelling. The
    # delivery fold always replays the stored message, never either rendering.
    for legacy_ascii in (False, True):
        try:
            if message == _result_message(watch_id, result, legacy_ascii=legacy_ascii):
                return True
        except WatchInputTooLarge:
            continue
    return False
