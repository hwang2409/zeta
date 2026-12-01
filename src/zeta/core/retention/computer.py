"""Keep native-computer screenshots live and AX observation text out of history by default."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from ...protocol.types import Message, TextContent, ToolContentBlock, ToolResult

_LOW_WATER = 2
_HIGH_WATER = 6
_OBSERVATION_OMITTED = "Desktop observation omitted."


def _computer_screenshot(result: ToolResult | None) -> bool:
    if result is None or not isinstance(result.structured_content, Mapping):
        return False
    computer = result.structured_content.get("computer")
    return isinstance(computer, Mapping) and computer.get("has_screenshot") is True


def _images(result: ToolResult) -> list[ToolContentBlock]:
    return [
        block
        for block in result.content_blocks or ()
        if block.get("type") == "image"
    ]


def _image_stub(block: Mapping[str, Any]) -> dict[str, Any]:
    stub = {
        key: block[key]
        for key in ("type", "mimeType", "caption", "width", "height", "size")
        if key in block
    }
    data = block.get("data")
    if "size" not in stub and isinstance(data, str):
        padding = len(data) - len(data.rstrip("="))
        stub["size"] = len(data) * 3 // 4 - padding
    stub["data_omitted"] = True
    return stub


def _without_images(result: ToolResult) -> ToolResult:
    if not _computer_screenshot(result):
        return result
    blocks = list(result.content_blocks or ())
    images = [block for block in blocks if block.get("type") == "image"]
    structured = dict(result.structured_content or {})
    computer = structured["computer"]
    # An orphaned AX snapshot can reveal the same desktop data as its image.
    observation = computer.get("action") == "observe"
    if not images and (not observation or (result.content == _OBSERVATION_OMITTED and not blocks)):
        return result
    if images:
        structured["computer"] = {**computer, "screenshot": _image_stub(images[-1])}
    return replace(
        result,
        content=_OBSERVATION_OMITTED if observation else result.content,
        content_blocks=None if observation else [block for block in blocks if block.get("type") != "image"],
        structured_content=structured,
    )


def _with_result(message: Message, result: ToolResult) -> Message:
    if result.content == _OBSERVATION_OMITTED:
        # Older receipts may also hold the original AX text in Message.content.
        content = [TextContent(_OBSERVATION_OMITTED)]
        if result is not message.tool_result or message.content != content:
            return replace(message, tool_result=result, content=content)
    return message if result is message.tool_result else replace(message, tool_result=result)


class ComputerScreenshotRetention:
    """Own durable screenshot stripping and stepped provider projection."""

    def __init__(self, *, persist_screenshots: bool = False) -> None:
        self.persist_screenshots = persist_screenshots
        self._live: deque[ToolResult] = deque()

    def durable(self, result: ToolResult) -> ToolResult:
        """Return the result shape allowed in the conversation store."""

        return result if self.persist_screenshots else _without_images(result)

    @staticmethod
    def durable_message(message: Message) -> Message:
        """Return a message safe for durable compaction views."""

        result = message.tool_result
        if result is None or not _computer_screenshot(result):
            return message
        return _with_result(message, _without_images(result))

    def remember(self, result: ToolResult) -> None:
        """Retain a live screenshot after its durable row commits."""

        if not _computer_screenshot(result) or result.is_canceled or not _images(result):
            return
        # A partial batch can fail an input and still get a safe follow-up frame.
        assert result.structured_content is not None
        if not result.is_error or result.structured_content["computer"].get("action") == "batch":
            self._live.append(result)
            if len(self._live) == _HIGH_WATER:
                for _ in range(_HIGH_WATER - _LOW_WATER):
                    self._live.popleft()

    def project(self, messages: Sequence[Message]) -> list[Message]:
        """Restore only live screenshots whose receipts are visible in this context."""

        live = {result.tool_call_id: result for result in self._live}
        projected = []
        for message in messages:
            result = message.tool_result
            if result is None or not _computer_screenshot(result):
                projected.append(message)
                continue
            replacement = live.get(result.tool_call_id)
            if replacement is None:
                replacement = _without_images(result)
            projected.append(_with_result(message, replacement))
        return projected


def public_tool_result(result: ToolResult) -> dict[str, Any]:
    """Project a computer result for live transports without screenshot bytes."""

    value = result.to_dict()
    if not _computer_screenshot(result):
        return value
    value["content_blocks"] = [
        _image_stub(block) if block.get("type") == "image" else dict(block)
        for block in result.content_blocks or ()
    ]
    return value
