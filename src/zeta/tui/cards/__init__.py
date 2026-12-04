"""Focused TUI card implementations and their public seams."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .agent import (
        AgentCard,
        AgentRunCommandMixin,
        render_agent_expanded,
        render_agent_progress,
        render_agent_receipt,
    )
    from .retention import render_retention_card
    from .shared import (
        MAX_CARD_COLUMNS,
        MAX_CARD_LINES,
        BoundedToolOutput,
        infer_language,
        scan_tool_output,
    )
    from .tool import TOOL_CARD_REGISTRY

_EXPORTS: dict[str, tuple[str, str]] = {
    "AgentCard": (".agent", "AgentCard"),
    "AgentRunCommandMixin": (".agent", "AgentRunCommandMixin"),
    "render_agent_expanded": (".agent", "render_agent_expanded"),
    "render_agent_progress": (".agent", "render_agent_progress"),
    "render_agent_receipt": (".agent", "render_agent_receipt"),
    "render_retention_card": (".retention", "render_retention_card"),
    "MAX_CARD_COLUMNS": (".shared", "MAX_CARD_COLUMNS"),
    "MAX_CARD_LINES": (".shared", "MAX_CARD_LINES"),
    "BoundedToolOutput": (".shared", "BoundedToolOutput"),
    "infer_language": (".shared", "infer_language"),
    "scan_tool_output": (".shared", "scan_tool_output"),
    "TOOL_CARD_REGISTRY": (".tool", "TOOL_CARD_REGISTRY"),
}

__all__ = [
    "MAX_CARD_COLUMNS",
    "MAX_CARD_LINES",
    "TOOL_CARD_REGISTRY",
    "AgentCard",
    "AgentRunCommandMixin",
    "BoundedToolOutput",
    "infer_language",
    "render_agent_expanded",
    "render_agent_progress",
    "render_agent_receipt",
    "render_retention_card",
    "scan_tool_output",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
