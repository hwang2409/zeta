"""Parse and summarize ``zeta -p --format json`` JSONL event streams."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

_USAGE_TOKEN_KEYS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)
_FAILURE_PREFIX_RE = re.compile(r"^([a-z][a-z0-9_]*):\s")
_SCREENSHOT_ACTIONS = frozenset({"screenshot", "zoom"})


def _strip_line_ending(line: str) -> str:
    return line.removesuffix("\n").removesuffix("\r")


def is_quota_hold_event(event: dict[str, Any]) -> bool:
    """Return True when ``event`` is a provider subscription-limit hold retry."""
    return (
        event.get("type") == "retry"
        and event.get("kind") == "provider_rate_limit_hold"
    )


@dataclass(frozen=True, slots=True)
class ParsedHeadlessStream:
    """Aggregated view of one headless ``zeta -p --format json`` run."""

    events: tuple[dict[str, Any], ...]
    parse_error: str | None
    usage: dict[str, int]
    child_usage: dict[str, int]
    child_usage_by_model: dict[str, dict[str, int]]
    total_usage: dict[str, int]
    tool_calls_by_agent: dict[str, int]
    turns: int
    computer_calls: int
    computer_target_calls: int
    screenshots: int
    executor_failures: dict[str, int]
    recent_executor_failures: tuple[str, ...]
    computer_call_targets: frozenset[str]
    saw_quota_hold: bool
    error_event: dict[str, Any] | None
    final_message: str | None

    @property
    def tokens(self) -> dict[str, int]:
        return {
            "input": self.usage.get("input_tokens", 0),
            "output": self.usage.get("output_tokens", 0),
            "cache_read": self.usage.get("cache_read_input_tokens", 0),
            "cache_write": self.usage.get("cache_creation_input_tokens", 0),
        }

    @property
    def has_message(self) -> bool:
        return any(event.get("type") == "message" for event in self.events)


@dataclass(slots=True)
class HeadlessStreamParser:
    """Incremental line-by-line parser for ``zeta -p --format json`` stdout."""

    events: list[dict[str, Any]] = field(default_factory=list)
    parse_error: str | None = None
    _line_number: int = 0
    _saw_child_usage: bool = False

    def feed(self, raw_line: str) -> dict[str, Any] | None:
        """Parse one stdout line; returns the event dict, or None on parse error."""
        if self.parse_error is not None:
            return None
        self._line_number += 1
        line_number = self._line_number
        line = _strip_line_ending(raw_line)
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            self.parse_error = f"agent emitted invalid JSONL line {line_number}"
            return None
        if not isinstance(event, dict):
            self.parse_error = f"agent emitted non-object JSONL line {line_number}"
            return None
        error = self._validate_event(event, line_number)
        if error is not None:
            self.parse_error = error
            return None
        self.events.append(event)
        return event

    def _validate_event(self, event: dict[str, Any], line_number: int) -> str | None:
        event_type = event.get("type")
        if event_type == "tool_call" and (
            type(event.get("name")) is not str
            or not event["name"]
            or (
                "agent_instance_id" in event
                and (
                    type(event["agent_instance_id"]) is not str
                    or not event["agent_instance_id"]
                )
            )
        ):
            return f"agent emitted malformed tool_call JSONL line {line_number}"
        if event_type in ("usage", "child_usage") and type(event.get("usage")) is not dict:
            return f"agent emitted malformed usage JSONL line {line_number}"
        if event_type == "child_usage":
            if self._saw_child_usage:
                return f"agent emitted duplicate child_usage JSONL line {line_number}"
            self._saw_child_usage = True
            by_model = event.get("by_model", {})
            if type(by_model) is not dict or any(
                type(model) is not str
                or not model
                or type(counts) is not dict
                or any(type(value) is not int or value < 0 for value in counts.values())
                for model, counts in by_model.items()
            ):
                return f"agent emitted malformed child_usage JSONL line {line_number}"
            if "by_model" in event and any(
                sum(counts.get(name, 0) for counts in by_model.values())
                != event["usage"].get(name, 0)
                for name in _USAGE_TOKEN_KEYS
            ):
                return f"agent emitted inconsistent child_usage JSONL line {line_number}"
        return None

    def finalize(self) -> ParsedHeadlessStream:
        """Aggregate usage, tool counts, targets, and failures across parsed events."""
        usage: dict[str, int] = {}
        child_usage: dict[str, int] = {}
        child_usage_by_model: dict[str, dict[str, int]] = {}
        tool_calls_by_agent: dict[str, int] = {}
        turns = 0
        computer_calls = 0
        computer_target_calls = 0
        screenshots = 0
        executor_failures: Counter[str] = Counter()
        recent_executor_failures: list[str] = []
        pending_selects: dict[str, str] = {}
        last_pending_select: str | None = None
        active_target: str | None = None
        computer_call_targets: set[str] = set()
        saw_quota_hold = False
        error_event: dict[str, Any] | None = None
        final_message: str | None = None

        for event in self.events:
            event_type = event.get("type")
            if event_type in ("usage", "child_usage"):
                if event_type == "usage":
                    turns += 1
                target = child_usage if event_type == "child_usage" else usage
                for name, value in event["usage"].items():
                    if type(value) is int and value >= 0:
                        target[name] = target.get(name, 0) + value
                if event_type == "child_usage":
                    child_usage_by_model = event.get("by_model", {})
            elif event_type == "tool_call":
                agent = event.get("agent_instance_id", "root")
                tool_calls_by_agent[agent] = tool_calls_by_agent.get(agent, 0) + 1
                name = event["name"]
                arguments = event.get("arguments")
                if name == "computer":
                    computer_calls += 1
                    if active_target is not None:
                        computer_call_targets.add(active_target)
                    if (
                        isinstance(arguments, dict)
                        and arguments.get("action") in _SCREENSHOT_ACTIONS
                    ):
                        screenshots += 1
                elif name == "computer_target":
                    computer_target_calls += 1
                    if (
                        isinstance(arguments, dict)
                        and arguments.get("action") == "select"
                        and isinstance(arguments.get("bundle_id"), str)
                        and arguments["bundle_id"].strip()
                    ):
                        bundle_id = arguments["bundle_id"].strip().lower()
                        call_id = event.get("id")
                        if isinstance(call_id, str) and call_id:
                            pending_selects[call_id] = bundle_id
                        else:
                            last_pending_select = bundle_id
            elif event_type == "tool_result":
                tool_name = event.get("name")
                is_error = event.get("is_error") is True
                if tool_name == "computer_target":
                    call_id = event.get("id")
                    selected = (
                        pending_selects.pop(call_id, None)
                        if isinstance(call_id, str) and call_id
                        else last_pending_select
                    )
                    if not (isinstance(call_id, str) and call_id):
                        last_pending_select = None
                    if not is_error and selected is not None:
                        active_target = selected
                if is_error and isinstance(event.get("content"), str):
                    match = _FAILURE_PREFIX_RE.match(event["content"])
                    if match is not None:
                        kind = match.group(1)
                        executor_failures[kind] += 1
                        recent_executor_failures.append(kind)
            elif is_quota_hold_event(event):
                saw_quota_hold = True
            elif event_type == "error":
                error_event = event
            elif event_type == "message":
                text = event.get("text")
                if isinstance(text, str):
                    final_message = text

        total_usage = usage.copy()
        for name, value in child_usage.items():
            total_usage[name] = total_usage.get(name, 0) + value
        if "total_tokens" in total_usage:
            total_usage["total_tokens"] += sum(
                child_usage.get(name, 0) for name in _USAGE_TOKEN_KEYS
            )

        return ParsedHeadlessStream(
            events=tuple(self.events),
            parse_error=self.parse_error,
            usage=usage,
            child_usage=child_usage,
            child_usage_by_model=child_usage_by_model,
            total_usage=total_usage,
            tool_calls_by_agent=tool_calls_by_agent,
            turns=turns,
            computer_calls=computer_calls,
            computer_target_calls=computer_target_calls,
            screenshots=screenshots,
            executor_failures=dict(executor_failures),
            recent_executor_failures=tuple(recent_executor_failures),
            computer_call_targets=frozenset(computer_call_targets),
            saw_quota_hold=saw_quota_hold,
            error_event=error_event,
            final_message=final_message,
        )


def parse_jsonl(stdout: str) -> ParsedHeadlessStream:
    """Parse complete ``zeta -p --format json`` stdout text."""
    parser = HeadlessStreamParser()
    lines = stdout.split("\n")
    if lines[-1] == "":
        lines.pop()
    for line in lines:
        parser.feed(line)
        if parser.parse_error is not None:
            break
    return parser.finalize()
