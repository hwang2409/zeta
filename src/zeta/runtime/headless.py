"""One-shot headless driver: run a single turn without the TUI.

The CLI dispatches here when ``-p``/``--print`` is set. The driver reuses the
loop that ``zeta.tui.app.create_app`` builds, then drains one ``run_turn`` and
writes results to stdout as plain text or as a JSONL event stream.

JSONL event schema (``--format json``), one JSON object per line:

- ``{"type": "turn_start", "prompt": <str>}``
- ``{"type": "tool_call", "id": <str>, "name": <str>,
     "arguments": <object|str>, "agent_instance_id"?: <str>}`` — the optional
  ID identifies a child agent; ``arguments`` is the original object when it
  serializes within ``TOOL_RESULT_MAX_BYTES``; otherwise a truncated JSON string
  with a ``... [truncated: N bytes]`` suffix.
- ``{"type": "tool_result", "id": <str>, "name": <str>, "is_error": <bool>,
     "content": <str>}`` — ``content`` is trimmed the same way once it exceeds
  ``TOOL_RESULT_MAX_BYTES``.
- ``{"type": "usage", "usage": <object>}``
- ``{"type": "child_usage", "usage": <object>, "by_model": <object>}`` — one
  turn-end snapshot of descendant tokens, separated by model when known. It
  excludes child activity that continues after the root turn ends.
- ``{"type": "assistant_reset"}`` — tells JSON consumers to discard the
  unfinished assistant response before processing the next attempt.
- ``{"type": "retry", "text": <str>, "retry": <int>, "delay": <float>,
     "kind"?: "provider_retry"|"provider_rate_limit_hold", "attempt"?: <int>,
     "reason"?: <str>, "retry_after"?: <float>, "until"?: <float>,
     "reset_known"?: <bool>, "provider"?: <str>,
     "is_stall"?: <bool>}`` — emitted for provider retries. Turn-level retries
  include ``kind``, ``attempt``, and ``reason``; stall retries use ``is_stall``.
  A subscription-limit hold has ``reset_known``; when it is false the provider
  gave no reset time and ``until`` is only the next check.
  In text mode the same text is written to stderr instead. Text mode streams
  assistant deltas to stdout. If a retry resets text already printed there, it
  writes ``[assistant response restarted]`` on its own line before the retried
  text because terminal stdout cannot retract prior bytes.
- ``{"type": "notice", "text": <str>}`` — emitted for runtime notices such as
  MCP mount failures.
- ``{"type": "turn_end", "tool_calls": <int>}``
- ``{"type": "error", "code": <str>, "message": <str>}`` — terminates the turn;
  no ``message`` event follows.
- ``{"type": "message", "role": "assistant", "text": <str>}`` — emitted once on
  success as the final line; absent when an ``error`` fires.

Both truncation limits are enforced against UTF-8 byte length, not character
count.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import IO, Any

from ..core.session import SessionError
from ..core.store import TranscriptLoadError
from ..first_run import SetupRequired
from ..first_run.presentation import data, exit_status, message, text_lines
from ..protocol.types import MessageOrigin
from .driver import (
    DENIAL_MARKER,
    TOOL_RESULT_MAX_BYTES,
    drive_turn,
)


def _emit_jsonl(stream: IO[str], event: dict[str, Any]) -> None:
    stream.write(json.dumps(event, separators=(",", ":"), ensure_ascii=False))
    stream.write("\n")
    stream.flush()


def report_setup(error: SetupRequired, *, json_output: bool = False) -> int:
    outcome = error.outcome
    if json_output:
        payload = data(outcome, serve=True)
        _emit_jsonl(sys.stdout, {"type": "error", "code": payload["code"],
                                "message": message(outcome), "data": payload})
    else:
        heading, *details = text_lines(outcome)
        print(f"zeta: {heading}", file=sys.stderr)
        for line in details:
            print(f"  {line}", file=sys.stderr)
    return exit_status(outcome)


def run_headless(args: argparse.Namespace, prompt: str) -> int:
    """Build the loop from CLI args, then drive one headless turn."""

    if not prompt.strip():
        print("zeta: prompt must be a nonempty string", file=sys.stderr)
        return 2

    from ..tui.app import create_app

    def _prepare_headless(home) -> None:
        if not getattr(args, "no_session", False):
            from ..cli.process_name import ensure_darwin_process_name_after_admission

            ensure_darwin_process_name_after_admission(home)

    try:
        app = create_app(args, before_writers=_prepare_headless)
    except SetupRequired as exc:
        return report_setup(exc, json_output=args.format == "json")
    except (SessionError, TranscriptLoadError) as exc:
        if args.format == "json":
            _emit_jsonl(sys.stdout, {"type": "error", "code": "startup_failed", "message": str(exc)})
        else:
            print(f"zeta: {exc}", file=sys.stderr)
        return 1

    async def _run() -> int:
        try:
            if app.ephemeral_root is not None:
                print("zeta: ephemeral session — nothing will be persisted", file=sys.stderr)
            loop = app.loop
            loop.one_shot = True
            policy = app.approval_policy
            if policy is not None:
                for notice in policy.notices:
                    print(f"zeta: {notice}", file=sys.stderr)
            if policy is not None:
                # Headless has no UI to answer prompts: every ask settles as deny.
                policy.asks_deny = True

            # Detach the TUI sinks the create_app path wired up; without a running
            # prompt_toolkit app they call into ``get_app()`` and raise.
            loop.set_background_event_sink(None)
            loop.set_background_wake_callback(None)
            loop.tool_registry.background_tasks.set_notice_sink(None)
            if args.format == "json":
                loop.set_mcp_notice_sink(
                    lambda notice: _emit_jsonl(
                        sys.stdout, {"type": "notice", "text": notice}
                    )
                )
            else:
                loop.set_mcp_notice_sink(
                    lambda notice: print(f"zeta: {notice}", file=sys.stderr)
                )
            loop.set_mcp_prompt_refresh(None)
            if loop.hooks is not None:
                loop.hooks.notice_sink = None

            await loop.activate()
            if getattr(args, "require_tools", False):
                await loop.ensure_mcp_servers()
                try:
                    loop.require_allowed_tools()
                except ValueError as exc:
                    print(f"zeta: {exc}", file=sys.stderr)
                    return 1
            return await drive_turn(
                loop,
                prompt,
                format=args.format,
                stdout=sys.stdout,
                origin=MessageOrigin.USER,
                stderr=sys.stderr,
            )
        finally:
            await app.close()

    try:
        return asyncio.run(_run())
    except KeyboardInterrupt:
        print("zeta: aborted", file=sys.stderr)
        return 130
    finally:
        if app.ephemeral_root is not None:
            import shutil

            shutil.rmtree(app.ephemeral_root, ignore_errors=True)


__all__ = ["DENIAL_MARKER", "TOOL_RESULT_MAX_BYTES", "drive_turn", "run_headless"]
