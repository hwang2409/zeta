"""`/decisions` busy-policy tests over a real `zeta serve` connection."""

from __future__ import annotations

import asyncio
import subprocess
from contextlib import aclosing
from pathlib import Path

import pytest

from tests.support.completion import completion_control
from tests.support.owned import await_or_fail
from tests.support.serve_close import close_serve
from tests.support.server_backend import ServerFakeBackend
from tests.test_server import TIMEOUT, _ready_extensions, _request
from zeta.protocol.types import StreamEventType
from zeta.providers.completion import owned_completion
from zeta.server import ZetaServer


@pytest.mark.asyncio
async def test_slash_decisions_read_forms_run_while_busy_and_mutating_forms_refuse(
    tmp_path: Path,
) -> None:
    await asyncio.to_thread(
        subprocess.run,
        ["git", "init", "--quiet", str(tmp_path)],
        check=True,
        capture_output=True,
    )
    started = asyncio.Event()
    release = asyncio.Event()

    class PausedBackend(ServerFakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            inner = super().complete(
                messages, tool_schemas, control=completion_control()
            )
            async with aclosing(inner):
                async for event in inner:
                    yield event
                    if event.type == StreamEventType.MESSAGE_UPDATE:
                        started.set()
                        # test-contract: seam the whole serve journey owns the hang guard
                        await release.wait()

    server = ZetaServer(
        home=tmp_path,
        cwd=tmp_path,
        port=0,
        provider="codex",
        backend_factory=lambda *_args: (PausedBackend(delay=0), "offline"),
    )

    async def exercise_decisions_busy_policy() -> None:
        reader, writer, sid = await _ready_extensions(server)
        try:
            await _request(reader, writer, 3, "send", {"text": "slow"})
            await asyncio.wait_for(started.wait(), TIMEOUT)

            async def busy_run(request_id: str, text: str) -> dict:
                return (
                    await _request(
                        reader,
                        writer,
                        request_id,
                        "slash_run",
                        {"session_id": sid, "text": text},
                    )
                )[-1]

            for idx, read_form in enumerate(
                ("/decisions closed", "/decisions", "/decisions action", "/decisions fyi")
            ):
                message = await busy_run(f"read-{idx}", read_form)
                assert "result" in message and "error" not in message, (read_form, message)
                assert message["result"]["kind"] == "output", (read_form, message)
                assert isinstance(message["result"].get("text"), str), (read_form, message)

            for idx, mutating_form in enumerate(
                (
                    "/decisions dismiss attn-1",
                    "/decisions reply attn-1 yes",
                    "/decisions batch []",
                )
            ):
                message = await busy_run(f"mutate-{idx}", mutating_form)
                assert "error" in message and "result" not in message, (
                    mutating_form,
                    message,
                )
                assert message["error"]["code"] == -32004, (mutating_form, message)
                assert "already running" in message["error"]["message"], (
                    mutating_form,
                    message,
                )
        finally:
            release.set()
            await close_serve(server, writer)

    await await_or_fail(
        exercise_decisions_busy_policy(),
        timeout=120,
        what="decisions busy-policy serve journey",
    )
