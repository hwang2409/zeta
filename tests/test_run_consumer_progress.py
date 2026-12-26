from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail
from zeta.agent import run_consumer as run_consumer_module
from zeta.core.store import ConversationStore
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog


@pytest.mark.asyncio
async def test_redelivery_without_a_turn_is_bounded(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """ZETA-469 class guard: passes that start no turn back off before redelivery."""

    child_store = ConversationStore(tmp_path, session_id="run")
    await asyncio.to_thread(child_store.append_pending_prompt, "follow up")
    trace: list[str] = []

    async def no_turn_consume_child(child_loop, prompt, **kwargs):
        del child_loop, prompt, kwargs
        trace.append("consume")
        # the input is never taken and no turn is counted, like a refused completion
        failed = trace.count("consume") >= 5
        return {"content": [], "isError": failed, "structuredContent": {"status": "running"}}

    async def no_turn_wait(delay: float) -> None:
        trace.append(f"wait {delay:g}")

    child_loop = AgentLoop(FakeBackend([]), child_store, skill_catalog=SkillCatalog.empty())
    try:
        with caplog.at_level(logging.WARNING, logger=run_consumer_module.__name__):
            await await_or_fail(
                run_consumer_module.consume_run(
                    no_turn_consume_child,
                    child_loop,
                    "initial",
                    child_store=child_store,
                    child_turns=lambda: 0,
                    no_turn_wait=no_turn_wait,
                ),
                what="consume_run with no turn progress",
            )
        assert trace == [
            "consume", "consume",
            "wait 1", "consume",
            "wait 2", "consume",
            "wait 4", "consume",
        ]
        backoff_logs = [
            record for record in caplog.records if "without a new turn" in record.getMessage()
        ]
        assert len(backoff_logs) == 1
    finally:
        await child_loop.close()
        child_store.close()
