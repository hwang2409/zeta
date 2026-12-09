"""Tell the parent once when a background child's whole subtree stops making progress."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.agent_progress import live_agent_lifecycle, live_subtree_progress

if TYPE_CHECKING:
    from .conversation_channel import ConversationChannel

DEFAULT_STALL_NOTICE_MINUTES = 30
_MAX_CHECK_SECONDS = 60.0


def _stamp(value: object) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed.timestamp() if parsed.tzinfo is not None else None


class StallWake:
    """One background child's stall notice: once per stall, re-armed by progress.

    A child is stalled while its live state is ``running``, it is not in a
    provider hold, and the newest ``last_progress_at`` of the child and every
    live descendant is older than the threshold. Reads only live lifecycles.
    """

    def __init__(
        self,
        channel: ConversationChannel,
        child_instance_id: str,
        session_dir: Path,
        description: str,
        threshold_seconds: float,
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    ) -> None:
        self._channel = channel
        self._child = child_instance_id
        self._session_dir = session_dir
        self._description = description
        self._threshold = threshold_seconds
        self._clock = clock
        self._sleep = sleep
        self._notified: float | None = None

    async def run(self) -> None:
        while True:
            await self._sleep(await self.check())

    async def check(self) -> float:
        """Notify on a new stall; return the seconds until the next check."""

        lifecycle = live_agent_lifecycle(self._session_dir / "agent_lifecycle.json")
        if lifecycle is None or lifecycle.get("state") != "running":
            return _MAX_CHECK_SECONDS
        account = lifecycle.get("account_status")
        if isinstance(account, dict) and account.get("held") is True:
            return _MAX_CHECK_SECONDS
        descendants = live_subtree_progress(self._session_dir)
        stamps = [
            stamp
            for value in (lifecycle.get("last_progress_at"), *descendants)
            if (stamp := _stamp(value)) is not None
        ]
        if not stamps:
            return _MAX_CHECK_SECONDS
        progress = max(stamps)
        stalled = self._clock() - progress
        if stalled < self._threshold:
            return min(_MAX_CHECK_SECONDS, self._threshold - stalled)
        if self._notified == progress:
            return _MAX_CHECK_SECONDS
        self._notified = progress
        await self._publish(lifecycle, progress, stalled, has_descendants=bool(descendants))
        return _MAX_CHECK_SECONDS

    async def _publish(
        self, lifecycle: dict[str, Any], progress: float, stalled: float, *, has_descendants: bool
    ) -> None:
        step = lifecycle.get("current_step")
        step = step if isinstance(step, str) and step else None
        turns = lifecycle.get("turns_used")
        last = datetime.fromtimestamp(progress, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        details = [f"last progress {last}"]
        if step is not None:
            details.append(f"step: {step}")
        if type(turns) is int:
            details.append(f"turns {turns}")
        text = (
            f"child {self._child} has made no progress for {int(stalled // 60)} min "
            f"({'; '.join(details)}). It is still running and is not in a provider hold. "
            + ("Its subtree made no progress either. " if has_descendants else "")
            + "agent_status shows details; agent_send or agent_cancel act on it."
        )
        # no live parent flow (the tree is closing) must not end the child
        with suppress(LookupError):
            await self._channel.publish_stall(
                child_instance_id=self._child,
                child_session_path=str(self._session_dir),
                description=self._description,
                last_progress_at=last,
                stalled_seconds=int(stalled),
                current_step=step,
                text=text,
            )
