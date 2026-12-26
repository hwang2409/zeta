"""Tell an agy quota failure from any other agent error with agy's own usage report.

agy ends an over-quota ``session/prompt`` with a free-text JSON-RPC error. Its
``usage --json`` subcommand makes no model call and reports each quota bucket's
remaining fraction and reset time, so it is the stable signal.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
from contextlib import suppress
from datetime import datetime

from ..core.process_env import external_subprocess_env
from .config import ACPAgentConfig

USAGE_SECONDS = 5.0
_USAGE_BYTES = 64 << 10


class QuotaHold(Exception):
    """A ``harness`` prompt failed on an exhausted quota that resets at ``until`` (epoch seconds)."""

    def __init__(self, harness: str, until: float, reason: str) -> None:
        super().__init__(reason)
        self.harness = harness
        self.until = until
        self.reason = reason


def usage_argv(config: ACPAgentConfig) -> tuple[str, ...] | None:
    """The configured launch with its ``acp`` subcommand replaced by ``usage --json``."""
    if "acp" not in config.args:
        return None
    return (config.command, *config.args[:config.args.index("acp")], "usage", "--json")


def quota_reset(config: ACPAgentConfig, cwd: str, model: str | None) -> float | None:
    """The earliest reset of an exhausted bucket for ``model``; ``None`` on any doubt. Blocking."""
    argv = usage_argv(config)
    if argv is None:
        return None
    try:
        with subprocess.Popen(
            argv, cwd=cwd, env=external_subprocess_env(), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True,
        ) as process:
            try:
                output, _ = process.communicate(timeout=USAGE_SECONDS)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                return None
    except OSError:
        return None
    if process.returncode != 0 or len(output) > _USAGE_BYTES:
        return None
    return exhausted_until(output, model)


def exhausted_until(output: bytes, model: str | None) -> float | None:
    """Parse ``command.data.groups[].buckets[]``, scoped to ``gemini-*``, ``3p-*``, or all for ``None``."""
    try:
        groups = json.loads(output)["command"]["data"]["groups"]
    except (ValueError, TypeError, KeyError, RecursionError):
        return None
    if model is None:
        prefix = ""
    elif model.startswith("gemini"):
        prefix = "gemini-"
    else:
        prefix = "3p-"
    resets: list[float] = []
    for group in groups if isinstance(groups, list) else ():
        buckets = group.get("buckets") if isinstance(group, dict) else None
        for bucket in buckets if isinstance(buckets, list) else ():
            if not isinstance(bucket, dict) or not str(bucket.get("id", "")).startswith(prefix):
                continue
            remaining, reset = bucket.get("remaining_fraction"), bucket.get("reset_time")
            if type(remaining) not in {int, float} or not remaining <= 0 or not isinstance(reset, str):
                continue
            with suppress(ValueError):
                stamp = datetime.fromisoformat(reset)
                if stamp.tzinfo is not None:
                    resets.append(stamp.timestamp())
    # agy runs again only when every exhausted bucket has reset.
    return max(resets, default=None)
