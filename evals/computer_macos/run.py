"""Run reproducible, sequential computer-use trials in a disposable Zeta home."""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from contextlib import ExitStack, aclosing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .fixture import FINDER, SAFARI, TASKS, TEXTEDIT, grade_files, seed, serve
from .results import SCHEMA, atomic_json, compare

DEFAULT_PROVIDER = "codex"
DEFAULT_MODEL = "gpt-5.6-luna"
TRIAL_SECONDS = 480
SUITE_SECONDS = 3500
SUITE_DOLLARS = 10
ROOT = Path(__file__).resolve().parents[2]
POLICY = (
    '[computer]\nenabled = true\nkill_switch = true\ndefault_app_access = "deny"\n'
    '[computer.macos.bundle_ids]\n' + ''.join(f'"{app}" = "allow"\n' for app in (SAFARI, TEXTEDIT, FINDER))
)


@contextmanager
def desktop_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"desktop eval lock already held: {path}") from exc
        yield
    finally:
        # Closing releases flock; unlinking would let another process lock a different inode.
        os.close(fd)


@contextmanager
def eval_home(root: Path):
    home = root / "zeta-home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text(POLICY, encoding="utf-8")
    with patch.dict(os.environ, ZETA_HOME=str(home), ZETA_ACCOUNT_HOME=str(Path.home() / ".zeta")):
        yield home


async def agent_run(provider, backend, workspace: Path, home: Path, prompt: str, row: dict) -> None:
    from zeta.config.settings import load_settings
    from zeta.core.approval import ApprovalPolicy
    from zeta.core.slash import UsageSnapshot, _snapshot_cost
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import MessageOrigin, StreamEventType
    from zeta.runtime.loop import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.tools import ToolRegistry

    if Path(os.environ["ZETA_HOME"]) != home or home.parent != workspace.parent:
        raise RuntimeError("eval approvals require the disposable Zeta home")
    actions: Counter[str] = Counter()
    approvals = ApprovalPolicy(always_allow=("computer",), default="deny")
    skills = SkillCatalog.empty()
    settings = load_settings(home=home).settings
    session = await asyncio.to_thread(ConversationStore, workspace / "session", cwd=workspace)
    registry = None
    loop = None

    def usage(data):
        sample = UsageSnapshot(
            turn=row["steps"], model=provider.model,
            input_tokens=data.get("input_tokens", data.get("prompt_tokens")) or 0,
            output_tokens=data.get("output_tokens", data.get("completion_tokens")) or 0,
            cache_read_input_tokens=data.get("cache_read_input_tokens") or 0,
            cache_creation_input_tokens=data.get("cache_creation_input_tokens") or 0,
        )
        for key, value in (("input_tokens", sample.cache_total), ("output_tokens", sample.output_tokens),
                           ("cached_input_tokens", sample.cache_read_input_tokens),
                           ("cache_write_tokens", sample.cache_creation_input_tokens)):
            row[key] = (row[key] or 0) + value
        cost = _snapshot_cost(provider.provider, sample)
        if cost is not None:
            row["estimated_cost_usd"] = (row["estimated_cost_usd"] or 0) + cost

    try:
        registry = ToolRegistry(
            workspace, session_store=session, skill_catalog=skills, computer=settings.computer,
            approval_policy=approvals, enforce_approvals=True, tool_allow=("computer",), required_tool_names=("computer",),
        )
        registry.computer_backend = backend
        loop = AgentLoop(
            provider, session, registry=registry, skill_catalog=skills, skip_mcp_mount=True,
            approval_policy=approvals, freeze_live_config=True, max_turns=24, usage_sink=usage,
            system_prompt=("You are running a controlled desktop eval. Use only the computer tool and only "
                           "the visible local fixture. Never access other apps, personal data, other folders, "
                           "websites, or dialogs unrelated to the task. Stop if the fixture is unavailable. "
                           "Do not use shortcuts except basic navigation and any given in the task. "
                           "Use single left clicks and do not hold keys. Type exact specified strings in one call."),
        )
        await loop.activate()
        row["agent_turns"] = 1
        async with aclosing(loop.run_turn(prompt, origin=MessageOrigin.USER)) as events:
            async for event in events:
                if event.type is StreamEventType.TURN_START:
                    row["steps"] += 1
                if event.type is StreamEventType.TOOL_EXECUTION_START and event.tool_call.name == "computer":
                    actions[event.tool_call.arguments.get("action", "unknown")] += 1
                if event.type is StreamEventType.TOOL_EXECUTION_END and event.tool_result is not None:
                    structured = event.tool_result.structured_content or {}
                    if structured.get("computer", {}).get("has_screenshot"):
                        row["screenshots"] += 1
                if problem := getattr(backend, "unsafe", None):
                    raise problem
                if event.type is StreamEventType.ERROR:
                    raise RuntimeError(event.error.message if event.error else "agent error")
    finally:
        row["actions"] = dict(actions)
        # The suite owns the backend across trials, including its kill switch.
        if registry is not None:
            registry.computer_backend = None
        try:
            if loop is not None:
                await loop.close()
        finally:
            try:
                if registry is not None:
                    await registry.close()
            finally:
                session.close()


async def run_trial(task_id, trial, provider, backend, workspace, home, window_factory, rows):
    from .reset import UnsafeDesktop

    task = TASKS[task_id]
    row = {"task": task_id, "trial": trial, "success": False, "failure_reason": None, "wall_seconds": 0.0,
               "agent_turns": 0, "steps": 0, "actions": {}, "screenshots": 0, "input_tokens": None, "output_tokens": None,
               "cached_input_tokens": None, "cache_write_tokens": None, "estimated_cost_usd": None}
    rows.append(row)
    start = time.monotonic()
    try:
        async with asyncio.timeout(TRIAL_SECONDS):
            with ExitStack() as owned:
                # Keep model-visible files apart from sessions, settings and telemetry.
                directory = owned.enter_context(TemporaryDirectory(dir=workspace.parent, prefix="fixture-"))
                folder = Path(directory) / Path(directory).name
                seed(folder, task)
                web = owned.enter_context(serve(task)) if task.pages else None
                window = window_factory(task, folder, web.url if web else "")
                await backend.preflight()
                owned.callback(window.close)
                window.open()
                backend.window = window
                owned.callback(setattr, backend, "window", None)
                await backend.state()
                prompt = task.prompt
                if task_id == "textedit-create":
                    prompt += f" The exact fixture folder is `{folder}`. Do not save elsewhere."
                await agent_run(provider, backend, workspace, home, prompt, row)
                row["failure_reason"] = web.grade() if web else grade_files(folder, task)
            row["success"] = row["failure_reason"] is None
    except TimeoutError as exc:
        row["failure_reason"] = f"task exceeded {TRIAL_SECONDS}s"
        raise UnsafeDesktop(row["failure_reason"]) from exc
    except asyncio.CancelledError:
        row["failure_reason"] = "cancelled"
        raise
    except UnsafeDesktop as exc:
        row["failure_reason"] = str(exc)
        raise
    except Exception as exc:  # noqa: BLE001 - preserve the failed trial and its cleanup evidence
        row["failure_reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        row["wall_seconds"] = round(time.monotonic() - start, 3)
    return row


def _revision() -> str:
    import zeta

    if not Path(zeta.__file__).resolve().is_relative_to(ROOT / "src"):
        raise RuntimeError(f"zeta imported from {zeta.__file__}, not this worktree")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True):
        raise RuntimeError("commit tracked changes before measuring a Zeta revision")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


async def suite(args, lane: Path, output: Path) -> dict:
    from zeta.providers.factory import build_backend

    from .reset import Desktop, UnsafeDesktop, Window

    helper = Path(os.environ.get("ZETA_COMPUTER_HELPER", lane / "helper/zeta-computer-helper")).expanduser()
    def window_factory(task, folder, url):
        return Window(task, folder, url, helper)

    stamp = datetime.now(UTC).isoformat()
    result = {"schema": SCHEMA, "git_sha": _revision(), "helper_hello": None, "provider": args.provider,
                  "model": args.model, "started_at": stamp, "trials": [], "status": "aborted", "failure_reason": None}
    if sys.platform != "darwin":
        raise RuntimeError("real desktop eval requires macOS")
    if not helper.is_file():
        raise RuntimeError(f"helper not found: {helper}; run scripts/build-computer-helper.sh first")
    with desktop_lock(lane / "desktop.lock"), TemporaryDirectory(prefix="zeta-cu-") as directory:
        if output.suffix != ".json" or output.exists() or output.is_symlink():
            raise ValueError("--output must be a new .json path")
        root = Path(directory).resolve()
        try:
            with eval_home(root) as home:
                backend = Desktop([str(helper)])
                try:
                    result["helper_hello"] = hello = await backend.hello()
                    missing = [grant for grant in ("screen_recording", "accessibility") if hello.get(grant) is not True]
                    if missing:
                        raise UnsafeDesktop(f"helper is missing macOS grants: {', '.join(missing)}")
                    if hello.get("kill_switch") is not True:
                        raise UnsafeDesktop("helper kill switch failed or is not reported; rebuild the lane helper and check grants")
                    await backend.preflight()
                    deadline = time.monotonic() + SUITE_SECONDS
                    cost = 0.0
                    for task_id in args.tasks:
                        for trial in range(1, args.trials + 1):
                            remaining = deadline - time.monotonic()
                            if remaining <= 0 or cost >= SUITE_DOLLARS:
                                raise RuntimeError("suite reached its time or estimated spend limit; ask before continuing")
                            provider, model = await asyncio.to_thread(
                                build_backend, args.provider, args.model, home=home, require_credentials=True,
                            )
                            if args.provider != provider.provider or args.model != model:
                                raise RuntimeError(f"provider/model resolved to {provider.provider}/{model}, not requested pair")
                            with TemporaryDirectory(dir=root, prefix="trial-") as workspace:
                                async with asyncio.timeout(remaining):
                                    row = await run_trial(task_id, trial, provider, backend, Path(workspace), home, window_factory, result["trials"])
                            cost += row["estimated_cost_usd"] or 0
                            atomic_json(output, result)
                            print(f"{task_id} {trial}/{args.trials}: {'pass' if row['success'] else row['failure_reason']}", flush=True)
                finally:
                    backend.close()
            result["status"] = "complete"
        except asyncio.CancelledError:
            result["failure_reason"] = "cancelled"
            raise
        except Exception as exc:
            result["failure_reason"] = str(exc) or type(exc).__name__
            raise
        finally:
            atomic_json(output, result)
    return result


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the suite on the local macOS desktop")
    run.add_argument("--tasks", nargs="+", choices=tuple(TASKS), default=list(TASKS))
    run.add_argument("--trials", type=int, default=1)
    run.add_argument("--provider", default=DEFAULT_PROVIDER)
    run.add_argument("--model", default=DEFAULT_MODEL)
    run.add_argument("--output", type=Path)
    diff = commands.add_parser("compare", help="print a Markdown comparison")
    diff.add_argument("base", type=Path)
    diff.add_argument("head", type=Path)
    return cli


async def _interruptible(args, lane: Path, output: Path) -> dict:
    loop = asyncio.get_running_loop()
    task = asyncio.create_task(suite(args, lane, output))
    # Ctrl-C and termination both drain trial teardown while the lock is held.
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, lambda: task.cancel() if not task.cancelling() else None)
    try:
        return await task
    finally:
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(signum)


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    try:
        if args.command == "compare":
            print(compare(args.base, args.head))
            return
        if args.trials < 1 or len(set(args.tasks)) != len(args.tasks):
            cli.error("--trials must be positive and --tasks must not contain duplicates")
        lane = Path.home() / ".zeta/scratch/cu-improve"
        output = args.output or lane / "results" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ.json")
        print(f"results: {output}", flush=True)
        result = asyncio.run(_interruptible(args, lane, output))
    except asyncio.CancelledError:
        cli.exit(130, "eval cancelled\n")
    except (RuntimeError, OSError, ValueError) as exc:
        cli.exit(2, f"eval: {exc}\n")
    if not all(row["success"] for row in result["trials"]):
        cli.exit(1, "one or more trials failed grading or execution\n")


if __name__ == "__main__":
    main()
