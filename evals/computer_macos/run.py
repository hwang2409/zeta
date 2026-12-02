"""Run reproducible, sequential computer-use trials in a disposable Zeta home."""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, ExitStack, aclosing, contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import vm_textedit as vm_io
from .fixture import (
    BROWSER,
    FINDER,
    GROUPS,
    TASKS,
    TERMINAL_CHECKS,
    TEXTEDIT,
    grade_files,
    seed,
    serve,
)
from .results import SCHEMA, atomic_json, compare
from .vm_textedit import VmDesktop, VmTextEdit, reserve_vm_output

DEFAULT_PROVIDER = "codex"
DEFAULT_MODEL = "gpt-5.6-luna"
TRIAL_SECONDS = 480
CLEANUP_SECONDS = 8
SUITE_DOLLARS = 10
QUIET_SECONDS = 60
POLL_SECONDS = 5
BUSY_SECONDS = 3600
ROOT = Path(__file__).resolve().parents[2]
POLICY = (
    '[computer]\nenabled = true\nkill_switch = true\ndefault_app_access = "deny"\n'
    '[computer.macos.bundle_ids]\n' + ''.join(f'"{app}" = "allow"\n' for app in (BROWSER, TEXTEDIT, FINDER))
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


class DesktopBusy(RuntimeError):
    """Chrome for Testing windows kept changing past the suite's wait budget."""


async def wait_for_quiet(backend, budget: float, *, settle: bool) -> float:
    """Wait until no Chrome for Testing window appeared, moved, or closed for QUIET_SECONDS; return the seconds waited.

    A window that stays still is part of the trial's baseline and does not block. Without `settle`,
    one still poll interval is enough.
    """
    start = time.monotonic()
    if not settle and await backend.browser_windows_still(POLL_SECONDS, POLL_SECONDS):
        return time.monotonic() - start
    print(f"waiting for Chrome for Testing windows to stay still for {QUIET_SECONDS}s", flush=True)
    while not await backend.browser_windows_still(QUIET_SECONDS, POLL_SECONDS):
        if time.monotonic() - start >= budget:
            raise DesktopBusy(f"desktop busy: Chrome for Testing windows kept changing past {BUSY_SECONDS}s of waiting")
    waited = time.monotonic() - start
    print(f"desktop quiet after {waited:.0f}s", flush=True)
    return waited


@contextmanager
def eval_home(root: Path, *, isolated_account=False):
    home = root / "zeta-home"
    home.mkdir(mode=0o700)
    (home / "settings.toml").write_text(POLICY, encoding="utf-8")
    account_home = home if isolated_account else Path.home() / ".zeta"
    with patch.dict(os.environ, ZETA_HOME=str(home), ZETA_ACCOUNT_HOME=str(account_home)):
        yield home


async def _computer_registry(backend, workspace: Path, home: Path, runtime: AsyncExitStack):
    from zeta.config.settings import load_settings
    from zeta.core.approval import ApprovalPolicy
    from zeta.core.store import ConversationStore
    from zeta.skills import SkillCatalog
    from zeta.tools import ToolRegistry

    if Path(os.environ["ZETA_HOME"]) != home or home.parent != workspace.parent:
        raise RuntimeError("eval approvals require the disposable Zeta home")
    session = await asyncio.to_thread(ConversationStore, workspace / "session", cwd=workspace)
    runtime.push_async_callback(asyncio.to_thread, session.close)
    registry = ToolRegistry(
        workspace, session_store=session, skill_catalog=SkillCatalog.empty(), computer=load_settings(home=home).settings.computer,
        approval_policy=ApprovalPolicy(always_allow=("computer",), default="deny"), enforce_approvals=True,
        tool_allow=("computer",), required_tool_names=("computer",),
    )
    runtime.push_async_callback(registry.close)
    registry.computer_backend = backend
    runtime.callback(setattr, registry, "computer_backend", None)
    return registry, session


async def agent_run(
    provider, backend, workspace: Path, home: Path, prompts: tuple[str, ...], row: dict, runtime: AsyncExitStack,
    between_turns: Callable[[], Awaitable[None]] | None = None,
) -> None:
    from zeta.core.slash import UsageSnapshot, _snapshot_cost
    from zeta.protocol.types import MessageOrigin, StreamEventType
    from zeta.runtime.loop import AgentLoop

    actions: Counter[str] = Counter()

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
        registry, session = await _computer_registry(backend, workspace, home, runtime)
        loop = AgentLoop(
            provider, session, registry=registry, skill_catalog=registry.skill_catalog, skip_mcp_mount=True,
            approval_policy=registry.approval_policy, freeze_live_config=True, max_turns=24, usage_sink=usage,
            system_prompt=("You are running a controlled desktop eval. Use only the computer tool and only "
                           "the visible local fixture. Never access other apps, personal data, other folders, "
                           "websites, or dialogs unrelated to the task. Stop if the fixture is unavailable. "
                           "Do not use shortcuts except basic navigation and any given in the task. "
                           "Use single left clicks and do not hold keys. Type exact specified strings in one call."),
        )
        runtime.push_async_callback(loop.close)
        await loop.activate()
        for index, prompt in enumerate(prompts):
            if index and between_turns is not None:
                await between_turns()
            row["agent_turns"] += 1
            async with aclosing(loop.run_turn(prompt, origin=MessageOrigin.USER)) as events:
                async for event in events:
                    if event.type is StreamEventType.TURN_START:
                        row["steps"] += 1
                    if event.type is StreamEventType.TOOL_EXECUTION_START and event.tool_call.name == "computer":
                        arguments = event.tool_call.arguments
                        action = arguments.get("action", "unknown")
                        row["computer_calls"] += 1
                        if action == "batch":
                            members = arguments.get("actions")
                            if isinstance(members, list):
                                for member in members:
                                    if isinstance(member, dict) and isinstance(name := member.get("action"), str) and name != "batch":
                                        actions[name] += 1
                        else:
                            actions[action if isinstance(action, str) else "unknown"] += 1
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
        if row["steps"]:
            row["actions_per_turn"] = actions.total() / row["steps"]
        if shortcuts := getattr(backend, "refused_shortcuts", None):
            row.setdefault("refused_shortcuts", []).extend(shortcuts)


def _proof_result(result, action):
    structured = result.get("structuredContent")
    computer = structured.get("computer") if isinstance(structured, dict) else None
    content = result.get("content")
    if isinstance(computer, dict) and computer.get("outcome_unverified") is True:
        raise ValueError(f"public computer {action} outcome unverified; retire this clone")
    if (result.get("isError") is not False or result.get("isCanceled")
            or not isinstance(computer, dict) or computer.get("action") != action
            or computer.get("control") != "idle" or computer.get("frontmost_bundle_id") != TEXTEDIT
            or not isinstance(content, list) or not content
            or any(not isinstance(block, dict) or "path" in block or block.get("truncated")
                   or block.get("type") not in ("text", "image")
                   or not isinstance(block.get("text" if block["type"] == "text" else "data"), str) for block in content)):
        raise ValueError(f"public computer {action} did not return a successful inline TextEdit result")
    return content, computer


def _proof_observation(result, expected):
    from zeta.tools.computer.observation import valid_element_id

    content, computer = _proof_result(result, "observe")
    if (computer.get("ax_partial") is not False or computer.get("has_screenshot") is not True
            or [block["type"] for block in content] != ["text", "image", "text"]
            or not content[0]["text"].startswith("screenshot ")):
        raise ValueError("public observe did not return a complete AX snapshot")
    header, *lines = content[2]["text"].split("\n")
    count = computer.get("ax_elements")
    if (type(count) is not int or count != len(lines)
            or header != f"AX snapshot: {count} elements; bounds=[x,y,width,height] in screenshot pixels"):
        raise ValueError("public observe returned an invalid AX snapshot header")
    areas = [line for line in lines if re.match(r"^[ \t]*(?:\S+[ \t]+)?AXTextArea(?=$|[ /\t])", line)]
    area = re.fullmatch(r"(?:(\S+) )?AXTextArea(?:/\S+)?(?: (.*))?", areas[0]) if len(areas) == 1 else None
    if area is None or not valid_element_id(area[1]):
        raise ValueError("public observe requires one AXTextArea with a valid id")
    fields = area[2] or ""
    decoder = json.JSONDecoder()
    if fields.startswith("label="):
        label, end = decoder.raw_decode(fields, len("label="))
        if not isinstance(label, str) or not fields.startswith(" value=", end):
            raise ValueError("public observe returned an invalid AXTextArea label")
        fields = fields[end + 1:]
    if not fields.startswith("value="):
        raise ValueError("public observe omitted the AXTextArea value")
    value, end = decoder.raw_decode(fields, len("value="))
    if (not value or value != expected
            or not re.fullmatch(r"(?: disabled)?(?: focused)?(?: bounds=\[[0-9]+(?:,[0-9]+){3}\])?", fields[end:])):
        raise ValueError("public observe returned an unexpected AXTextArea value or suffix")
    return area[1], value


async def _prove_vm_edit(backend, workspace, home, row, runtime):
    from zeta.protocol.types import ToolCall

    registry, session = await _computer_registry(backend, workspace, home, runtime)
    registry.bind_approval_store(session)

    async def call(call_id, action, **arguments):
        row["computer_calls"] += 1
        row["actions"][action] = row["actions"].get(action, 0) + 1
        # The registry and VM transport own abort and committed receipt delivery.
        return await registry.execute(ToolCall(call_id, "computer", {"action": action, **arguments}))

    task = vm_io.PUBLIC_EDIT_TASK
    expected = task.expected["tide.txt"]
    element_id, before = _proof_observation(await call("observe-before", "observe"), task.initial["tide.txt"])
    after = before.replace("low", "high", 1)
    if before.count("low") != 1 or after != expected:
        raise ValueError("unexpected proof replacement")
    blocks, edit = _proof_result(await call("edit", "edit_text", element_id=element_id,
                                           edits=[{"old": before, "new": after}]), "edit_text")
    revision = edit.get("revision")
    summary = f"edit_text: 1 changed operations, {len(expected)} chars, 1 lines; revision {revision}"
    if (not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{64}", revision)
            or any(type(edit.get(key)) is not int or edit[key] != value for key, value in
                   (("changed_operations", 1), ("final_chars", len(expected)), ("final_lines", 1)))
            or edit.get("has_screenshot") is not False or len(blocks) != 1
            or blocks[0].get("text") != summary):
        raise ValueError("public edit_text rendered or structured receipt did not match the proof edit")
    after_id, readback = _proof_observation(await call("observe-after", "observe"), expected)
    blocks, saved = _proof_result(await call("save", "key", text="cmd+s"), "key")
    if (saved.get("has_screenshot") is not True or [block["type"] for block in blocks[:2]] != ["text", "image"]
            or not blocks[0]["text"].startswith("screenshot ")):
        raise ValueError("public key did not return a save screenshot")
    row["screenshots"] = 3
    # Keep the validated proof evidence without printing images or unrelated AX rows.
    print(f"public proof: observe {element_id} {before!r} -> {summary} -> "
          f"observe {after_id} {readback!r} -> key cmd+s", flush=True)


async def _bounded(tasks, force_stop, *, deadline=None) -> tuple[list[str], bool]:
    """One wall-clock budget; never wait for a cancelled task to cooperate."""
    pending = {asyncio.create_task(operation): name for name, operation in tasks.items()}
    if deadline is None:
        deadline = asyncio.get_running_loop().time() + CLEANUP_SECONDS
    interrupted = False
    while True:
        try:
            done, stalled = await asyncio.wait(pending, timeout=max(0, deadline - asyncio.get_running_loop().time()))
            break
        except asyncio.CancelledError:
            # Repeated signals must not interrupt or extend cleanup.
            interrupted = True
    reasons = []
    for task in stalled:
        task.cancel()
        reasons.append(f"{pending[task]} exceeded cleanup budget")
    for task in done:
        if not task.cancelled() and (error := task.exception()) is not None:
            reasons.append(f"{pending[task]}: {error}")
    if stalled or reasons:
        force_stop()
    return sorted(reasons), interrupted


async def run_trial(task_id, trial, provider, backend, workspace, home, rows):
    from .reset import ForeignWindow, SkipTask, TaskSafetyStop, UnsafeDesktop

    vm = backend.vm if isinstance(backend, VmDesktop) else None
    proof = task_id == vm_io.PUBLIC_EDIT_TASK_ID
    if proof and vm is None:
        raise ValueError("the public edit proof requires an owned VM")
    task = vm_io.PUBLIC_EDIT_TASK if proof else TASKS[task_id]
    row = {"task": task_id, "trial": trial, "window_check": "not_checked", "success": False, "failure_reason": None, "wall_seconds": 0.0,
           "phase_reached": 0, "agent_turns": 0, "steps": 0, "actions": {}, "computer_calls": 0, "actions_per_turn": None,
           "screenshots": 0, "input_tokens": None, "output_tokens": None,
           "cached_input_tokens": None, "cache_write_tokens": None, "estimated_cost_usd": None}
    rows.append(row)
    start = time.monotonic()
    fixture = ExitStack()
    runtime = AsyncExitStack()
    setup = None
    web = None
    window_pending = False
    row["fixture_requests"] = []

    async def work():
        nonlocal setup, web, window_pending
        directory = fixture.enter_context(TemporaryDirectory(dir=workspace.parent, prefix="fixture-"))
        folder = Path(directory) / Path(directory).name
        seed(folder, task)
        target = await vm.stage(folder, task) if vm is not None else folder
        web = fixture.enter_context(serve(task, terminal=TERMINAL_CHECKS.get(task_id))) if task.pages else None
        await backend.preflight()
        # If interrupted during launch, let setup identify the one opened window before closing.
        window_pending = True
        setup = asyncio.create_task(backend.open_window(task, target, web.url if web else ""))
        row["launch_method"] = await (setup if vm is not None else asyncio.shield(setup))
        row["phase_reached"] = 1

        async def launch_second():
            nonlocal window_pending
            await close_and_verify()
            if incomplete := row.get("cleanup_error"):
                raise UnsafeDesktop(incomplete)
            await backend.preflight()
            if execution.cancelling():
                return None
            window_pending = True
            row["window_check"] = "not_checked"
            return await backend.open_window(replace(task, app=task.second_app), folder, "")

        async def handoff():
            nonlocal setup
            # Shield close/verify and second launch as one transaction. Cleanup joins it before closing again.
            if shortcuts := getattr(backend, "refused_shortcuts", None):
                row["refused_shortcuts"] = list(shortcuts)
                shortcuts.clear()
            setup = asyncio.create_task(launch_second())
            row["second_launch_method"] = await asyncio.shield(setup)
            row["phase_reached"] = 2

        prompts = (task.prompt, task.second_prompt) if task.second_prompt else (task.prompt,)
        if proof:
            await _prove_vm_edit(backend, workspace, home, row, runtime)
        else:
            await agent_run(provider, backend, workspace, home, prompts, row, runtime,
                            between_turns=handoff if task.second_app else None)
        if vm is not None:
            await vm.pull(folder, task)
            reasons = [await vm_io.grade_vm_files(folder, task, vm.trial_deadline)]
        else:
            reasons = [web.grade() if web else None, grade_files(folder, task) if web is None or task.second_app else None]
        row["failure_reason"] = "; ".join(reason for reason in reasons if reason) or None

    async def close_and_verify():
        nonlocal window_pending
        if not window_pending:
            return
        try:
            if incomplete := await backend.close_window():
                row["cleanup_error"] = incomplete
                row["failure_reason"] = row["failure_reason"] or incomplete
            row["window_check"] = await backend.verify_windows()
            window_pending = False
            if row["window_check"] == "changed":
                raise backend.windows_changed("pre-existing app windows changed; stopping the suite")
        finally:
            if (pid := getattr(backend, "browser_terminated_pid", None)) is not None:
                row["browser_terminated_pid"] = pid
            if changes := getattr(backend, "window_changes", None):
                row["window_check"] = "changed"
                row["window_changes"] = list(changes)

    async def reset_window():
        if setup is not None:
            try:
                if task.app == BROWSER and row["phase_reached"] == 0 and not setup.done():
                    setup.cancel()
                await asyncio.shield(setup)
            except asyncio.CancelledError:
                if not setup.cancelled():
                    raise
            except (SkipTask, UnsafeDesktop):
                pass  # The trial already reports the setup error.
            finally:
                try:
                    await close_and_verify()
                except ForeignWindow:
                    pass  # foreign_interrupted() marks the trial invalid below.

    async def close_runtime():
        if not execution.done():
            execution.cancel()
            await asyncio.wait({execution})
        await runtime.aclose()

    if vm is not None:
        vm.trial_deadline = asyncio.get_running_loop().time() + TRIAL_SECONDS
    execution = asyncio.create_task(work())
    try:
        async with asyncio.timeout(TRIAL_SECONDS):
            await asyncio.shield(execution)
    except TimeoutError as exc:
        row["failure_reason"] = f"task exceeded {TRIAL_SECONDS}s"
        raise UnsafeDesktop(row["failure_reason"]) from exc
    except asyncio.CancelledError:
        row["failure_reason"] = "cancelled"
        raise
    except SkipTask as exc:
        row["skip_reason"] = row["failure_reason"] = str(exc)
    except TaskSafetyStop as exc:
        row["failure_reason"] = str(exc)
    except UnsafeDesktop as exc:
        row["failure_reason"] = str(exc)
        raise
    except Exception as exc:  # noqa: BLE001 - preserve and grade provider and setup errors
        row["failure_reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        if vm is not None:
            errors, interrupted = [], False
            if not execution.done():
                backend.stop_input()
                execution.cancel()
            # Joining work also joins a cancelled stage, helper request, or pull before cleanup.
            done, _ = await asyncio.wait({execution}, timeout=CLEANUP_SECONDS)
            if not done:
                raise vm_io.unverified_teardown()
            if not execution.cancelled():
                execution.exception()
            for label, cleanup in (("window reset", close_and_verify), ("guest fixture reset", vm.cleanup_fixture),
                                   ("runtime close", runtime.aclose)):
                try:
                    async with asyncio.timeout(CLEANUP_SECONDS):
                        if label == "window reset":
                            if not window_pending or not backend.responsive:
                                continue
                            await vm.check_owner()
                        await cleanup()
                except asyncio.CancelledError:
                    interrupted = True
                    backend.stop_input()
                except Exception as exc:  # noqa: BLE001 - preserve the trial error and record cleanup separately
                    backend.stop_input()
                    errors.append(f"{label}: {str(exc) or type(exc).__name__}")
            fixture.close()
        else:
            if setup is not None and setup.done() and not execution.done():
                backend.stop_input()
            deadline = asyncio.get_running_loop().time() + CLEANUP_SECONDS
            backend.cleanup_deadline = deadline
            errors, interrupted = await _bounded(
                {"window reset": reset_window(), "runtime close": close_runtime()},
                backend.force_stop, deadline=deadline - min(1, CLEANUP_SECONDS / 2),
            )
            storage_errors, storage_interrupted = await _bounded(
                {"fixture storage reset": asyncio.to_thread(fixture.close)}, backend.force_stop, deadline=deadline,
            )
            errors.extend(storage_errors)
            interrupted |= storage_interrupted
        if web is not None:
            requests = row["fixture_requests"] = list(web.requests)
            identical = Counter((r["method"], r["path"], tuple(sorted((k, tuple(v)) for k, v in r["fields"].items())))
                                for r in requests)
            row["fixture_diagnostics"] = {
                "repeated_identical_requests": sum(n - 1 for n in identical.values()),
                "invalid_posts": sum(r["method"] == "POST" for r in requests) - len(web.submissions) + sum(
                    fields.get("state") == ["invalid"] or ("capacity_version" in fields and fields["capacity_version"] != ["3"])
                    for _, fields in web.submissions
                ),
                "loaded_states": [name for _, fields in web.submissions for name in fields.get("loaded", [])],
            }
        row["wall_seconds"] = round(time.monotonic() - start, 3)
        if errors:
            row["cleanup_error"] = "; ".join(errors)
            row["failure_reason"] = row["failure_reason"] or row["cleanup_error"]
            if not asyncio.current_task().cancelling() and (vm is None or sys.exc_info()[0] is None):
                raise UnsafeDesktop(row["cleanup_error"])
        if interrupted:
            row["failure_reason"] = "cancelled"
            raise asyncio.CancelledError
        if isinstance(getattr(backend, "unsafe", None), TaskSafetyStop):
            backend.unsafe = None
    # Only a trial that does not stop the suite can be retried; a raising trial keeps its failure.
    if vm is None and not asyncio.current_task().cancelling() and await backend.foreign_interrupted():
        row["invalid_reason"] = "foreign window"
    if vm is not None and (row["failure_reason"] or vm.retirement_required):
        backend.stop_input()
        raise UnsafeDesktop(row["failure_reason"] or "VM clone retirement required")
    row["success"] = row["failure_reason"] is None and "invalid_reason" not in row
    return row


def _revision() -> str:
    import zeta

    if not Path(zeta.__file__).resolve().is_relative_to(ROOT / "src"):
        raise RuntimeError(f"zeta imported from {zeta.__file__}, not this worktree")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True):
        raise RuntimeError("commit tracked changes before measuring a Zeta revision")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


@dataclass
class SuiteBudget:
    deadline: float
    busy: float
    cost: float = 0.0


async def trial_with_retry(args, task_id, trial, backend, root, home, result, output, budget: SuiteBudget) -> None:
    """Run one trial; a trial spoiled by a foreign browser window waits for a quiet desktop and runs once more."""
    from zeta.providers.factory import build_backend

    task = TASKS[task_id]
    for retry in (False, True):
        backend.cleanup_deadline = None
        if retry or BROWSER in (task.app, task.second_app):
            waited = await wait_for_quiet(backend, budget.busy, settle=retry)
            budget.busy -= waited
            budget.deadline += waited
        budget.deadline += (TRIAL_SECONDS + CLEANUP_SECONDS) * retry
        remaining = budget.deadline - time.monotonic()
        if remaining <= 0 or budget.cost >= SUITE_DOLLARS:
            raise RuntimeError("suite reached its time or estimated spend limit; ask before continuing")
        provider, model = await asyncio.to_thread(build_backend, args.provider, args.model, home=home, require_credentials=True)
        if args.provider != provider.provider or args.model != model:
            raise RuntimeError(f"provider/model resolved to {provider.provider}/{model}, not requested pair")
        with TemporaryDirectory(dir=root, prefix="trial-") as workspace:
            async with asyncio.timeout(remaining):
                row = await run_trial(task_id, trial, provider, backend, Path(workspace), home, result["trials"])
        budget.cost += row["estimated_cost_usd"] or 0
        if not isinstance(backend, VmDesktop):
            atomic_json(output, result)
        outcome = "pass" if row["success"] else f"invalid ({row['invalid_reason']})" if "invalid_reason" in row else row["failure_reason"]
        print(f"{task_id} {trial}/{args.trials}: {outcome}", flush=True)
        if "invalid_reason" not in row:
            return


async def suite(args, lane: Path, output: Path) -> dict:
    from .reset import Desktop, UnsafeDesktop

    proof = args.command == "prove-vm-edit-text"
    name = getattr(args, "vm_guest", None)
    vm = None
    if name is not None:
        if "ZETA_COMPUTER_HELPER" in os.environ:
            raise ValueError("VM mode permits no helper override")
        if not proof and (args.tasks != ["textedit-fill"] or args.group is not None or args.trials != 1
                          or not args.require_no_existing_windows):
            raise ValueError("VM mode requires --tasks textedit-fill --trials 1 --require-no-existing-windows")
        vm = VmTextEdit(name, lane)
    helper = Path(os.environ.get("ZETA_COMPUTER_HELPER", lane / "helper/zeta-computer-helper")).expanduser()
    stamp = datetime.now(UTC).isoformat()
    result = {"schema": SCHEMA, "git_sha": _revision(), "helper_hello": None, "provider": None if proof else args.provider,
                  "model": None if proof else args.model, "started_at": stamp, "trials": [], "status": "aborted", "failure_reason": None}
    if sys.platform != "darwin":
        raise RuntimeError("real desktop eval requires macOS")
    if vm is None and not helper.is_file():
        raise RuntimeError(f"helper not found: {helper}; run scripts/build-computer-helper.sh first")
    with (desktop_lock(lane / "desktop.lock") if vm is None else nullcontext()), TemporaryDirectory(prefix="zeta-cu-") as directory:
        if vm is not None:
            await reserve_vm_output(output)
        elif output.suffix != ".json" or output.exists() or output.is_symlink():
            raise ValueError("--output must be a new .json path")
        root = Path(directory).resolve()
        try:
            with eval_home(root, isolated_account=proof) as home:
                if vm is not None:
                    await vm.bootstrap()
                backend = (Desktop([str(helper)], require_no_windows=args.require_no_existing_windows)
                           if vm is None else VmDesktop(vm))
                try:
                    result["helper_hello"] = hello = await backend.hello()
                    await backend.preflight(hello)
                    if proof:
                        with TemporaryDirectory(dir=root, prefix="trial-") as workspace:
                            await run_trial(vm_io.PUBLIC_EDIT_TASK_ID, 1, None, backend, Path(workspace), home, result["trials"])
                    else:
                        task_ids = args.tasks or GROUPS[args.group or "v2"]
                        budget = SuiteBudget(time.monotonic() + len(task_ids) * args.trials * (TRIAL_SECONDS + CLEANUP_SECONDS), BUSY_SECONDS)
                        for task_id in task_ids:
                            for trial in range(1, args.trials + 1):
                                await trial_with_retry(args, task_id, trial, backend, root, home, result, output, budget)
                finally:
                    if vm is not None:
                        primary = sys.exc_info()[1]
                        try:
                            await backend.shutdown()
                        except Exception as exc:  # Keep the first VM failure.
                            if primary is None:
                                raise
                            print(f"VM helper shutdown: {exc}", file=sys.stderr, flush=True)
                    else:
                        errors, interrupted = await _bounded(
                            {"helper shutdown": asyncio.to_thread(backend.close)}, backend.force_stop,
                            deadline=backend.cleanup_deadline,
                        )
                        if interrupted:
                            raise asyncio.CancelledError
                        if errors:
                            raise UnsafeDesktop("; ".join(errors))
            result["status"] = "complete"
        except asyncio.CancelledError:
            result["failure_reason"] = "cancelled"
            raise
        except Exception as exc:
            if isinstance(exc, DesktopBusy):
                result["status"] = "desktop busy"
            result["failure_reason"] = str(exc) or type(exc).__name__
            raise
        finally:
            if vm is None:
                atomic_json(output, result)
        if vm is not None:
            await vm_io.write_vm_result(output, result, vm.trial_deadline)
    return result


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the suite on the local macOS desktop")
    selection = run.add_mutually_exclusive_group()
    selection.add_argument("--group", choices=tuple(GROUPS), help="task group (default: v2)")
    selection.add_argument("--tasks", nargs="+", choices=tuple(TASKS), help="exact task ids")
    run.add_argument("--require-no-existing-windows", action="store_true",
                     help="skip if the task app already has windows")
    run.add_argument("--trials", type=int, default=1)
    run.add_argument("--vm-guest", metavar="NAME", help="one owned disposable TextEdit guest")
    run.add_argument("--provider", default=DEFAULT_PROVIDER)
    run.add_argument("--model", default=DEFAULT_MODEL)
    run.add_argument("--output", type=Path)
    proof = commands.add_parser("prove-vm-edit-text", help="prove one public TextEdit edit in an owned VM", allow_abbrev=False)
    proof.add_argument("--vm-guest", required=True, metavar="NAME")
    proof.add_argument("--output", required=True, type=Path, metavar="NEW.json")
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
        if args.command == "run" and (args.trials < 1 or (args.tasks and len(set(args.tasks)) != len(args.tasks))):
            cli.error("--trials must be positive and --tasks must not contain duplicates")
        lane = Path.home() / ".zeta/scratch/cu-improve"
        output = args.output or lane / "results" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ.json")
        print(f"results: {output}", flush=True)
        # asyncio.run() drains all cancelled tasks without a deadline. An abandoned
        # runtime on this one-shot CLI must not keep the desktop lane hostage.
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(_interruptible(args, lane, output))
        finally:
            loop.close()
    except asyncio.CancelledError:
        if vm_io.teardown_unverified:
            cli.exit(vm_io.RETAIN_EXIT, "eval cancelled with unverified VM teardown\n")
        cli.exit(130, "eval cancelled\n")
    except (RuntimeError, OSError, ValueError) as exc:
        cli.exit(vm_io.RETAIN_EXIT if vm_io.teardown_unverified else 2, f"eval: {exc}\n")
    if vm_io.teardown_unverified:
        cli.exit(vm_io.RETAIN_EXIT, "unverified VM teardown\n")
    if not all(row["success"] or row.get("skip_reason") or row.get("invalid_reason") for row in result["trials"]):
        cli.exit(1, "one or more trials failed grading or execution\n")


if __name__ == "__main__":
    main()
