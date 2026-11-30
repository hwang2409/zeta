"""bounded phase-0 and computer-use evaluation orchestration."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import os
import platform
import shutil
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from .fixture import trial_state
from .grade import grade_trial

EXPECTED_PROVIDER = "codex"
EXPECTED_MODEL = "gpt-5.6-luna"
TRIAL_DEADLINE = 300
PILOT_DEADLINE = 1200
CLOSE_TIMEOUT = 10
TASK = "Open the local zeta fixture in Safari and click the blue target exactly once."


@dataclasses.dataclass(frozen=True)
class SafariOwnership:
    window_id: str
    tab_id: str


class BrowserAdapter(Protocol):
    async def open_owned(self, url: str) -> SafariOwnership: ...
    async def cleanup_owned(self, ownership: SafariOwnership) -> dict[str, Any]: ...


CleanupEvidence = dict[str, Any]


def _empty_cleanup() -> CleanupEvidence:
    return {
        "fixture_dead": False,
        "backend_closed": False,
        "owned_browser_state_removed": False,
        "owned_window_missing": False,
        "owned_window_tabs_changed": False,
        "close_failed": False,
        "other_app_frontmost": False,
        "errors": [],
    }


class ProviderAdapter(Protocol):
    provider: str
    model: str


class TrialFixture(Protocol):
    url: str
    async def close_and_verify(self) -> bool: ...


@contextlib.contextmanager
def prepare_home(run_dir: Path):
    old = {key: os.environ.get(key) for key in ("ZETA_HOME", "ZETA_ACCOUNT_HOME")}
    run_dir = run_dir.resolve()
    home = (run_dir / "zeta-home").resolve()
    real = Path.home() / ".zeta"
    if home == real or home.is_symlink():
        raise RuntimeError("refusing a real or symlinked ZETA_HOME")
    home.mkdir(parents=True, exist_ok=True)
    settings = home / "settings.toml"
    if not settings.exists():
        settings.write_text('[computer]\nenabled = true\ndefault_app_access = "allow"\n')
    os.environ["ZETA_HOME"] = str(home)
    os.environ["ZETA_ACCOUNT_HOME"] = str(real)
    try:
        yield home
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _event_metrics(events: list[Any]) -> dict[str, Any]:
    actions: list[str] = []
    usage = 0
    for event in events:
        call = getattr(event, "tool_call", None)
        if call is not None and call.name == "computer":
            action = call.arguments.get("action")
            if isinstance(action, str):
                actions.append(action)
        data = getattr(event, "data", {})
        if isinstance(data, dict):
            value = data.get("usage", {}).get("total_tokens", 0)
            if isinstance(value, int):
                usage += value
    return {"computer_actions": actions, "usage_tokens": usage, "provider_events": len(events)}


async def phase0(run_dir: Path, backend: Any | None = None) -> dict[str, Any]:
    with prepare_home(run_dir):
        return await _phase0(run_dir, backend)


async def _phase0(run_dir: Path, backend: Any | None = None) -> dict[str, Any]:
    if backend is None:
        if platform.system() != "Darwin":
            raise RuntimeError("phase 0 requires macOS")
        from zeta.tools.computer.mac import make_mac_backend
        backend = make_mac_backend()
        if backend is None:
            raise RuntimeError("macOS helper is not built")
    events: list[dict[str, Any]] = []
    try:
        cold = time.perf_counter_ns()
        await backend.screenshot()
        cold_end = time.perf_counter_ns()
        for _ in range(20):
            started = time.perf_counter_ns()
            frame = await backend.screenshot()
            ended = time.perf_counter_ns()
            events.append({"monotonic_ns": started, "ended_ns": ended, "action": "screenshot", "width": frame.width, "height": frame.height, "scale": frame.scale, "origin": [frame.origin_x, frame.origin_y], "image_bytes": len(frame.image)})
        for _ in range(100):
            started = time.perf_counter_ns()
            x, y = await backend.cursor_position()
            ended = time.perf_counter_ns()
            events.append({"monotonic_ns": started, "ended_ns": ended, "action": "cursor_position", "x": x, "y": y})
    finally:
        close = getattr(backend, "close", None)
        if close:
            result = close()
            if hasattr(result, "__await__"):
                await result
    _atomic_json(run_dir / "manifest.json", {"phase": "phase0", "python": sys.version, "platform": platform.platform()})
    (run_dir / "events.jsonl").write_text("\n".join(json.dumps(e, sort_keys=True) for e in events) + "\n")
    return {"kind": "phase0", "cold_start_ns": cold_end - cold, "events": events, "input_events": []}


async def _wait_fixture(url: str) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            response = await asyncio.to_thread(urllib.request.urlopen, url, timeout=1)
            response.close()
            return
        except OSError:
            await asyncio.sleep(0.05)
    raise RuntimeError("fixture did not start")


async def _preflight(backend: Any) -> None:
    state = await backend.state()
    if state.locked or state.secure_input or state.frontmost_bundle_id == "com.apple.SecurityAgent":
        raise RuntimeError("desktop preflight refused input")


class MacSafari:
    """Stateless Safari ownership adapter."""

    @staticmethod
    async def _osascript(source: str) -> str:
        process = await asyncio.create_subprocess_exec("osascript", "-e", source, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            stdout, stderr = await process.communicate()
        except BaseException as exc:
            if process.returncode is None:
                process.kill()
            try:
                async with asyncio.timeout(CLOSE_TIMEOUT):
                    await process.wait()
            except TimeoutError:
                exc.add_note("osascript did not exit after kill")
            raise
        if process.returncode:
            raise RuntimeError(stderr.decode(errors="replace").strip() or f"osascript exited {process.returncode}")
        return stdout.decode()

    async def open_owned(self, url: str) -> SafariOwnership:
        escaped = url.replace('\\', '\\\\').replace('"', '\\"')
        output = await self._osascript(f"""tell application \"Safari\"
   set ownedTab to make new document with properties {{URL:\"{escaped}\"}}
   set ownedWindow to window of ownedTab
   return (id of ownedWindow as text) & tab & (id of ownedTab as text)
 end tell""")
        parts = output.strip().split("\t")
        if len(parts) != 2 or not all(parts):
            raise RuntimeError("Safari did not return an ownership token")
        return SafariOwnership(parts[0], parts[1])

    async def cleanup_owned(self, ownership: SafariOwnership) -> CleanupEvidence:
        status = await self._osascript("""tell application "System Events"
   set frontmostBundle to ""
   try
     set frontmostBundle to bundle identifier of first application process whose frontmost is true
   end try
   return (exists application process "Safari") & tab & frontmostBundle
 end tell""")
        status_parts = status.rstrip("\n").split("\t")
        if len(status_parts) != 2 or not status_parts[0]:
            raise RuntimeError("Safari cleanup process observation was invalid")
        running, frontmost_bundle = status_parts
        result = _empty_cleanup()
        result["other_app_frontmost"] = frontmost_bundle != "com.apple.Safari"
        if running != "true":
            result["owned_window_missing"] = True
            return result
        # shortcut: one script narrows the check-to-close gap but does not lock Safari.
        try:
            outcome = (await self._osascript(f"""tell application "Safari"
   if not (exists window id {ownership.window_id}) then return "owned_window_missing"
   set ownedWindow to window id {ownership.window_id}
   set tabIds to id of every tab of ownedWindow
   if (count of tabIds) is not 1 then return "owned_window_tabs_changed"
   if (item 1 of tabIds as text) is not "{ownership.tab_id}" then return "owned_window_tabs_changed"
   close ownedWindow
   return "closed"
 end tell""")).strip()
            if outcome not in {"closed", "owned_window_missing", "owned_window_tabs_changed"}:
                raise RuntimeError("Safari cleanup outcome was invalid")
        except Exception as exc:  # noqa: BLE001 - retain truthful partial evidence
            result["close_failed"] = True
            result["errors"].append(str(exc) or type(exc).__name__)
        else:
            result["owned_browser_state_removed" if outcome == "closed" else outcome] = True
        return result


async def _close_backend(backend: Any) -> bool:
    close = getattr(backend, "close", None)
    if close is None:
        return True
    result = close()
    if hasattr(result, "__await__"):
        await result
    return bool(getattr(backend, "closed", True))


async def _run_zeta_loop(provider: ProviderAdapter, backend: Any, run_dir: Path) -> dict[str, Any]:
    from zeta.config.settings import ComputerUseConfig
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import MessageOrigin, StreamEventType
    from zeta.runtime.loop import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.tools import ToolRegistry

    session = ConversationStore(run_dir / "session", cwd=run_dir)
    registry = ToolRegistry(run_dir, session_store=session, skill_catalog=SkillCatalog.empty(), computer=ComputerUseConfig(enabled=True, default_app_access="allow"), required_tool_names=("computer",))
    registry.computer_backend = backend
    loop = AgentLoop(provider, session, registry=registry, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True, max_turns=8)
    events: list[Any] = []
    cancellation = None
    try:
        await loop.activate()
        async for event in loop.run_turn(TASK, origin=MessageOrigin.USER):
            events.append(event)
            if event.type is StreamEventType.ERROR:
                raise RuntimeError(event.error.message if event.error else "provider failed")
    except asyncio.CancelledError as exc:
        cancellation = exc
    finally:
        close_failure = None
        for close in (loop.close, registry.close):
            task = asyncio.create_task(close())
            interrupted = await _drain(task, CLOSE_TIMEOUT)
            cancellation = cancellation or interrupted
            try:
                _cleanup_result(task)
            except asyncio.CancelledError as exc:
                cancellation = cancellation or exc
            except Exception as exc:  # noqa: BLE001 - the other close must still run
                close_failure = close_failure or exc
        try:
            session.close()
        finally:
            if cancellation is not None:
                raise cancellation
        if close_failure is not None:
            raise close_failure
    return _event_metrics(events)


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        task.exception()


async def _drain(task: asyncio.Task[Any], timeout: float) -> asyncio.CancelledError | None:
    # Wait without forwarding cancellation or renewing the budget on repeated cancels.
    clock = asyncio.get_running_loop().time
    deadline = clock() + timeout
    cancellation = None
    while not task.done() and (remaining := deadline - clock()) > 0:
        try:
            await asyncio.wait({task}, timeout=remaining)
        except asyncio.CancelledError as exc:
            cancellation = cancellation or exc
    return cancellation


def _cleanup_result(task: asyncio.Task[Any]) -> Any:
    if not task.done():
        task.cancel()
        task.add_done_callback(_consume_task_exception)
        raise TimeoutError("cleanup exceeded its deadline")
    return task.result()


async def _bounded(awaitable: Any, timeout: float, *, drain_timeout: float) -> Any:
    task = asyncio.create_task(awaitable)
    cancellation = None
    try:
        done, _ = await asyncio.wait({task}, timeout=timeout)
    except asyncio.CancelledError as exc:
        cancellation = exc
    else:
        if task in done:
            return task.result()
    task.cancel()
    interrupted = await _drain(task, drain_timeout)
    task.add_done_callback(_consume_task_exception)
    if cancellation is not None or interrupted is not None:
        raise cancellation or interrupted
    raise TimeoutError("operation exceeded its deadline")


async def _cleanup_step(name: str, action: Callable[[], Any]) -> CleanupEvidence:
    observed = action()
    if hasattr(observed, "__await__"):
        observed = await _bounded(observed, CLOSE_TIMEOUT, drain_timeout=CLOSE_TIMEOUT)
    if name == "backend":
        return {"backend_closed": bool(observed)}
    if name == "fixture":
        return {"fixture_dead": bool(observed)}
    return {key: observed[key] for key in _empty_cleanup() if key in observed}


async def _cleanup_trial(
    backend: Any,
    fixture: Any | None,
    browser: BrowserAdapter | None,
    ownership: SafariOwnership | None,
) -> CleanupEvidence:
    evidence = _empty_cleanup()
    errors: list[str] = evidence["errors"]
    steps: list[tuple[str, Callable[[], Any]]] = []
    if browser is not None and ownership is not None:
        steps.append(("browser", lambda: browser.cleanup_owned(ownership)))
    steps.append(("backend", lambda: _close_backend(backend)))
    if fixture is not None:
        steps.append(("fixture", lambda: _close_fixture(fixture)))
    for name, action in steps:
        try:
            step = await _cleanup_step(name, action)
            errors.extend(step.pop("errors", ()))
            evidence.update(step)
        except Exception as exc:  # noqa: BLE001 - other cleanup steps must still run
            errors.append(str(exc) or type(exc).__name__)
    return evidence


async def run_trial(
    run_dir: Path,
    trial: int,
    provider: ProviderAdapter,
    backend: Any,
    *,
    fixture_factory: Callable[[Path, int], Any] | None = None,
    browser: BrowserAdapter | None = None,
) -> dict[str, Any]:
    """Own one complete trial, including all resources and verified cleanup."""
    fixture: Any | None = None
    ownership: SafariOwnership | None = None
    result: dict[str, Any] | None = None
    failure: BaseException | None = None
    try:
        state = trial_state(run_dir / "fixture", trial)
        fixture = fixture_factory(run_dir / "fixture", trial) if fixture_factory else await _start_fixture(run_dir / "fixture", trial)
        url = getattr(fixture, "url", "http://127.0.0.1:8765") + "/"
        if fixture_factory is None:
            await _wait_fixture(url)
        if getattr(backend, "url", None) is None:
            backend.url = url.rstrip("/")
        if not getattr(backend, "nonce", None):
            backend.nonce = state["nonce"]
        await _preflight(backend)
        if browser is not None:
            ownership = await browser.open_owned(url)
        if provider.provider != EXPECTED_PROVIDER or provider.model != EXPECTED_MODEL:
            raise RuntimeError(f"provider/model contract mismatch: {provider.provider}/{provider.model}")
        metrics = await _bounded(_run_zeta_loop(provider, backend, run_dir), TRIAL_DEADLINE, drain_timeout=2 * CLOSE_TIMEOUT + 1)
        grade = grade_trial(trial_state(run_dir / "fixture", trial))
        if not grade["pass"]:
            raise RuntimeError(f"trial {trial} grade failed")
        result = {"trial": trial, "provider": provider.provider, "model": provider.model, "metrics": metrics, "grade": {"trial": trial, "pass": grade["pass"], "clicks": grade["clicks"], "valid_clicks": grade["valid_clicks"]}, "status": "complete"}
    except BaseException as exc:  # noqa: BLE001 - cleanup must run for cancellation and timeout
        failure = exc
    cleanup_task = asyncio.create_task(_cleanup_trial(backend, fixture, browser, ownership))
    # Allow all three steps their own execution and drain budgets.
    cancellation = await _drain(cleanup_task, 6 * CLOSE_TIMEOUT + 1)
    try:
        cleanup = _cleanup_result(cleanup_task)
    except (TimeoutError, asyncio.CancelledError) as exc:
        cleanup = _empty_cleanup()
        cleanup["errors"].append(str(exc) or type(exc).__name__)
        if isinstance(exc, asyncio.CancelledError):
            cancellation = cancellation or exc
        elif failure is None:
            failure = exc
    if cancellation is not None and not isinstance(failure, asyncio.CancelledError):
        failure = cancellation
    if result is not None and failure is None:
        if not all(cleanup[key] for key in ("fixture_dead", "backend_closed", "owned_browser_state_removed")):
            failure = RuntimeError(f"trial cleanup failed: {cleanup}")
            failure.cleanup = cleanup
            raise failure
        result["cleanup"] = cleanup
        return result
    failure.cleanup = cleanup
    raise failure


async def _close_fixture(fixture: Any) -> bool:
    close = getattr(fixture, "close_and_verify", None)
    if close is not None:
        result = close()
        if hasattr(result, "__await__"):
            result = await result
        return bool(result)
    process = fixture
    if process.returncode is None:
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), 5)
        except TimeoutError:
            process.kill()
            await asyncio.wait_for(process.wait(), CLOSE_TIMEOUT)
    return process.returncode is not None


async def pilot(
    run_dir: Path,
    trials: int = 3,
    *,
    provider_factory: Callable[[int], ProviderAdapter] | None = None,
    backend_factory: Callable[[int], Any] | None = None,
    fixture_factory: Callable[[Path, int], Any] | None = None,
    browser_factory: Callable[[], BrowserAdapter] | None = None,
    timeout_factory: Callable[[float], Any] = asyncio.timeout,
) -> dict[str, Any]:
    if trials != 3:
        raise ValueError("the pilot is exactly three trials")
    with prepare_home(run_dir):
        return await _pilot(
            run_dir,
            provider_factory=provider_factory or (lambda _: _production_provider(run_dir)),
            backend_factory=backend_factory or (lambda _: _production_backend()),
            fixture_factory=fixture_factory,
            browser_factory=browser_factory or _production_browser,
            timeout_factory=timeout_factory,
        )


def _aggregate_cleanup(trial_cleanup: list[CleanupEvidence]) -> CleanupEvidence:
    cleanup = {
        "fixture_dead": all(item["fixture_dead"] for item in trial_cleanup),
        "backend_closed": all(item["backend_closed"] for item in trial_cleanup),
        "owned_browser_state_removed": all(item["owned_browser_state_removed"] for item in trial_cleanup),
        "owned_window_missing": any(item["owned_window_missing"] for item in trial_cleanup),
        "owned_window_tabs_changed": any(item["owned_window_tabs_changed"] for item in trial_cleanup),
        "close_failed": any(item["close_failed"] for item in trial_cleanup),
        "other_app_frontmost": any(item["other_app_frontmost"] for item in trial_cleanup),
        "errors": [error for item in trial_cleanup for error in item["errors"]],
        "disposable_home_removed": False,
    }
    if not trial_cleanup:
        cleanup.update({"fixture_dead": False, "backend_closed": False, "owned_browser_state_removed": False})
    return cleanup


async def _pilot(
    run_dir: Path,
    *,
    provider_factory: Callable[[int], ProviderAdapter],
    backend_factory: Callable[[int], Any],
    fixture_factory: Callable[[Path, int], Any] | None,
    browser_factory: Callable[[], BrowserAdapter | None],
    timeout_factory: Callable[[float], Any],
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    trial_cleanup: list[CleanupEvidence] = []
    status = "failed"
    error: str | None = None
    try:
        async with timeout_factory(PILOT_DEADLINE):
            for trial in range(1, 4):
                provider = provider_factory(trial)
                backend = backend_factory(trial)
                browser = browser_factory()
                async with timeout_factory(TRIAL_DEADLINE):
                    results.append(await run_trial(run_dir, trial, provider, backend, fixture_factory=fixture_factory, browser=browser))
                    trial_cleanup.append(results[-1]["cleanup"])
        status = "complete"
    except BaseException as exc:
        status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "timeout" if isinstance(exc, TimeoutError) else "failed"
        error = type(exc).__name__ if status != "failed" else str(exc) or type(exc).__name__
        cleanup = getattr(exc, "cleanup", None)
        if isinstance(exc, TimeoutError) and isinstance(exc.__cause__, asyncio.CancelledError):
            # asyncio.timeout() keeps the original cancellation as its cause.
            cleanup = getattr(exc.__cause__, "cleanup", cleanup)
        if cleanup is not None:
            trial_cleanup.append(cleanup)
        raise
    finally:
        cleanup = _aggregate_cleanup(trial_cleanup)
        home = run_dir / "zeta-home"
        try:
            if home.exists():
                shutil.rmtree(home)
            cleanup["disposable_home_removed"] = not home.exists()
        except OSError as exc:
            cleanup["home_error"] = str(exc)
        if not cleanup["disposable_home_removed"]:
            status = "failed"
        payload = {"status": status, "error": error, "provider": EXPECTED_PROVIDER, "model": EXPECTED_MODEL, "trials": results if status == "complete" else [], "cleanup": cleanup}
        _atomic_json(run_dir / "cleanup.json", cleanup)
        _atomic_json(run_dir / "pilot.json", payload)
    return payload


def _production_browser() -> BrowserAdapter | None:
    return MacSafari() if platform.system() == "Darwin" else None


def _production_backend() -> Any:
    if platform.system() != "Darwin":
        raise RuntimeError("pilot requires macOS")
    from zeta.tools.computer.mac import make_mac_backend
    backend = make_mac_backend()
    if backend is None:
        raise RuntimeError("macOS helper is not built")
    return backend


def _production_provider(run_dir: Path) -> ProviderAdapter:
    from zeta.providers.factory import build_backend
    backend, model = build_backend(EXPECTED_PROVIDER, EXPECTED_MODEL, home=run_dir / "zeta-home", require_credentials=True)
    if backend.provider != EXPECTED_PROVIDER or model != EXPECTED_MODEL:
        raise RuntimeError(f"provider/model selection mismatch: {backend.provider}/{model}")
    return backend


async def _start_fixture(state_dir: Path, trial: int) -> Any:
    return await asyncio.create_subprocess_exec(sys.executable, "-m", "evals.computer_macos.fixture", "--port", "8765", "--state-dir", str(state_dir), "--trial", str(trial))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("phase0", "pilot"))
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(phase0(args.run_dir) if args.mode == "phase0" else pilot(args.run_dir))


if __name__ == "__main__":
    main()
