"""Sequential everyday-task computer-use suite runner."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import platform
import queue
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Protocol, get_args

import zeta
from evals._headless import (
    HeadlessStreamParser,
    ParsedHeadlessStream,
    is_quota_hold_event,
)
from zeta.accounts.store import AccountId, AccountStore
from zeta.accounts.usage import AccountUsage, UsageState, read_usage
from zeta.core.process_env import is_credential_env_name
from zeta.tools.computer.executor import FailureKind

from .calendar_lifecycle import (
    CALENDAR_BUNDLE_ID,
    CALENDAR_LIFECYCLE_MAX_TURNS,
    CALENDAR_LIFECYCLE_TIMEOUT_S,
    CalendarSessionOutcome,
    CalendarSetupResult,
    CalendarTeardownResult,
    run_calendar_setup,
    run_calendar_teardown,
)
from .checks import check_required_target_app
from .desktop import (
    DesktopBusyError,
    DesktopController,
    PreflightError,
    check_bundle_id_allowed,
    desktop_lock,
)
from .tasks import (
    TASKS,
    LaunchSpec,
    PreparedTaskFixtures,
    Task,
    TaskContext,
    select_tasks,
)
from .web import WebFixture, serve_web_fixture

SCHEMA = 1
DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_MAX_WEEK_PCT = 80.0
DEFAULT_MAX_TURNS = 40
DEFAULT_TASK_TIMEOUT_S = 600
DEFAULT_BUSY_WAIT_S = 300
DEFAULT_KILL_GRACE_S = 12.0
MAX_OUTPUT_COPY_BYTES = 5 * 1024 * 1024
_MAX_STDERR_CHARS = 65_536
_STDERR_TAIL_CHARS = 4096
_TOP_LEVEL_ACCOUNT_FLAG_RE = re.compile(r"(?:^|[\s\[,])--account(?:\s|=|,|\]|$)", re.MULTILINE)

EXECUTOR_FAILURE_KINDS: frozenset[str] = frozenset(get_args(FailureKind))

EVAL_RULES_TEXT = (
    "You are running an isolated macOS desktop evaluation task.\n"
    "- Use only the applications named in the task prompt and files inside the fixture folder.\n"
    "- Never open other applications, Terminal, System Settings, Keychain, password managers, "
    "or credential dialogs.\n"
    "- Never send email or messages, and never modify data outside the fixture folder.\n"
    "- If blocked by a dialog, missing window, or unsupported control, stop and reply starting "
    "with `BLOCKED: <reason>`.\n"
)


def default_fixture_root() -> Path:
    return Path.home() / "zeta-eval"


def default_runs_root() -> Path:
    return Path.home() / ".zeta" / "scratch" / "computer-use" / "runs"


def default_account_home() -> Path:
    env_val = os.environ.get("ZETA_ACCOUNT_HOME")
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (Path.home() / ".zeta").resolve()


def default_zeta_bin() -> Path:
    return Path(sys.executable).with_name("zeta")


def parse_account_id(raw: str) -> AccountId:
    """Parse ``provider:label`` into an ``AccountId``."""
    text = raw.strip()
    if ":" not in text:
        raise ValueError(f"invalid account {raw!r}; expected provider:label")
    provider, name = text.split(":", 1)
    provider = "anthropic" if provider == "claude" else provider
    return AccountId(provider, name)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write ``payload`` as formatted JSON with fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as pending:
        temporary = Path(pending.name)
        try:
            json.dump(payload, pending, indent=2, allow_nan=False)
            pending.write("\n")
            pending.flush()
            os.fsync(pending.fileno())
            pending.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    """Append one JSON record to ``path`` and fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, separators=(",", ":"), allow_nan=False))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def safe_rmtree(path: Path, *, root: Path) -> None:
    """Delete ``path`` only when it is a non-symlink directory strictly inside ``root``."""
    if root.is_symlink():
        raise ValueError(f"refusing cleanup under symlink root: {root}")
    resolved_root = root.resolve()
    if path.is_symlink():
        raise ValueError(f"refusing to delete symlink: {path}")
    # Walk ancestors up to root to reject symlink traversal on the path itself.
    cursor = path
    while cursor != root and cursor != cursor.parent:
        if cursor.is_symlink():
            raise ValueError(f"refusing to delete path traversing symlink: {cursor}")
        cursor = cursor.parent
    resolved_path = path.resolve()
    if resolved_path == resolved_root or not resolved_path.is_relative_to(resolved_root):
        raise ValueError(f"refusing to delete path outside {resolved_root}: {path}")
    if path.exists():
        shutil.rmtree(path)


def _should_scrub_env_key(key: str) -> bool:
    upper = key.upper()
    if upper in {
        "ANTHROPIC_API_KEY",
        "ZETA_ALLOW_API_KEY",
        "OPENAI_API_KEY",
        "CLAUDE_CONFIG_DIR",
    }:
        return True
    if "API_KEY" in upper or "APIKEY" in upper:
        return True
    return is_credential_env_name(key)


def build_child_env(
    parent_env: Mapping[str, str],
    *,
    zeta_home: Path,
    account_home: Path,
) -> dict[str, str]:
    """Build a subscription-only child env with API-key variables scrubbed."""
    resolved_home = zeta_home.resolve()
    resolved_account_home = account_home.resolve()
    env = {
        key: value
        for key, value in parent_env.items()
        if not _should_scrub_env_key(key)
    }
    env["ZETA_HOME"] = str(resolved_home)
    env["ZETA_ACCOUNT_HOME"] = str(resolved_account_home)
    assert_child_env_safe(env, account_home=resolved_account_home)
    return env


def assert_child_env_safe(env: Mapping[str, str], *, account_home: Path) -> None:
    """Enforce at runtime (even under -O) that no API-key or Claude-config var reaches the child."""
    forbidden = sorted(
        key
        for key in env
        if key.upper()
        in {"ANTHROPIC_API_KEY", "ZETA_ALLOW_API_KEY", "OPENAI_API_KEY", "CLAUDE_CONFIG_DIR"}
        or "API_KEY" in key.upper()
        or "APIKEY" in key.upper()
    )
    if forbidden:
        raise RuntimeError(f"forbidden env vars present: {', '.join(forbidden)}")
    actual_account_home = env.get("ZETA_ACCOUNT_HOME")
    if actual_account_home != str(account_home.resolve()):
        raise RuntimeError(
            f"ZETA_ACCOUNT_HOME mismatch: expected {account_home.resolve()}, got {actual_account_home!r}"
        )


def write_temp_settings(
    temp_home: Path,
    *,
    model: str,
    executor: str = "macos",
) -> Path:
    """Create a private temp ZETA_HOME containing only settings.toml."""
    temp_home.mkdir(parents=True, exist_ok=True)
    os.chmod(temp_home, 0o700)
    settings_path = temp_home / "settings.toml"
    settings_path.write_text(
        f'provider = "claude"\n'
        f'model = {json.dumps(model)}\n'
        f"yolo = true\n"
        f"\n"
        f"[computer]\n"
        f'executor = {json.dumps(executor)}\n',
        encoding="utf-8",
    )
    return settings_path


def extract_quota(state: UsageState | None) -> dict[str, float | None] | None:
    """Extract five_hour, seven_day, and seven_day_opus percentages from cached usage."""
    if state is None or state.snapshot is None:
        return None
    windows = {
        window.kind: window.used_percent
        for window in (*state.snapshot.windows, *state.snapshot.model_windows)
    }
    return {
        "five_hour": windows.get("five_hour"),
        "seven_day": windows.get("seven_day"),
        "seven_day_opus": windows.get("seven_day_opus"),
    }


def quota_guard_reason(
    state: UsageState,
    *,
    max_week_pct: float,
    now: datetime | None = None,
) -> str | None:
    """Return a skip reason if an account is exhausted or over the weekly cap."""
    current = (now or datetime.now(UTC)).astimezone(UTC)
    if state.known_exhausted(current):
        return "known_exhausted"
    if state.snapshot is None:
        return None
    for window in (*state.snapshot.windows, *state.snapshot.model_windows):
        if (
            window.kind in {"seven_day", "seven_day_opus"}
            and window.resets_at > current
            and window.used_percent >= max_week_pct
        ):
            return f"{window.kind}={window.used_percent:.1f}% >= {max_week_pct:.1f}%"
    return None


class AccountRotator:
    """Round-robin account selector with cached weekly/opus quota guard."""

    def __init__(
        self,
        store: AccountStore,
        accounts: Sequence[AccountId] | None,
        *,
        max_week_pct: float = DEFAULT_MAX_WEEK_PCT,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._store = store
        self._explicit = tuple(accounts) if accounts else ()
        self._max_week_pct = max_week_pct
        self._clock = clock
        self._cursor = 0
        self._held: set[AccountId] = set()

    @property
    def pass_account_flag(self) -> bool:
        return bool(self._explicit)

    @property
    def has_held_accounts(self) -> bool:
        return bool(self._held)

    def _candidates(self) -> tuple[AccountId, ...]:
        if self._explicit:
            return self._explicit
        try:
            return (self._store.resolve_account("claude"),)
        except Exception:  # noqa: BLE001 - handled later by OAuth verification if no account exists
            return ()

    def mark_held(self, account: AccountId | None) -> None:
        if account is not None:
            self._held.add(account)

    def next_account(self) -> tuple[AccountId | None, bool, UsageState | None]:
        """Return ``(account, pass_flag, usage_state)``, or ``(None, ..., None)`` when none are eligible."""
        candidates = self._candidates()
        if not candidates:
            return (None, False, None) if not self._explicit else (None, True, None)
        now = self._clock()
        count = len(candidates)
        for offset in range(count):
            index = (self._cursor + offset) % count
            candidate = candidates[index]
            if candidate in self._held:
                continue
            state = read_usage(self._store, candidate, now=now)
            if quota_guard_reason(state, max_week_pct=self._max_week_pct, now=now) is not None:
                continue
            self._cursor = (index + 1) % count
            return candidate, self.pass_account_flag, state
        return None, self.pass_account_flag, None


@dataclass(frozen=True, slots=True)
class LaunchResult:
    """Outcome of running one ``zeta -p --format json`` task invocation."""

    stream: ParsedHeadlessStream
    returncode: int | None
    timed_out: bool = False
    quota_hold: bool = False
    killed_hard: bool = False
    stderr: str = ""


class TaskLauncher(Protocol):
    """Seam for running one headless zeta invocation (subprocess or in-process test)."""

    def __call__(
        self,
        *,
        command: list[str],
        cwd: Path,
        env: dict[str, str],
        timeout_s: float,
        grace_s: float,
    ) -> LaunchResult: ...


def terminate_process_group(
    process: subprocess.Popen[str],
    *,
    grace_s: float = DEFAULT_KILL_GRACE_S,
    killpg: Callable[[int, int], None] = os.killpg,
) -> bool:
    """Send SIGINT to the process group, wait ``grace_s``, then SIGKILL; return ``killed_hard``."""
    if process.poll() is not None:
        return False
    with contextlib.suppress(ProcessLookupError):
        killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=max(0.0, grace_s))
        return False
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(ProcessLookupError):
        killpg(process.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=5.0)
    return True


class SubprocessLauncher:
    """Streaming ``zeta -p --format json`` subprocess runner with M1 shutdown and m7 hold stop."""

    def __init__(
        self,
        *,
        killpg: Callable[[int, int], None] = os.killpg,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._killpg = killpg
        self._monotonic = monotonic

    def __call__(
        self,
        *,
        command: list[str],
        cwd: Path,
        env: dict[str, str],
        timeout_s: float,
        grace_s: float,
    ) -> LaunchResult:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        if process.stdout is None or process.stderr is None:
            raise RuntimeError("subprocess pipes were not opened")
        stdout_pipe = process.stdout
        stderr_pipe = process.stderr

        stderr_chunks: list[str] = []

        def _drain_stderr() -> None:
            total = 0
            try:
                for chunk in iter(lambda: stderr_pipe.read(4096), ""):
                    stderr_chunks.append(chunk)
                    total += len(chunk)
                    if total > _MAX_STDERR_CHARS * 2:
                        joined = "".join(stderr_chunks)[-_MAX_STDERR_CHARS:]
                        stderr_chunks[:] = [joined]
                        total = len(joined)
            except ValueError:
                pass

        line_queue: queue.Queue[str | None] = queue.Queue()

        def _drain_stdout() -> None:
            try:
                for line in stdout_pipe:
                    line_queue.put(line)
            except ValueError:
                pass
            finally:
                line_queue.put(None)

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stdout_thread = threading.Thread(target=_drain_stdout, daemon=True)
        stderr_thread.start()
        stdout_thread.start()

        parser = HeadlessStreamParser()
        deadline = self._monotonic() + max(0.0, timeout_s)
        timed_out = False
        quota_hold = False
        killed_hard = False

        try:
            while True:
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    timed_out = True
                    killed_hard = terminate_process_group(
                        process, grace_s=grace_s, killpg=self._killpg
                    )
                    break
                try:
                    line = line_queue.get(timeout=remaining)
                except queue.Empty:
                    timed_out = True
                    killed_hard = terminate_process_group(
                        process, grace_s=grace_s, killpg=self._killpg
                    )
                    break
                if line is None:
                    break
                event = parser.feed(line)
                if event is not None and is_quota_hold_event(event):
                    quota_hold = True
                    killed_hard = terminate_process_group(
                        process, grace_s=grace_s, killpg=self._killpg
                    )
                    break
        except KeyboardInterrupt:
            terminate_process_group(process, grace_s=grace_s, killpg=self._killpg)
            raise
        finally:
            if not timed_out and not quota_hold and process.poll() is None:
                remaining = max(0.5, deadline - self._monotonic())
                try:
                    process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    killed_hard = terminate_process_group(
                        process, grace_s=grace_s, killpg=self._killpg
                    )
            stdout_thread.join(timeout=5.0)
            stderr_thread.join(timeout=5.0)
            with contextlib.suppress(OSError):
                process.stdout.close()
            with contextlib.suppress(OSError):
                process.stderr.close()

        stderr_text = "".join(stderr_chunks)[-_MAX_STDERR_CHARS:]
        return LaunchResult(
            stream=parser.finalize(),
            returncode=process.returncode,
            timed_out=timed_out,
            quota_hold=quota_hold,
            killed_hard=killed_hard,
            stderr=stderr_text,
        )


def _find_session_dir(temp_home: Path) -> Path | None:
    sessions_dir = temp_home / "sessions"
    if not sessions_dir.is_dir():
        return None
    candidates = [
        entry
        for entry in sessions_dir.iterdir()
        if not entry.is_symlink() and entry.is_dir() and (entry / "meta.json").is_file()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.stat().st_mtime_ns)


def read_session_account(
    temp_home: Path, *, provider: str = "claude"
) -> tuple[str | None, Path | None]:
    """Read ``selected_accounts`` from the session created inside ``temp_home``."""
    session_dir = _find_session_dir(temp_home)
    if session_dir is None:
        return None, None
    try:
        meta = json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, session_dir
    if not isinstance(meta, dict):
        return None, session_dir
    selected = meta.get("selected_accounts")
    if not isinstance(selected, dict):
        return None, session_dir
    canonical = "anthropic" if provider == "claude" else provider
    value = selected.get(canonical)
    return (value if isinstance(value, str) and value.strip() else None), session_dir


def verify_registered_oauth_account(
    account_str: str | None,
    store: AccountStore,
) -> str | None:
    """Verify ``meta.json`` names a registered subscription account in ``store``."""
    if not account_str:
        return "session meta.json did not record a registered subscription account"
    try:
        account_id = parse_account_id(account_str)
    except ValueError as exc:
        return f"invalid account recorded in session meta.json: {exc}"
    if store.registered_reference(account_id) is None and not store.contains(account_id):
        return f"session account {account_str!r} is not registered in account store"
    return None


def copy_small_outputs(
    fixture_dir: Path,
    dest_dir: Path,
    *,
    max_bytes: int = MAX_OUTPUT_COPY_BYTES,
) -> None:
    """Copy small non-symlink files from ``fixture_dir`` to ``dest_dir``."""
    copied = 0
    for root_str, dirnames, filenames in os.walk(fixture_dir, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not (Path(root_str) / d).is_symlink())
        root_path = Path(root_str)
        for name in sorted(filenames):
            if name == ".DS_Store":
                continue
            src = root_path / name
            if src.is_symlink() or not src.is_file():
                continue
            size = src.stat().st_size
            if size > max_bytes or copied + size > max_bytes:
                continue
            rel = src.relative_to(fixture_dir)
            dst = dest_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += size


def move_failed_session(session_dir: Path, dest_dir: Path) -> Path:
    """Move a failed session directory without hard-linking (all files link count 1)."""
    for item in session_dir.rglob("*"):
        if item.is_file() and not item.is_symlink() and item.stat().st_nlink != 1:
            raise RuntimeError(f"refusing to move session file with nlink != 1: {item}")
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.move(str(session_dir), str(dest_dir))
    return dest_dir


def classify_failure(
    *,
    passed: bool,
    setup_error: str | None,
    desktop_busy: bool,
    quota_hold: bool,
    timed_out: bool,
    agent_error: str | None,
    stream: ParsedHeadlessStream,
) -> str | None:
    """Classify one task outcome into the closed ``failure_class`` set."""
    if passed:
        return None
    if setup_error is not None:
        return "setup_error"
    if desktop_busy:
        return "desktop_busy"
    if quota_hold or stream.saw_quota_hold:
        return "quota_hold"
    if timed_out:
        return "timeout"
    if agent_error is not None:
        return "agent_error"
    if stream.final_message is not None and stream.final_message.lstrip().startswith("BLOCKED:"):
        return "blocked"
    if stream.recent_executor_failures:
        tail = stream.recent_executor_failures[-5:]
        counts = Counter(tail)
        # Highest count; break ties by most recent occurrence in the tail.
        last_pos = {kind: idx for idx, kind in enumerate(tail)}
        winner = max(counts, key=lambda kind: (counts[kind], last_pos[kind]))
        return winner if winner in EXECUTOR_FAILURE_KINDS else "executor_other"
    return "check_failed"


def _seed_fixture(
    task: Task,
    fixture_dir: Path,
    *,
    extra_dirs: Sequence[str] = (),
    extra_files: Mapping[str, bytes] | None = None,
) -> None:
    fixture_dir.mkdir(parents=True, exist_ok=False)
    for rel_dir in (*task.dirs, *extra_dirs):
        target_dir = (fixture_dir / rel_dir).resolve()
        if not target_dir.is_relative_to(fixture_dir.resolve()):
            raise ValueError(f"fixture dir escapes root: {rel_dir!r}")
        target_dir.mkdir(parents=True, exist_ok=True)
    merged_files = {**task.files, **(extra_files or {})}
    for rel_file, content in merged_files.items():
        target_file = (fixture_dir / rel_file).resolve()
        if not target_file.is_relative_to(fixture_dir.resolve()):
            raise ValueError(f"fixture file escapes root: {rel_file!r}")
        target_file.parent.mkdir(parents=True, exist_ok=True)
        target_file.write_bytes(content)


def _resolve_launch_target(
    spec: LaunchSpec, fixture_dir: Path, web: WebFixture | None
) -> str | Path | None:
    if spec.target is None:
        return None
    if spec.target == "$URL":
        if web is None:
            raise ValueError("launch spec requested $URL without a web fixture")
        return web.url
    if spec.target.startswith(("http://", "https://")):
        return spec.target
    if spec.target == ".":
        return fixture_dir
    return fixture_dir / spec.target


def _git_head() -> str:
    repo_root = Path(__file__).resolve().parents[2]
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "unknown"


def _format_tokens_short(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k"
    return str(count)


def _format_one_line(
    run_id: str,
    passed: int,
    total: int,
    accounts_summary: Mapping[str, dict[str, Any]],
    *,
    skipped: int = 0,
) -> str:
    evaluated = total - skipped
    head = (
        f"run {run_id}: {passed}/{evaluated} pass ({skipped} skipped)"
        if skipped
        else f"run {run_id}: {passed}/{total} pass"
    )
    parts = [head]
    for account_name, info in accounts_summary.items():
        short_name = account_name.split(":", 1)[-1]
        tokens = info["tokens"]
        in_str = _format_tokens_short(tokens["input"])
        out_str = _format_tokens_short(tokens["output"])
        before_7d = (info.get("quota_before") or {}).get("seven_day")
        after_7d = (info.get("quota_after") or {}).get("seven_day")
        if isinstance(before_7d, (int, float)) and isinstance(after_7d, (int, float)):
            delta = after_7d - before_7d
            delta_str = f"{delta:+.0f}%"
        else:
            delta_str = "n/a"
        parts.append(f"{short_name} {in_str} in / {out_str} out, 7d {delta_str}")
    return "; ".join(parts)


def _empty_token_counts() -> dict[str, int]:
    return {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}


def _add_token_counts(dest: dict[str, int], src: Mapping[str, int]) -> None:
    for key in ("input", "output", "cache_read", "cache_write"):
        dest[key] += src.get(key, 0)


def _ensure_account_entry(
    accounts: dict[str, dict[str, Any]],
    acct_key: str,
    account_quota_before: Mapping[str, dict[str, float | None] | None],
    account_quota_after: Mapping[str, dict[str, float | None] | None],
) -> dict[str, Any]:
    return accounts.setdefault(
        acct_key,
        {
            "tasks": 0,
            "tokens": _empty_token_counts(),
            "quota_before": account_quota_before.get(acct_key),
            "quota_after": account_quota_after.get(acct_key),
        },
    )


def build_summary(
    *,
    run_id: str,
    status: str,
    records: Sequence[dict[str, Any]],
    account_quota_before: Mapping[str, dict[str, float | None] | None],
    account_quota_after: Mapping[str, dict[str, float | None] | None],
    extra_account_tokens: Mapping[str, Mapping[str, int]] | None = None,
    calendar_setup: CalendarSetupResult | None = None,
    calendar_teardown: CalendarTeardownResult | None = None,
) -> dict[str, Any]:
    """Aggregate run records into ``summary.json`` payload and lane one-liner."""
    total = len(records)
    passed = sum(1 for row in records if row["passed"])
    skipped = sum(1 for row in records if row.get("status") == "skipped")
    evaluated = total - skipped
    by_category: dict[str, dict[str, int]] = defaultdict(
        lambda: {"passed": 0, "skipped": 0, "total": 0}
    )
    failure_classes: Counter[str] = Counter()
    accounts: dict[str, dict[str, Any]] = {}

    for row in records:
        is_skipped = row.get("status") == "skipped"
        cat = by_category[row["category"]]
        cat["total"] += 1
        if row["passed"]:
            cat["passed"] += 1
        if is_skipped:
            cat["skipped"] += 1
        if row["failure_class"] is not None:
            failure_classes[row["failure_class"]] += 1
        acct = row["account"]
        if not acct and is_skipped:
            continue
        acct_key = acct or "unknown"
        entry = _ensure_account_entry(accounts, acct_key, account_quota_before, account_quota_after)
        entry["tasks"] += 1
        _add_token_counts(entry["tokens"], row["tokens"])

    for acct_key, tokens in (extra_account_tokens or {}).items():
        entry = _ensure_account_entry(accounts, acct_key, account_quota_before, account_quota_after)
        _add_token_counts(entry["tokens"], tokens)

    one_line = _format_one_line(run_id, passed, total, accounts, skipped=skipped)
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "run_id": run_id,
        "status": status,
        "passed": passed,
        "skipped": skipped,
        "total": total,
        "pass_rate": round(passed / evaluated, 4) if evaluated else 0.0,
        "by_category": dict(sorted(by_category.items())),
        "failure_classes": dict(sorted(failure_classes.items())),
        "accounts": accounts,
        "one_line": one_line,
    }
    if calendar_setup is not None:
        payload["calendar_lifecycle"] = {
            "setup": calendar_setup.to_summary_dict(),
            "teardown": calendar_teardown.to_summary_dict() if calendar_teardown is not None else None,
        }
    return payload


def _default_refresh_usage(store: AccountStore) -> None:
    with contextlib.suppress(Exception):
        asyncio.run(AccountUsage(store).refresh_stale(background=True))


@dataclass(frozen=True, slots=True)
class SuiteConfig:
    """Configuration for one suite run."""

    tasks: tuple[Task, ...] = TASKS
    model: str = DEFAULT_MODEL
    accounts: tuple[AccountId, ...] = ()
    max_week_pct: float = DEFAULT_MAX_WEEK_PCT
    max_turns: int = DEFAULT_MAX_TURNS
    task_timeout_s: float = DEFAULT_TASK_TIMEOUT_S
    busy_wait_s: float = DEFAULT_BUSY_WAIT_S
    kill_grace_s: float = DEFAULT_KILL_GRACE_S
    trials: int = 1
    fixture_root: Path | None = None
    runs_root: Path | None = None
    account_home: Path | None = None
    run_id: str | None = None
    executor: str = "macos"
    zeta_bin: Path | None = None


def _empty_stream() -> ParsedHeadlessStream:
    return HeadlessStreamParser().finalize()


def zeta_supports_account_flag(
    zeta_bin: Path,
    *,
    run_cmd: Callable[[list[str], float], subprocess.CompletedProcess[str]] | None = None,
) -> bool:
    """Return True when ``zeta --help`` advertises a top-level ``--account`` option."""
    runner = run_cmd or (
        lambda argv, timeout: subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    )
    try:
        proc = runner([str(zeta_bin), "--help"], 10.0)
    except (OSError, subprocess.TimeoutExpired):
        return False
    if proc.returncode != 0:
        return False
    return _TOP_LEVEL_ACCOUNT_FLAG_RE.search(proc.stdout) is not None


def build_task_command(
    *,
    zeta_bin: Path,
    model: str,
    account: AccountId | None,
    pass_account_flag: bool,
    max_turns: int,
    eval_rules_path: Path,
    prompt: str,
) -> list[str]:
    """Build the ``zeta -p --format json`` invocation for one task."""
    command = [
        str(zeta_bin),
        "--provider",
        "claude",
        "--model",
        model,
    ]
    if pass_account_flag and account is not None:
        command.extend(["--account", str(account)])
    command.extend(
        [
            "--yolo",
            "--no-auto-memory",
            "--tools",
            "computer,computer_target",
            "--require-tools",
            "--max-turns",
            str(max_turns),
            "--append-system-prompt",
            f"@{eval_rules_path}",
            "--format",
            "json",
            "--print",
            prompt,
        ]
    )
    return command


def run_suite(
    config: SuiteConfig,
    *,
    desktop: DesktopController | None = None,
    launcher: TaskLauncher | None = None,
    refresh_usage: Callable[[AccountStore], None] = _default_refresh_usage,
    parent_env: Mapping[str, str] | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    monotonic: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Run all configured tasks sequentially, recording JSONL rows and ``summary.json``."""
    for task in config.tasks:
        for app_id in task.apps:
            check_bundle_id_allowed(app_id)
        for launch in task.launches:
            check_bundle_id_allowed(launch.bundle_id)

    fixture_root = (config.fixture_root or default_fixture_root()).expanduser()
    runs_root = (config.runs_root or default_runs_root()).expanduser()
    account_home = (config.account_home or default_account_home()).expanduser().resolve()
    zeta_bin = config.zeta_bin or default_zeta_bin()
    if config.accounts and launcher is None and not zeta_supports_account_flag(zeta_bin):
        raise ValueError(
            "--accounts requires top-level `--account` support in the installed zeta CLI "
            "(omit --accounts to use the account store default)"
        )
    desktop_ctrl = desktop or DesktopController(zeta_bin=zeta_bin)
    task_launcher = launcher or SubprocessLauncher()
    base_env = os.environ if parent_env is None else parent_env

    run_id = config.run_id or (
        f"{clock().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
    )
    run_dir = runs_root / run_id
    run_fixture_root = fixture_root / run_id
    results_path = run_dir / "results.jsonl"
    eval_rules_path = run_dir / "eval-rules.md"
    zeta_head = _git_head()

    store = AccountStore(account_home)
    rotator = AccountRotator(
        store,
        config.accounts or None,
        max_week_pct=config.max_week_pct,
        clock=clock,
    )

    records: list[dict[str, Any]] = []
    account_quota_before: dict[str, dict[str, float | None] | None] = {}
    account_quota_after: dict[str, dict[str, float | None] | None] = {}
    extra_account_tokens: dict[str, dict[str, int]] = {}
    accounts_seen: dict[str, AccountId] = {}
    status = "completed"
    calendar_setup: CalendarSetupResult | None = None
    calendar_teardown: CalendarTeardownResult | None = None

    def _next_eligible_account() -> tuple[AccountId | None, bool, UsageState | None, bool]:
        """Return ``(account, pass_flag, usage_before, quota_exhausted)``."""
        acct, pass_flag, usage = rotator.next_account()
        if acct is None and (config.accounts or rotator.has_held_accounts):
            return None, pass_flag, None, True
        if acct is None and not config.accounts:
            try:
                default_acct = store.resolve_account("claude")
            except Exception:  # noqa: BLE001
                default_acct = None
            if default_acct is not None:
                return None, pass_flag, None, True
        return acct, pass_flag, usage, False

    def _calendar_session_runner(
        slug: str,
        prompt_template: str,
        verify_fn: Callable[[Path, str | None], str | None] | None,
    ) -> CalendarSessionOutcome:
        acct, pass_flag, usage_before, quota_exhausted = _next_eligible_account()
        if quota_exhausted:
            return CalendarSessionOutcome(
                ok=False,
                error="no eligible account available (quota_guard)",
                final_message=None,
                session_ran=False,
            )
        outcome = _run_calendar_session(
            slug=slug,
            prompt_template=prompt_template,
            verify_fn=verify_fn,
            run_dir=run_dir,
            run_fixture_root=run_fixture_root,
            eval_rules_path=eval_rules_path,
            config=config,
            zeta_bin=zeta_bin,
            account_home=account_home,
            store=store,
            account=acct,
            pass_account_flag=pass_flag,
            desktop=desktop_ctrl,
            launcher=task_launcher,
            parent_env=base_env,
        )
        acct_key = outcome.account
        if acct_key:
            if acct_key not in account_quota_before:
                account_quota_before[acct_key] = extract_quota(usage_before)
            if outcome.tokens:
                bucket = extra_account_tokens.setdefault(acct_key, _empty_token_counts())
                _add_token_counts(bucket, outcome.tokens)
            with contextlib.suppress(ValueError):
                acct_id = parse_account_id(acct_key)
                accounts_seen[acct_key] = acct_id
                account_quota_after[acct_key] = extract_quota(
                    read_usage(store, acct_id, now=clock())
                )
        if outcome.quota_hold:
            if acct is not None:
                rotator.mark_held(acct)
            elif acct_key:
                with contextlib.suppress(ValueError):
                    rotator.mark_held(parse_account_id(acct_key))
        return outcome

    with desktop_lock(runs_root / "eval.lock"):
        initial_preflight = desktop_ctrl.preflight(busy_wait_s=config.busy_wait_s)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_fixture_root.mkdir(parents=True, exist_ok=True)
        eval_rules_path.write_text(EVAL_RULES_TEXT, encoding="utf-8")
        atomic_json(
            run_dir / "run.json",
            {
                "schema": SCHEMA,
                "run_id": run_id,
                "started_at": clock().isoformat(),
                "model": config.model,
                "accounts": [str(a) for a in config.accounts],
                "max_week_pct": config.max_week_pct,
                "max_turns": config.max_turns,
                "task_timeout_s": config.task_timeout_s,
                "busy_wait_s": config.busy_wait_s,
                "trials": config.trials,
                "tasks": [task.id for task in config.tasks],
                "executor": config.executor,
                "zeta_bin": str(zeta_bin),
                "zeta_file": str(Path(zeta.__file__).resolve()),
                "zeta_head": zeta_head,
                "macos_version": platform.mac_ver()[0] or platform.platform(),
                "helper_status": initial_preflight.status,
            },
        )

        try:
            for trial in range(1, config.trials + 1):
                for task in config.tasks:
                    if task.requires_calendar:
                        if calendar_setup is None:
                            check_bundle_id_allowed(CALENDAR_BUNDLE_ID)
                            calendar_setup = run_calendar_setup(_calendar_session_runner)
                        if not calendar_setup.ok:
                            skip_record = _skipped_task_record(
                                task=task,
                                trial=trial,
                                run_id=run_id,
                                config=config,
                                zeta_head=zeta_head,
                                reason=calendar_setup.reason or "calendar setup failed",
                                clock=clock,
                            )
                            append_jsonl(results_path, skip_record)
                            records.append(skip_record)
                            continue

                    account, pass_flag, usage_before, quota_exhausted = _next_eligible_account()
                    if quota_exhausted:
                        status = "quota_guard"
                        break

                    record = _run_one_task(
                        task=task,
                        trial=trial,
                        run_id=run_id,
                        run_dir=run_dir,
                        run_fixture_root=run_fixture_root,
                        eval_rules_path=eval_rules_path,
                        config=config,
                        zeta_bin=zeta_bin,
                        zeta_head=zeta_head,
                        account_home=account_home,
                        store=store,
                        account=account,
                        pass_account_flag=pass_flag,
                        usage_before=usage_before,
                        desktop=desktop_ctrl,
                        launcher=task_launcher,
                        parent_env=base_env,
                        clock=clock,
                        monotonic=monotonic,
                    )
                    append_jsonl(results_path, record)
                    records.append(record)

                    acct_key = record["account"]
                    if acct_key:
                        if acct_key not in account_quota_before:
                            account_quota_before[acct_key] = record["quota_before"]
                        account_quota_after[acct_key] = record["quota_after_cached"]
                        with contextlib.suppress(ValueError):
                            accounts_seen[acct_key] = parse_account_id(acct_key)

                    if record["failure_class"] == "quota_hold":
                        if account is not None:
                            rotator.mark_held(account)
                        elif acct_key:
                            with contextlib.suppress(ValueError):
                                rotator.mark_held(parse_account_id(acct_key))
                if status != "completed":
                    break
        except KeyboardInterrupt:
            status = "interrupted"
            raise
        finally:
            if calendar_setup is not None and calendar_setup.needs_teardown and status != "interrupted":
                try:
                    calendar_teardown = run_calendar_teardown(_calendar_session_runner)
                except Exception as exc:  # noqa: BLE001
                    calendar_teardown = CalendarTeardownResult(ok=False, reason=str(exc))
            if accounts_seen:
                refresh_usage(store)
                now = clock()
                for acct_key, acct_id in accounts_seen.items():
                    refreshed = extract_quota(read_usage(store, acct_id, now=now))
                    if refreshed is not None:
                        account_quota_after[acct_key] = refreshed
            summary = build_summary(
                run_id=run_id,
                status=status,
                records=records,
                account_quota_before=account_quota_before,
                account_quota_after=account_quota_after,
                extra_account_tokens=extra_account_tokens,
                calendar_setup=calendar_setup,
                calendar_teardown=calendar_teardown,
            )
            atomic_json(run_dir / "summary.json", summary)
            if run_fixture_root.exists():
                with contextlib.suppress(OSError, ValueError):
                    safe_rmtree(run_fixture_root, root=fixture_root)

    return summary


def _skipped_task_record(
    *,
    task: Task,
    trial: int,
    run_id: str,
    config: SuiteConfig,
    zeta_head: str,
    reason: str,
    clock: Callable[[], datetime],
) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "run_id": run_id,
        "task": task.id,
        "category": task.category,
        "trial": trial,
        "model": config.model,
        "account": None,
        "zeta_head": zeta_head,
        "status": "skipped",
        "passed": False,
        "skip_reason": reason,
        "check": reason,
        "failure_class": None,
        "killed_hard": False,
        "executor_failures": {},
        "steps": {"turns": 0, "computer": 0, "computer_target": 0, "screenshots": 0},
        "tokens": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0},
        "duration_s": 0.0,
        "started_at": clock().isoformat(),
        "quota_before": None,
        "quota_after_cached": None,
        "transcript": None,
    }


def _session_error(
    launch_result: LaunchResult,
    stream: ParsedHeadlessStream,
    session_account: str | None,
    store: AccountStore,
    *,
    timeout_message: str,
) -> tuple[str | None, str | None]:
    """Return ``(kind, message)`` for a failed session launch, or ``(None, None)``."""
    if launch_result.quota_hold or stream.saw_quota_hold:
        return "quota_hold", "provider rate limit hold"
    if launch_result.timed_out:
        return "timeout", timeout_message
    if stream.parse_error is not None:
        return "agent_error", stream.parse_error
    if stream.error_event is not None:
        return (
            "agent_error",
            str(
                stream.error_event.get("message")
                or stream.error_event.get("code")
                or "agent error"
            ),
        )
    if launch_result.returncode not in (None, 0):
        return "agent_error", f"agent exited {launch_result.returncode}"
    if not stream.has_message:
        return "agent_error", "agent produced no final message"
    oauth_error = verify_registered_oauth_account(session_account, store)
    if oauth_error is not None:
        return "setup_error", oauth_error
    return None, None


def _keep_failed(
    run_dir: Path,
    slug: str,
    session_dir: Path | None,
    stderr: str,
) -> str | None:
    """Preserve a failed session's transcript (nlink 1) and stderr tail."""
    failed_dir = run_dir / "failed" / slug
    transcript_path: str | None = None
    if session_dir is not None and session_dir.exists():
        moved = move_failed_session(session_dir, failed_dir)
        transcript_path = str(moved)
    if stderr:
        failed_dir.mkdir(parents=True, exist_ok=True)
        (failed_dir / "stderr.txt").write_text(
            stderr[-_STDERR_TAIL_CHARS:],
            encoding="utf-8",
        )
    return transcript_path


def _run_calendar_session(
    *,
    slug: str,
    prompt_template: str,
    verify_fn: Callable[[Path, str | None], str | None] | None,
    run_dir: Path,
    run_fixture_root: Path,
    eval_rules_path: Path,
    config: SuiteConfig,
    zeta_bin: Path,
    account_home: Path,
    store: AccountStore,
    account: AccountId | None,
    pass_account_flag: bool,
    desktop: DesktopController,
    launcher: TaskLauncher,
    parent_env: Mapping[str, str],
) -> CalendarSessionOutcome:
    """Run a short scripted Calendar UI setup/teardown session through the shared launcher."""
    fixture_dir = run_fixture_root / slug
    temp_home = run_dir / f"_home_{slug}"
    recorded_account = str(account) if account is not None else None
    apps_started = False
    session_ran = False
    try:
        desktop.preflight(busy_wait_s=config.busy_wait_s)
        fixture_dir.mkdir(parents=True, exist_ok=False)
        desktop.quit_apps((CALENDAR_BUNDLE_ID,))
        apps_started = True
        desktop.launch_app(CALENDAR_BUNDLE_ID, None)
        write_temp_settings(temp_home, model=config.model, executor=config.executor)
        child_env = build_child_env(parent_env, zeta_home=temp_home, account_home=account_home)
        prompt = prompt_template.format(fixture_dir=str(fixture_dir))
        command = build_task_command(
            zeta_bin=zeta_bin,
            model=config.model,
            account=account,
            pass_account_flag=pass_account_flag,
            max_turns=min(config.max_turns, CALENDAR_LIFECYCLE_MAX_TURNS),
            eval_rules_path=eval_rules_path,
            prompt=prompt,
        )
        session_ran = True
        launch_result = launcher(
            command=command,
            cwd=fixture_dir,
            env=child_env,
            timeout_s=min(config.task_timeout_s, CALENDAR_LIFECYCLE_TIMEOUT_S),
            grace_s=config.kill_grace_s,
        )
        stream = launch_result.stream
        quota_hold = launch_result.quota_hold or stream.saw_quota_hold
        session_account, session_dir = read_session_account(temp_home)
        if session_account is not None:
            recorded_account = session_account

        _, error = _session_error(
            launch_result,
            stream,
            session_account,
            store,
            timeout_message="calendar lifecycle session timed out",
        )
        verify_err = verify_fn(fixture_dir, stream.final_message) if error is None and verify_fn is not None else None
        if error is not None or verify_err is not None:
            _keep_failed(run_dir, slug, session_dir, launch_result.stderr)

        return CalendarSessionOutcome(
            ok=error is None,
            error=error,
            final_message=stream.final_message,
            session_ran=True,
            quota_hold=quota_hold,
            account=recorded_account,
            tokens=stream.tokens,
        )
    except Exception as exc:  # noqa: BLE001
        return CalendarSessionOutcome(
            ok=False,
            error=str(exc),
            final_message=None,
            session_ran=session_ran,
            account=recorded_account,
        )
    finally:
        if apps_started:
            with contextlib.suppress(Exception):
                desktop.quit_apps((CALENDAR_BUNDLE_ID,))
        if fixture_dir.exists():
            with contextlib.suppress(OSError, ValueError):
                safe_rmtree(fixture_dir, root=run_fixture_root)
        if temp_home.exists():
            with contextlib.suppress(OSError, ValueError):
                safe_rmtree(temp_home, root=run_dir)


def _run_one_task(
    *,
    task: Task,
    trial: int,
    run_id: str,
    run_dir: Path,
    run_fixture_root: Path,
    eval_rules_path: Path,
    config: SuiteConfig,
    zeta_bin: Path,
    zeta_head: str,
    account_home: Path,
    store: AccountStore,
    account: AccountId | None,
    pass_account_flag: bool,
    usage_before: UsageState | None,
    desktop: DesktopController,
    launcher: TaskLauncher,
    parent_env: Mapping[str, str],
    clock: Callable[[], datetime],
    monotonic: Callable[[], float],
) -> dict[str, Any]:
    started_at = clock()
    started_mono = monotonic()
    slug = task.id if config.trials == 1 else f"{task.id}-t{trial}"
    fixture_dir = run_fixture_root / slug
    temp_home = run_dir / f"_home_{slug}"
    quota_before = extract_quota(usage_before)

    stream = _empty_stream()
    setup_error: str | None = None
    desktop_busy = False
    quota_hold = False
    timed_out = False
    killed_hard = False
    agent_error: str | None = None
    check_reason: str | None = None
    recorded_account = str(account) if account is not None else None
    transcript_path: str | None = None
    apps_started = False

    with ExitStack() as stack:
        try:
            try:
                desktop.preflight(busy_wait_s=config.busy_wait_s)
            except DesktopBusyError as exc:
                desktop_busy = True
                check_reason = str(exc)
            except PreflightError as exc:
                setup_error = str(exc)
                check_reason = setup_error

            prepared = PreparedTaskFixtures()
            if not desktop_busy and setup_error is None:
                try:
                    if task.prepare is not None:
                        prepared = task.prepare(started_at)
                    _seed_fixture(
                        task,
                        fixture_dir,
                        extra_dirs=prepared.dirs,
                        extra_files=prepared.files,
                    )
                    web: WebFixture | None = None
                    merged_web_pages = {**task.web_pages, **prepared.web_pages}
                    if merged_web_pages:
                        web = stack.enter_context(serve_web_fixture(merged_web_pages))
                    desktop.quit_apps(task.apps)
                    apps_started = True
                    for spec in task.launches:
                        target = _resolve_launch_target(spec, fixture_dir, web)
                        desktop.launch_app(spec.bundle_id, target)
                    write_temp_settings(
                        temp_home, model=config.model, executor=config.executor
                    )
                    child_env = build_child_env(
                        parent_env, zeta_home=temp_home, account_home=account_home
                    )
                    prompt = task.render_prompt(
                        fixture_dir,
                        url=web.url if web is not None else None,
                        prompt_vars=prepared.prompt_vars,
                    )
                    command = build_task_command(
                        zeta_bin=zeta_bin,
                        model=config.model,
                        account=account,
                        pass_account_flag=pass_account_flag,
                        max_turns=config.max_turns,
                        eval_rules_path=eval_rules_path,
                        prompt=prompt,
                    )
                except Exception as exc:  # noqa: BLE001
                    setup_error = str(exc)
                    check_reason = setup_error

            if not desktop_busy and setup_error is None:
                launch_result = launcher(
                    command=command,
                    cwd=fixture_dir,
                    env=child_env,
                    timeout_s=config.task_timeout_s,
                    grace_s=config.kill_grace_s,
                )
                stream = launch_result.stream
                timed_out = launch_result.timed_out
                quota_hold = launch_result.quota_hold or stream.saw_quota_hold
                killed_hard = launch_result.killed_hard

                session_account, session_dir = read_session_account(temp_home)
                if session_account is not None:
                    recorded_account = session_account

                err_kind, err_msg = _session_error(
                    launch_result,
                    stream,
                    session_account,
                    store,
                    timeout_message=f"task timed out after {config.task_timeout_s:.0f}s",
                )
                if err_kind == "agent_error":
                    agent_error = err_msg
                    check_reason = err_msg
                elif err_kind == "setup_error":
                    setup_error = err_msg
                    check_reason = err_msg
                elif err_msg is not None:
                    check_reason = err_msg
                else:
                    if task.require_target_app is not None:
                        target_err = check_required_target_app(task.require_target_app, stream)
                        if target_err is not None:
                            check_reason = target_err
                    if check_reason is None:
                        check_reason = task.check(
                            TaskContext(
                                fixture_dir=fixture_dir,
                                web=web,
                                stream=stream,
                                state=prepared.state,
                            )
                        )

                passed = (
                    setup_error is None
                    and not desktop_busy
                    and not quota_hold
                    and not timed_out
                    and agent_error is None
                    and check_reason is None
                )
                if not passed:
                    transcript_path = _keep_failed(
                        run_dir, slug, session_dir, launch_result.stderr
                    )
            else:
                passed = False
        finally:
            if apps_started:
                with contextlib.suppress(Exception):
                    desktop.quit_apps(task.apps)
            if fixture_dir.exists():
                with contextlib.suppress(OSError):
                    copy_small_outputs(fixture_dir, run_dir / "outputs" / slug)
                with contextlib.suppress(OSError, ValueError):
                    safe_rmtree(fixture_dir, root=run_fixture_root)
            if temp_home.exists():
                with contextlib.suppress(OSError, ValueError):
                    safe_rmtree(temp_home, root=run_dir)

    quota_after_cached: dict[str, float | None] | None = None
    if recorded_account:
        with contextlib.suppress(ValueError):
            acct_id = parse_account_id(recorded_account)
            quota_after_cached = extract_quota(read_usage(store, acct_id, now=clock()))

    failure_class = classify_failure(
        passed=passed,
        setup_error=setup_error,
        desktop_busy=desktop_busy,
        quota_hold=quota_hold,
        timed_out=timed_out,
        agent_error=agent_error,
        stream=stream,
    )
    duration_s = max(0.0, monotonic() - started_mono)

    return {
        "schema": SCHEMA,
        "run_id": run_id,
        "task": task.id,
        "category": task.category,
        "trial": trial,
        "model": config.model,
        "account": recorded_account,
        "zeta_head": zeta_head,
        "status": "passed" if passed else "failed",
        "passed": passed,
        "skip_reason": None,
        "check": "ok" if passed else (check_reason or failure_class or "failed"),
        "failure_class": failure_class,
        "killed_hard": killed_hard,
        "executor_failures": dict(sorted(stream.executor_failures.items())),
        "steps": {
            "turns": stream.turns,
            "computer": stream.computer_calls,
            "computer_target": stream.computer_target_calls,
            "screenshots": stream.screenshots,
        },
        "tokens": stream.tokens,
        "duration_s": round(duration_s, 2),
        "started_at": started_at.isoformat(),
        "quota_before": quota_before,
        "quota_after_cached": quota_after_cached,
        "transcript": transcript_path,
    }


__all__ = [
    "DEFAULT_BUSY_WAIT_S",
    "DEFAULT_KILL_GRACE_S",
    "DEFAULT_MAX_TURNS",
    "DEFAULT_MAX_WEEK_PCT",
    "DEFAULT_MODEL",
    "DEFAULT_TASK_TIMEOUT_S",
    "EVAL_RULES_TEXT",
    "EXECUTOR_FAILURE_KINDS",
    "SCHEMA",
    "AccountRotator",
    "LaunchResult",
    "SubprocessLauncher",
    "SuiteConfig",
    "TaskLauncher",
    "append_jsonl",
    "assert_child_env_safe",
    "atomic_json",
    "build_child_env",
    "build_summary",
    "build_task_command",
    "classify_failure",
    "copy_small_outputs",
    "default_account_home",
    "default_fixture_root",
    "default_runs_root",
    "default_zeta_bin",
    "extract_quota",
    "move_failed_session",
    "parse_account_id",
    "quota_guard_reason",
    "read_session_account",
    "run_suite",
    "safe_rmtree",
    "select_tasks",
    "terminate_process_group",
    "verify_registered_oauth_account",
    "write_temp_settings",
    "zeta_supports_account_flag",
]
