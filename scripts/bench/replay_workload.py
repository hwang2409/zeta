"""Production adapters for the one-copy telemetry-v1 replay."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from replay_attestation import validate_replay_home
from replay_primitives import (
    GUARD_SOURCE,
    ScriptedResponse,
    StubOllama,
    is_credential_name,
    load1,
    pin_stub_provider,
    publish_json_exclusive,
    stop_process_group,
)
from replay_receipts import (
    FIELDS,
    FRAMES,
    SAMPLE_COUNTS,
    SCALE,
    STUB,
    VERSION,
    WORKLOAD,
    digest,
    endpoint,
    hex_id,
    require,
    validate_evidence,
    validate_header,
)

BUDGET = 8192
PROMPT = " › ".encode()
READY = "bench ready"
TURNS = tuple(f"bench turn {index:02d}" for index in range(10))
STREAM = "bench stream"
EXIT_SIGNALS = (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)


class Interrupted(Exception):
    """A catchable interruption; never serialize arbitrary exception text."""


@contextlib.contextmanager
def terminal_signals() -> Iterator[list[int]]:
    caught: list[int] = []

    def interrupt(sig: int, _frame: object) -> None:
        if not caught:
            caught.append(sig)
            raise Interrupted

    with contextlib.ExitStack() as stack:
        for sig in EXIT_SIGNALS:
            stack.callback(signal.signal, sig, signal.signal(sig, interrupt))
        yield caught


def _scale(store: Any, metadata: Any) -> dict:
    return dict(zip(SCALE, (
        store.path.stat().st_size, len(store.resident_refs()), store.active_branch_head_sequence(),
        store.compaction_marker_count(), metadata.compaction_budget,
    ), strict=True))


def eviction_messages() -> Iterator[tuple[str, str]]:
    filler = "word " * 400
    for index in range(20):
        for role in ("user", "assistant"):
            yield role, f"slice8 eviction {role} {index:02d}: {filler}"


def _settings(home: Path, state: str) -> dict:
    from zeta.config import home_settings
    from zeta.config.settings import load_settings

    before = home_settings.get(home)
    home_settings.update(home, before["revision"], [{"key": "telemetry.enabled", "value": state == "on"}])
    home_readback = home_settings.get(home)["settings"]["telemetry"]
    effective = home_settings.telemetry_projection(load_settings(home=home, project_dir=home / ".zeta").settings)
    require(home_readback == effective == endpoint(state), "wrong telemetry readback")
    return {"home": home_readback, "production": effective}


def _normalized_message(message: Any) -> dict:
    value = {"role": message.role.value, "content": [
        {k: v for k, v in block.to_dict().items() if k not in ("path", "size")}
        for block in message.content
    ]}
    if (result := message.tool_result) is not None:
        raw = result.to_dict()
        value["tool_result"] = {k: raw[k] for k in ("tool_call_id", "content", "content_blocks", "structured_content") if k in raw}
    return value


def _evict(home: Path, sid: str) -> tuple[dict, dict]:
    from zeta.core.context import ContextAssembler
    from zeta.core.session import SessionManager
    from zeta.protocol.types import (
        Message,
        MessageOrigin,
        MessageRole,
        TextContent,
        user_message_for_turn,
    )

    manager = SessionManager(home)
    opened = manager.open(sid)
    with opened.store as store:
        start = _scale(store, opened.metadata)
        manager.record_budget(opened.metadata, budget=BUDGET, pinned=True, touch=False)
        persisted = manager.read_metadata(sid)
        require(persisted.compaction_budget == BUDGET and persisted.budget_pinned, "missing pinned budget")
        for role, text in eviction_messages():
            message = (
                user_message_for_turn(text, origin=MessageOrigin.USER)
                if role == "user"
                else Message(MessageRole.ASSISTANT, [TextContent(text)])
            )
            store.append_message(message)
        before = _scale(store, persisted)
        assembler = ContextAssembler(
            store, token_budget=BUDGET, retained_tail=persisted.retained_tail, system_prompt=persisted.system_prompt,
        )

        async def compact():
            store.bind_owner_thread()
            return await assembler.assemble_context(force=True, bypass_eviction_hysteresis=True)

        context = asyncio.run(compact())
        marker = store.latest_compaction_marker()
        after = _scale(store, persisted)
        require(marker is not None and after["markers"] > before["markers"], "no forced eviction marker")
        inputs = {
            "messages": [_normalized_message(msg) for msg in context.messages],
            "tokens": context.token_count,
            "fact_floor": marker.data.get("fact_floor"),
            "view": marker.data["view"],
            "delta": {key: after[key] - before[key] for key in SCALE if key != "budget"},
        }
        hashes = {key: digest(value) for key, value in inputs.items()}
    return {"start": start, "end": after, "pinned_budget": BUDGET}, {"inputs": hashes, "input_digest": digest(hashes), "digest": digest(inputs)}


def _end_scale(home: Path, sid: str) -> dict:
    from zeta.core.session import SessionManager

    opened = SessionManager(home).open(sid, _read_only=True)
    with opened.store as store:
        return _scale(store, opened.metadata)


class LocalRuntime:
    """Guard and child process ownership inside the already-attested copy."""

    tui_launcher = "from replay_receiver import launch_tui; launch_tui()"
    load1 = staticmethod(load1)
    stop = staticmethod(stop_process_group)

    def __init__(self, home: Path, worktree: Path, stub: StubOllama) -> None:
        self.site = home / ".bench-runtime"
        self.site.mkdir(mode=0o700)
        self.tree_src = worktree / "src"
        self.stub = stub
        self.guard_log = self.site / "denied"
        child_site = GUARD_SOURCE + "\nfrom replay_receiver import install_child_report\ninstall_child_report()\n"
        (self.site / "sitecustomize.py").write_text(child_site)

    def env(self, home: Path, **extra: str) -> dict:
        env = {
            key: val for key, val in os.environ.items()
            if not is_credential_name(key)
            and not key.startswith(("OTEL_", "PYTHON", "XDG_", "TMUX"))
            and not key.lower().endswith("_proxy")
        }
        env.update(extra)
        env.update(
            HOME=str(home), ZETA_HOME=str(home), ZETA_ACCOUNT_HOME=str(home),
            CODEX_HOME=str(home / "no-codex"), CLAUDE_CONFIG_DIR=str(home / "no-claude"),
            PYTHONPATH=os.pathsep.join(map(str, (self.site, self.tree_src, Path(__file__).parent.resolve()))),
            ZETA_OLLAMA_BASE_URL=self.stub.url, ZETA_BENCH_GUARD_LOG=str(self.guard_log),
            ZETA_BENCH_REPORT_DIR=str(self.site), NO_PROXY="*",
            TMPDIR=str(self.site), PYTHONNOUSERSITE="1",
        )
        return env

    @staticmethod
    def spawn(argv: list[str], **kwargs: Any) -> subprocess.Popen:
        return subprocess.Popen(argv, start_new_session=True, **kwargs)


def _wait_tui(tui: Any, predicate: Any, timeout: float = 60) -> None:
    # A stub notification need not paint the PTY. Do not wait a whole deadline
    # on the PTY selector after the server already recorded the milestone.
    deadline = time.monotonic() + timeout
    while not predicate():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        require(tui.read(min(0.025, remaining)) >= 0, "early TUI exit")


def drive_tui(tui: Any, stub: Any) -> dict:
    samples: dict[str, list] = {key: [] for key in SAMPLE_COUNTS}
    _wait_tui(tui, lambda: PROMPT in tui.output, timeout=120)
    for index, text in enumerate((READY, *TURNS, STREAM)):
        os.write(tui.master, text.encode())
        require(tui.quiet(0.1, timeout=10) is not None, "composer not ready")
        sent = time.perf_counter_ns()
        os.write(tui.master, b"\r")
        _wait_tui(tui, lambda index=index: len(stub.requests) > index)
        load = load1()
        if 1 <= index <= len(TURNS):
            samples["provider_send"].append([(stub.requests[index] - sent) / 1e6, load])
        if text == STREAM:
            require(len(stub.completions) == index, "stream ended before probes")
            keys = tui.keys(30, gap=0.1, raw=True)["raw"]
            for key in ("first_byte", "render"):
                samples[f"key_{key}"].extend([item[f"{key}_ms"], item["load"]] for item in keys)
        _wait_tui(tui, lambda index=index: len(stub.completions) > index)
        if index:
            samples["turn"].append([(stub.completions[index] - sent) / 1e6, load])
        require(tui.quiet(0.15, timeout=15) is not None, "turn did not settle")
    # Ctrl-U clears the probe characters, Ctrl-D closes the real TUI and drains its exporter.
    tui.clear_composer()
    os.write(tui.master, b"\x04")
    deadline = time.monotonic() + 30
    while tui.exit_code is None:
        if time.monotonic() >= deadline:
            raise TimeoutError
        tui.read(0.1)
    require(tui.exit_code == 0, "nonzero TUI exit")
    return samples


def watchdog(path: Path, offset: int, sid: str) -> dict:
    if not path.exists() and offset == 0:
        return {"count": 0, "max_ms": 0}
    durations = []
    with path.open("rb") as handle:
        require(os.fstat(handle.fileno()).st_size >= offset, "watchdog log truncated")
        handle.seek(offset)
        for line in handle:
            record = json.loads(line)
            if record.get("session_id") == sid and record["duration_ms"] >= 250:
                durations.append(record["duration_ms"])
    return {"count": len(durations), "max_ms": max(durations, default=0)}


def _transport(stub: StubOllama) -> dict:
    return {"requests": len(stub.requests), "terminals": len(stub.completions), "frames": stub.response_frames,
            "unexpected": stub.unexpected_requests}


def _run_production(attestation: Any, row: dict, tui_type: Any) -> None:
    from replay_receiver import Receiver, empty_evidence

    home, sid = attestation.home, attestation.session_id
    stall_file = home / "logs/tui-stalls.jsonl"
    offset = stall_file.stat().st_size if stall_file.exists() else 0
    row["reason"] = "settings"
    row["settings"] = _settings(home, row["state"])
    row["reason"] = "eviction"
    pin_stub_provider(attestation.session_dir)
    row["scale"], row["parity"] = _evict(home, sid)
    # Install the guard in the parent as well. It is active only in this command.
    with contextlib.ExitStack() as stack:
        script = [
            ScriptedResponse(n, 0.025 if n > 1 else 0, prompt=prompt)
            for n, prompt in zip(FRAMES, (READY, *TURNS, STREAM), strict=True)
        ]
        stub = StubOllama(scripted_responses=script)
        stack.callback(stub.close)
        runtime = LocalRuntime(home, attestation.worktree, stub)
        old = os.environ.get("ZETA_BENCH_GUARD_LOG")
        stack.callback(_restore_guard, old)
        os.environ["ZETA_BENCH_GUARD_LOG"] = str(runtime.guard_log)
        exec(GUARD_SOURCE, {})  # noqa: S102 - fixed local guard source
        row["reason"] = "receiver"
        receiver = stack.enter_context(Receiver(home, runtime, sid)) if row["state"] == "on" else None
        row["reason"] = "transport"
        tui = tui_type(runtime, home, sid, home)
        try:
            row["samples"] = drive_tui(tui, stub)
        finally:
            tui.close()
            row["processes"]["tui"] = tui.process.returncode
            row["transport"] = _transport(stub)
        row["reason"] = "health"
        row["scale"]["end"] = _end_scale(home, sid)
        if receiver:
            row["health"], row["retained"] = receiver.finish()
            row["processes"]["receiver"] = receiver.process.returncode
        else:
            require(not (home / "telemetry").exists(), "telemetry off created receiver state")
            row["health"], row["retained"] = empty_evidence()
        row["processes"]["idle"] = True
        row["reason"] = "watchdog"
        row["watchdog"] = watchdog(stall_file, offset, sid)
        row["reason"] = "cleanup"
        require(not runtime.guard_log.exists(), "loopback guard refused activity")
        row["head"]["imports"].extend(_child_imports(runtime.site, tui.process.pid))
        if receiver:
            row["head"]["imports"].extend(_child_imports(runtime.site, receiver.process.pid))
    row["processes"]["clean"] = True


def _restore_guard(old: str | None) -> None:
    # The audit hook is permanent, so keep its isolated file available until the
    # wrapper removes the copy. The CLI performs only final attestation and IO now.
    if old is None:
        os.environ.pop("ZETA_BENCH_GUARD_LOG", None)
    else:
        os.environ["ZETA_BENCH_GUARD_LOG"] = old


def _child_imports(site: Path, pid: int) -> list[str]:
    return json.loads((site / f"imports-{pid}.json").read_text())


def _imports() -> list[str]:
    return sorted({str(Path(file).resolve()) for name, mod in tuple(sys.modules.items())
                   if (name == "zeta" or name.startswith("zeta.")) and (file := getattr(mod, "__file__", None))})


def _receipt(args: Any, argv: list[str], path: Path, raw: Path) -> dict:
    row: dict[str, Any] = dict.fromkeys(FIELDS)
    row.update(
        version=VERSION, workload=WORKLOAD, run_id=args.run_id, sample_id=args.sample_id,
        pair_id=args.pair_id, session_id=args.session_id, order=args.order, state=args.telemetry,
        clock={"utc_start_ns": time.time_ns(), "mono_start_ns": time.monotonic_ns(), "utc_end_ns": None, "mono_end_ns": None},
        head={"requested": args.head, "start": None, "end": None, "start_clean": False, "end_clean": False,
              "worktree": str(args.tree.absolute()), "imports": []},
        argv=argv, stub=STUB, paths={"raw": str(raw), "terminal": str(path), "summary": str(args.output.absolute())},
        processes={"tui": None, "receiver": None, "idle": False, "clean": False},
        verdict="failed", reason="attestation",
    )
    return row


def _outputs(args: Any, path: Path) -> None:
    require(path.suffix == ".json" and args.output.suffix == ".json", "evidence uses .json paths")
    require(path != args.output.absolute(), "use separate receipt and summary paths")
    require(not os.path.lexists(path) and not os.path.lexists(args.output), "evidence path already exists")
    for key in ("run_id", "sample_id", "pair_id"):
        require(hex_id(getattr(args, key), 32), f"invalid {key}")
    require(1 <= args.order <= 10, "invalid order")
    # Refuse the real home and the wrapper's source even on a failed attestation.
    home = os.environ.get("ZETA_HOME")
    source = os.environ.get("ZETA_REPLAY_SOURCE_HOME")
    forbidden = [Path.home().resolve() / ".zeta", *(Path(p).resolve() for p in (home, source) if p)]
    for target in (path, args.output):
        require(not any(target.resolve().is_relative_to(root) for root in forbidden), "evidence path is inside a home")


def run(args: Any, argv: list[str], tui_type: Any) -> int:
    path = args.receipt[0].absolute()
    try:
        _outputs(args, path)
    except (OSError, ValueError) as exc:
        print(f"replay workload refused: {exc}", file=sys.stderr)
        return 1
    raw = path.with_name(f".{path.name}.{args.run_id}.tmp")
    row = _receipt(args, argv, path, raw)
    with terminal_signals() as caught:
        try:
            identity = {"session_id": args.session_id, "requested_head": args.head, "worktree": args.tree}
            att = validate_replay_home(**identity)
            source = os.environ.get("ZETA_REPLAY_SOURCE_HOME")
            if source:
                require(not att.home.is_relative_to(Path(source).resolve()), "source home is not a copy")
            row["attestation"] = {"version": att.version, "run_id": att.run_id,
                                  "allowed_digest": digest(att.allowed_session_ids), "isolated": True}
            row["head"].update(start=att.head, start_clean=True, worktree=str(att.worktree))
            _run_production(att, row, tui_type)
            row["reason"] = "head"
            end = validate_replay_home(**identity)
            require(end == att, "attestation changed during replay")
            row["head"].update(end=end.head, end_clean=True,
                               imports=sorted(set(row["head"]["imports"] + _imports())))
            row["reason"] = "health"
            _finish_clock(row)
            validate_header(row, args.head)
            validate_evidence(row, args.head)
            row.update(verdict="passed", reason=None)
        except Interrupted:
            row["reason"] = "interrupted"
        except TimeoutError:
            row["reason"] = "timeout"
        except Exception:  # noqa: BLE001 - every workload failure must publish
            # Paths, provider data and transcript text can appear in exceptions.
            # The closed phase code is the only error information in the receipt.
            print(f"replay workload failed: {row['reason']}", file=sys.stderr)
        _finish_clock(row)
        if caught:
            row.update(verdict="failed", reason="interrupted")
        try:
            publish_json_exclusive(path, row, temporary=raw)
        except Interrupted:
            if not os.path.lexists(path):
                row.update(verdict="failed", reason="interrupted")
                _finish_clock(row)
                publish_json_exclusive(path, row, temporary=raw)
        except OSError as exc:
            print(f"receipt publication failed: {exc}", file=sys.stderr)
            return 1
    return int(row["verdict"] != "passed")


def _finish_clock(row: dict) -> None:
    row["clock"].update(utc_end_ns=time.time_ns(), mono_end_ns=time.monotonic_ns())
