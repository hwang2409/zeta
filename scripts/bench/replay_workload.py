"""Production adapters for the one-copy telemetry-v1 replay."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from replay_attestation import validate_replay_home
from replay_composer import ComposerReadiness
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
    FAILURES,
    FIELDS,
    FRAMES,
    PREFLIGHT_FIELDS,
    SAMPLE_COUNTS,
    SCALE,
    STUB,
    VERSION,
    WORKLOAD,
    digest,
    endpoint,
    fixture_proof_digest,
    hex_id,
    read_artifact,
    require,
    require_same_fixture,
    validate_evidence,
    validate_header,
    validate_preflight,
)

TURN_LABELS = ("bench ready", *(f"bench turn {index:02d}" for index in range(10)), "bench stream")


def replay_prompts(pair_id: str) -> tuple[str, ...]:
    # Fresh pair identity distinguishes new turns from retained history, while
    # off/on within the pair type identical text. run() validates the pair id.
    return tuple(f"{label} [replay:{pair_id}]" for label in TURN_LABELS)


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


def _settings(home: Path, state: str, row: dict) -> dict:
    from zeta.config import home_settings
    from zeta.config.settings import load_settings

    before = home_settings.get(home)
    home_settings.update(home, before["revision"], [{"key": "telemetry.enabled", "value": state == "on"}])
    home_readback = home_settings.get(home)["settings"]["telemetry"]
    effective = home_settings.telemetry_projection(load_settings(home=home, project_dir=home / ".zeta").settings)
    if home_readback != effective or effective != endpoint(state):
        _step(row, "settings", "settings_mismatch")
        raise ValueError("wrong telemetry readback")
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


def _pressure_messages() -> tuple:
    from zeta.protocol.types import (
        Message,
        MessageOrigin,
        MessageRole,
        TextContent,
        user_message_for_turn,
    )

    return tuple(
        user_message_for_turn(text, origin=MessageOrigin.USER) if role == "user"
        else Message(MessageRole.ASSISTANT, [TextContent(text)])
        for role, text in eviction_messages()
    )


def _assembler(opened: Any, budget: int) -> Any:
    from zeta.core.context import ContextAssembler

    return ContextAssembler(
        opened.store, token_budget=budget, retained_tail=opened.metadata.retained_tail,
        system_prompt=opened.metadata.system_prompt,
    )


def _measure_fixture(home: Path, row: dict, pressure: tuple) -> None:
    _step(row, "fixture_measure")
    from zeta.core.context_parts.pressure import NoCompactionPressure
    from zeta.core.session import SessionManager

    opened = SessionManager(home).open(row["session_id"], _read_only=True)
    with opened.store:
        assembler = _assembler(opened, 1)
        try:
            measured = asyncio.run(assembler.measure_compaction_pressure(pressure))
        except NoCompactionPressure:
            _step(row, "fixture_select")
            raise
    floor, full = measured.fixed_floor_tokens, measured.pressured_context_tokens
    target = (floor + full) // 2
    if not floor < target < full:
        _step(row, "fixture_select")
        raise ValueError("no pressure interval")
    low, high = 1, 2 * target + 2
    while low < high:
        mid = (low + high) // 2
        assembler.update_token_budget(mid)
        if assembler.estimator_token_budget < target:
            low = mid + 1
        else:
            high = mid
    assembler.update_token_budget(low)
    assembly = assembler.estimator_token_budget
    if not target <= assembly < full:
        _step(row, "fixture_select")
        raise ValueError("no calibrated pressure interval")
    fixture = {
        "pressure_pairs": len(pressure) // 2, "pressure_messages": len(pressure),
        "fixed_floor_tokens": floor, "pressured_context_tokens": full,
        "target_budget_tokens": target, "pinned_provider_budget": low, "assembly_budget_tokens": assembly,
    }
    proof = fixture_proof_digest(fixture, row["session_id"], row["head"]["requested"])
    row.update(fixture=fixture, fixture_proof_digest=proof)


def _verify_fixture(row: dict, path: Path) -> None:
    _step(row, "evidence_validation")
    _outside_homes(path)
    preflight = read_artifact(path)
    validate_preflight(preflight, row["head"]["requested"])
    require(preflight["session_id"] == row["session_id"], "wrong preflight session")
    require(preflight["attestation"]["run_id"] != row["attestation"]["run_id"], "reused replay home")
    _step(row, "fixture_measure", "fixture_changed")
    require_same_fixture(row, preflight)


def _evict(home: Path, row: dict, pressure: tuple) -> tuple[dict, dict]:
    _step(row, "session_open")
    from zeta.core.context import BudgetExceeded
    from zeta.core.session import SessionManager
    from zeta.core.store.eviction_view import eviction_view_items

    sid = row["session_id"]
    budget = row["fixture"]["pinned_provider_budget"]
    manager = SessionManager(home)
    opened = manager.open(sid)
    with opened.store as store:
        start = _scale(store, opened.metadata)
        _step(row, "budget_write")
        manager.record_budget(opened.metadata, budget=budget, pinned=True, touch=False)
        _step(row, "budget_readback")
        persisted = manager.read_metadata(sid)
        require(persisted.compaction_budget == budget and persisted.budget_pinned, "missing pinned budget")
        assembler = _assembler(opened, budget)
        require(assembler.estimator_token_budget == row["fixture"]["assembly_budget_tokens"],
                "wrong assembly budget")
        _step(row, "pressure_append")
        for message in pressure:
            store.append_message(message)
        before = _scale(store, persisted)

        async def compact():
            store.bind_owner_thread()
            context = await assembler.assemble_context(force=True, bypass_eviction_hysteresis=True)
            branch = await asyncio.to_thread(lambda: tuple(store.stream_rows(store.branch_refs())))
            return context, branch

        _step(row, "forced_compaction")
        try:
            context, branch = asyncio.run(compact())
        except BudgetExceeded:
            _step(row, "forced_compaction", "budget_exceeded")
            raise
        _step(row, "marker_check")
        marker = store.latest_compaction_marker()
        after = _scale(store, persisted)
        require(marker is not None and after["markers"] > before["markers"], "no forced eviction marker")
        _step(row, "parity_build")
        inputs = {
            "messages": [_normalized_message(msg) for msg in context.messages],
            "tokens": context.token_count,
            "fact_floor": marker.data.get("fact_floor"),
            "view": list(eviction_view_items(marker, branch) or ()),
            "delta": {key: after[key] - before[key] for key in SCALE if key != "budget"},
        }
        hashes = {key: digest(value) for key, value in inputs.items()}
        parity = {"inputs": hashes, "input_digest": digest(hashes), "digest": digest(inputs)}
        _step(row, "cleanup")
    return {"start": start, "end": after, "pinned_budget": budget}, parity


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
        self.composer = ComposerReadiness(self.site)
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
            ZETA_BENCH_REPORT_DIR=str(self.site), ZETA_BENCH_COMPOSER_TOKEN=self.composer.token, NO_PROXY="*",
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


def drive_tui(tui: Any, stub: Any, prompts: tuple[str, ...]) -> dict:
    samples: dict[str, list] = {key: [] for key in SAMPLE_COUNTS}
    tui.box.composer.wait(tui, _wait_tui)
    tui.clear_composer()  # A resumed session can restore a saved draft.
    for index, text in enumerate(prompts):
        os.write(tui.master, text.encode())
        require(tui.quiet(0.1, timeout=10) is not None, "composer not ready")
        sent = time.perf_counter_ns()
        os.write(tui.master, b"\r")
        _wait_tui(tui, lambda index=index: len(stub.requests) > index)
        load = load1()
        if 0 < index < len(prompts) - 1:
            samples["provider_send"].append([(stub.requests[index] - sent) / 1e6, load])
        if index == len(prompts) - 1:
            require(len(stub.completions) == index, "stream ended before probes")
            keys = tui.keys(30, gap=0.1, raw=True)["raw"]
            for key in ("first_byte", "render"):
                samples[f"key_{key}"].extend([item[f"{key}_ms"], item["load"]] for item in keys)
        _wait_tui(tui, lambda index=index: len(stub.completions) > index)
        if index:
            samples["turn"].append([(stub.completions[index] - sent) / 1e6, load])
        require(tui.quiet(0.15, timeout=15) is not None, "turn did not settle")
    # Ctrl-D closes the real TUI and drains its exporter even with probe text in the buffer.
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


def _run_production(attestation: Any, row: dict, tui_type: Any, preflight_path: Path) -> None:
    home, sid = attestation.home, attestation.session_id
    _step(row, "fixture_measure")
    pressure = _pressure_messages()
    _measure_fixture(home, row, pressure)
    _verify_fixture(row, preflight_path)
    _step(row, "watchdog_read")
    stall_file = home / "logs/tui-stalls.jsonl"
    offset = stall_file.stat().st_size if stall_file.exists() else 0
    _step(row, "settings")
    row["settings"] = _settings(home, row["state"], row)
    _step(row, "provider_pin")
    pin_stub_provider(attestation.session_dir)
    row["scale"], row["parity"] = _evict(home, row, pressure)
    _step(row, "receiver_start")
    from replay_receiver import Receiver, empty_evidence

    # Install the guard in the parent as well. It is active only in this command.
    with contextlib.ExitStack() as stack:
        prompts = replay_prompts(row["pair_id"])
        script = [
            ScriptedResponse(n, prompt=prompt, frame_interval_seconds=0.025 if n > 1 else 0)
            for n, prompt in zip(FRAMES, prompts, strict=True)
        ]
        stub = StubOllama(scripted_responses=script)
        stack.callback(stub.close)
        runtime = LocalRuntime(home, attestation.worktree, stub)
        old = os.environ.get("ZETA_BENCH_GUARD_LOG")
        stack.callback(_restore_guard, old)
        os.environ["ZETA_BENCH_GUARD_LOG"] = str(runtime.guard_log)
        exec(GUARD_SOURCE, {})  # noqa: S102 - fixed local guard source
        receiver = stack.enter_context(Receiver(home, runtime, sid)) if row["state"] == "on" else None
        if receiver is not None:
            runtime.tui_launcher = f"from replay_receiver import launch_tui; launch_tui({receiver.address!r})"
        _step(row, "tui_drive")
        tui = tui_type(runtime, home, sid, home)
        try:
            row["samples"] = drive_tui(tui, stub, prompts)
        except BaseException:
            tui.close()
            raise
        _step(row, "cleanup")
        tui.close()
        row["processes"]["tui"] = tui.process.returncode
        _step(row, "tui_drive")
        row["transport"] = _transport(stub)
        _step(row, "health_readback")
        row["scale"]["end"] = _end_scale(home, sid)
        if receiver:
            row["health"], row["retained"] = receiver.finish()
            row["processes"]["receiver"] = receiver.process.returncode
        else:
            require(not (home / "telemetry").exists(), "telemetry off created receiver state")
            row["health"], row["retained"] = empty_evidence()
        row["processes"]["idle"] = True
        _step(row, "watchdog_read")
        row["watchdog"] = watchdog(stall_file, offset, sid)
        _step(row, "cleanup")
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
        verdict="failed",
    )
    return row


def _step(row: dict, step: str, code: str | None = None) -> None:
    row.update(failure_step=step, failure_code=FAILURES[step][0] if code is None else code)


def _diagnostic(step: str, code: str) -> None:
    print(f"replay workload failed: {step} / {code}", file=sys.stderr)


def _outside_homes(path: Path) -> None:
    # Refuse the real home and the wrapper's source even on a failed attestation.
    home = os.environ.get("ZETA_HOME")
    source = os.environ.get("ZETA_REPLAY_SOURCE_HOME")
    forbidden = [Path.home().resolve() / ".zeta", *(Path(p).resolve() for p in (home, source) if p)]
    resolved = path.resolve()
    require(not any(resolved.is_relative_to(root) for root in forbidden), "evidence path is inside a home")


def _outputs(*paths: Path) -> None:
    require(len(set(paths)) == len(paths), "use separate evidence paths")
    for path in paths:
        require(path.suffix == ".json" and not os.path.lexists(path), "expected a new JSON path")
        _outside_homes(path)


def _run_ids(args: Any) -> None:
    for key in ("run_id", "sample_id", "pair_id"):
        require(hex_id(getattr(args, key), 32), f"invalid {key}")
    require(1 <= args.order <= 10, "invalid order")


def run(args: Any, argv: list[str], tui_type: Any) -> int:
    path = args.receipt[0].absolute()
    try:
        _outputs(path, args.output.absolute())
        _run_ids(args)
    except (OSError, ValueError, RuntimeError):
        _diagnostic("publication", "publication_failed")
        return 1
    raw = path.with_name(f".{path.name}.{args.run_id}.tmp")
    row = _receipt(args, argv, path, raw)
    return _publish(path, row, lambda att: _run_production(att, row, tui_type, args.preflight[0]), args, raw=raw)


def preflight(args: Any) -> int:
    path = args.receipt[0].absolute()
    try:
        _outputs(path)
    except (OSError, ValueError, RuntimeError):
        _diagnostic("publication", "publication_failed")
        return 1
    row = dict.fromkeys(PREFLIGHT_FIELDS)
    row.update(version=VERSION, workload=WORKLOAD,
               session_id=args.session_id if hex_id(args.session_id, 32) else None, verdict="failed",
               head={"requested": args.head if hex_id(args.head, 40) else None, "start": None, "end": None, "start_clean": False, "end_clean": False})

    def measure(att):
        _step(row, "fixture_measure")
        _measure_fixture(att.home, row, _pressure_messages())

    return _publish(path, row, measure, args)


def _publish(path: Path, row: dict, work: Any, args: Any, *, raw: Path | None = None) -> int:
    _step(row, "attestation")
    try:
        return int(not publish_json_exclusive(
            path, lambda: _measure(args, row, work), temporary=raw,
            interrupted_receipt=lambda: _interrupted_receipt(row),
        ))
    except OSError:
        _diagnostic("publication", "publication_failed")
        return 1


def _attest(args: Any) -> Any:
    require(hex_id(args.session_id, 32) and hex_id(args.head, 40), "invalid replay identity")
    att = validate_replay_home(session_id=args.session_id, requested_head=args.head, worktree=args.tree)
    source = os.environ.get("ZETA_REPLAY_SOURCE_HOME")
    if source:
        require(not att.home.is_relative_to(Path(source).resolve()), "source home is not a copy")
    return att


def _measure(args: Any, row: dict, work: Any) -> dict:
    is_run = "clock" in row
    try:
        att = _attest(args)
        row["attestation"] = {"version": att.version, "run_id": att.run_id,
                              "allowed_digest": digest(att.allowed_session_ids), "isolated": True}
        row["head"].update(start=att.head, start_clean=True)
        if is_run:
            row["head"]["worktree"] = str(att.worktree)
        work(att)
        _step(row, "final_attestation")
        end = _attest(args)
        require(end == att, "attestation changed during replay")
        row["head"].update(end=end.head, end_clean=True)
        imports = _imports()
        if is_run:
            imports = sorted(set(row["head"]["imports"] + imports))
            row["head"]["imports"] = imports
        require(all(Path(p).is_relative_to(att.worktree / "src/zeta") for p in imports), "foreign import")
        _step(row, "evidence_validation")
        candidate = {**row, "verdict": "passed", "failure_step": None, "failure_code": None}
        if is_run:
            _finish_clock(row)
            validate_header(candidate, args.head)
            validate_evidence(candidate, args.head)
        else:
            validate_preflight(candidate, args.head)
        _step(row, "publication")
        return candidate
    except TimeoutError:
        row["failure_code"] = "timeout"
    except Exception:  # noqa: BLE001, S110 - report only the closed pair below
        pass
    _diagnostic(row["failure_step"], row["failure_code"])
    _finish_clock(row)
    return row


def _interrupted_receipt(row: dict) -> dict:
    _finish_clock(row)
    _diagnostic(row["failure_step"], "interrupted")
    return {**row, "verdict": "failed", "failure_code": "interrupted"}


def _finish_clock(row: dict) -> None:
    if "clock" in row:
        row["clock"].update(utc_end_ns=time.time_ns(), mono_end_ns=time.monotonic_ns())
