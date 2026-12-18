"""Capture admission table: every lane returns to idle with an exact, closed loss count.

Each row queues work behind a busy ordered writer through the recorder, then drains
it. Bystander work on every lane is queued before and after the row's own work, so a
cancel, failure, restart, or duplicate in one lane must not cost another lane.
"""

from __future__ import annotations

import collections
import json
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field

import pytest

from tests.support.owned import hang_guard
from tests.telemetry.test_capture_v2 import (
    _capture_env,
    _capture_loss,
    _CaptureEnv,
    _facts,
)
from zeta.core.checkpoints import ConversationEntry
from zeta.telemetry import attempt_output, operation
from zeta.telemetry.attempt_output import _WRITER, AttemptOutput, drain_capture
from zeta.telemetry.capture_client import FrameType
from zeta.telemetry.facts import (
    Decision,
    DecisionFact,
    Kind,
    Operation,
    OperationOutcome,
    Result,
)
from zeta.telemetry.operation import OperationHandle
from zeta.telemetry.receiver import store
from zeta.telemetry.receiver.capture import CaptureServer
from zeta.telemetry.receiver.paths import database_path


class PublishFault(Exception):
    """Raised by a publish step; outside every error class the writer expects."""


@dataclass
class _Run:
    env: _CaptureEnv
    stack: ExitStack
    operations: dict[str, str] = field(default_factory=dict)
    handles: dict[str, OperationHandle] = field(default_factory=dict)
    faults: list[tuple[FrameType, tuple[bytes, ...], object]] = field(default_factory=list)
    writer_tasks: list[Future[None]] = field(default_factory=list)
    checks: list[Callable[[], None]] = field(default_factory=list)

    def operation(self, name: str) -> OperationHandle:
        handle = self.env.recorder.begin_operation(Operation(Kind.MODEL), socket_path=self.env.socket_path)
        self.operations[name] = handle.operation_id
        return handle

    def output(self, attempt: str) -> AttemptOutput:
        output = self.env.recorder.begin_attempt_output(attempt, _facts(0), socket_path=self.env.socket_path)
        assert output.admitted
        return output

    def fault(self, frame: FrameType, *markers: str, result: object = PublishFault) -> None:
        """Fail the next send of `frame` whose payload names every marker, once."""
        self.faults.append((frame, tuple(marker.encode() for marker in markers), result))

    def restart_receiver(self) -> None:
        self.env.server.close()
        self.env.writer.close()
        writer = store.Writer(database_path(self.env.home))
        writer.start()
        self.stack.callback(writer.close)
        server = CaptureServer(self.env.telemetry_dir, writer, home=self.env.home, socket_path=self.env.socket_path)
        server.start()
        self.stack.callback(server.close)
        self.env.writer, self.env.server = writer, server


def _entry(seq: int) -> ConversationEntry:
    return ConversationEntry(seq, f"entry-{seq}", None, "main", "message", {"role": "assistant"})


def _retry() -> DecisionFact:
    return DecisionFact(Decision.RETRY)


def _success() -> OperationOutcome:
    return OperationOutcome(Kind.MODEL, Result.SUCCESS)


def _bystanders(run: _Run, name: str) -> None:
    handle = run.operation(name)
    handle.decision(_retry())
    handle.finish(_success())
    output = run.output(name)
    output.observe("accepted", f"{name} reply")
    output.finish("success")
    output.link_transcript(_entry(len(run.operations)))


# --- rows: each step runs with the writer busy, then the writer drains ---


def _success_row(run: _Run) -> None:
    _bystanders(run, "row")


def _operation_discard_queued(run: _Run) -> None:
    handle = run.operation("row")
    handle.decision(_retry())
    handle.discard()
    handle.finish(_success())  # closed: never offered


def _operation_disable_queued(run: _Run) -> None:
    # The receiver cannot take the opening; the writer disables the operation
    # while its decision and outcome still wait in its queue.
    handle = run.operation("row")
    run.fault(FrameType.FACT_BATCH, handle.operation_id, result="receiver_unavailable")
    run.fault(FrameType.FACT_BATCH, handle.operation_id, result="receiver_unavailable")
    handle.decision(_retry())
    handle.finish(_success())


def _output_discard_queued(run: _Run) -> None:
    output = run.output("row")
    output.observe("accepted", "never sent")
    output.discard()


def _shutdown_drain_times_out(run: _Run) -> None:
    held = run.output("row")
    held.observe("accepted", "reply")
    handle = run.operation("row")
    handle.decision(_retry())
    # The busy writer holds every lease: a shutdown drain is bounded and refuses idle.
    assert not drain_capture(0.05)
    handle.finish(_success())
    held.finish("success")


def _output_batch_raises(run: _Run) -> None:
    run.fault(FrameType.OUTPUT_BATCH, "row")
    output = run.output("row")
    output.observe("accepted", "reply")
    output.finish("success")


def _receipt_raises(run: _Run) -> None:
    run.fault(FrameType.OUTPUT_RECEIPT, "row")
    output = run.output("row")
    output.reject_record()
    output.finish("success")


def _link_raises(run: _Run) -> None:
    run.fault(FrameType.OUTPUT_LINK, "row")
    output = run.output("row")
    output.observe("accepted", "reply")
    output.finish("success")
    output.link_transcript(_entry(100))


def _fact_write_raises(run: _Run) -> None:
    handle = run.handles["row"] = run.operation("row")
    handle.decision(_retry())
    handle.decision(_retry())
    # The opening is sent; the first decision raises and the second is dropped with it.
    run.fault(FrameType.FACT_BATCH, handle.operation_id, '"ordinal":1}')


def _fact_write_raises_then_finish(run: _Run) -> None:
    # A later offer starts a new drain; the receiver records the gap as loss.
    run.handles.pop("row").finish(_success())


def _receiver_restart_mid_drain(run: _Run) -> None:
    handle = run.operation("row")
    handle.decision(_retry())
    before = run.output("before")
    before.observe("accepted", "before restart")
    before.finish("success")
    run.writer_tasks.append(_WRITER.submit(run.restart_receiver))
    after = run.output("after")
    after.observe("accepted", "after restart")
    after.finish("success")
    after.link_transcript(_entry(100))


def _receiver_restart_spanning_operation(run: _Run) -> None:
    handle = run.handles["row"] = run.operation("row")
    handle.decision(_retry())


def _receiver_restart_then_finish(run: _Run) -> None:
    run.restart_receiver()
    handle = run.handles.pop("row")
    handle.decision(_retry())
    handle.finish(_success())


_PRODUCER = '''
import json, sys, threading
from pathlib import Path
from zeta.session_incarnation import SessionOwner
from zeta.telemetry.attempt_output import _WRITER, drain_capture
from zeta.telemetry.capture_client import CaptureFacts
from zeta.telemetry.capture_sender import sender_for
from zeta.telemetry.facts import Decision, DecisionFact, Kind, Operation
from zeta.telemetry.recorder import ObservationRecorder

home, session, incarnation, socket_path, attempt = sys.argv[1:]
home, socket_path = Path(home), Path(socket_path)
recorder = ObservationRecorder(home, SessionOwner(session, incarnation))
gate = threading.Event()
busy = _WRITER.submit(gate.wait, 30)
handle = recorder.begin_operation(Operation(Kind.MODEL), socket_path=socket_path)
handle.decision(DecisionFact(Decision.RETRY))
output = recorder.begin_attempt_output(attempt, CaptureFacts(
    method="POST", endpoint_class="messages", media_type="application/json", serializer_version="v2",
    wire_bytes=0, logical_owner_class="session", attempt_ordinal=0, group_id="call-1", kind="provider_attempt",
), socket_path=socket_path)
output.observe("accepted", attempt)
output.finish("success")
# The process stops with its lanes queued: shutdown drains them, the operation stays open.
gate.set()
print(json.dumps({"drained": drain_capture(), "idle": drain_capture(0), "operation": handle.operation_id,
                  "counters": dict(sender_for(home)._live.counters)}))
'''


def _producer_restart(run: _Run) -> None:
    owner = run.env.owner
    for generation in ("first", "second"):
        result = json.loads(subprocess.check_output(
            [sys.executable, "-c", _PRODUCER, str(run.env.home), owner.source_session_id,
             owner.source_incarnation_id, str(run.env.socket_path), f"producer-{generation}"],
            text=True, timeout=hang_guard(30),
        ))
        assert result.pop("drained") and result.pop("idle"), result
        assert result.pop("counters") == {}, result
        run.operations[generation] = result["operation"]


def _double_finish(run: _Run) -> None:
    handle = run.operation("row")
    handle.finish(_success())
    handle.finish(_success())
    output = run.output("row")
    output.observe("accepted", "reply")
    output.finish("success")
    output.finish("cancelled")


def _double_discard(run: _Run) -> None:
    handle = run.operation("row")
    handle.decision(_retry())
    handle.discard()
    handle.discard()
    output = run.output("row")
    output.observe("accepted", "never sent")
    output.discard()
    output.discard()


def _repeated_link(run: _Run) -> None:
    output = run.output("row")
    output.observe("accepted", "reply")
    output.finish("success")
    # Two offers of one durable entry: with both bystander links this fills the link lane.
    output.link_transcript(_entry(100))
    output.link_transcript(_entry(100))


def _linked(run: _Run, attempts: list[str]) -> list[str]:
    with closing(sqlite3.connect(database_path(run.env.home))) as db:
        rows = db.execute("SELECT group_id FROM output_attempts WHERE transcript_ref IS NOT NULL").fetchall()
    return sorted({group for group, in rows} & set(attempts))


@contextmanager
def _full_budget():
    """Shrink the byte budget to exactly what is queued now, so it is really full."""
    budget = attempt_output._QUEUED
    capacity = budget._capacity
    # test-contract: seam a full budget without queueing megabytes behind the gate.
    budget._capacity = budget.queued
    try:
        yield
    finally:
        budget._capacity = capacity


def _back_to_back_operations(run: _Run) -> None:
    # More operations than the old 16-operation fact lane queue behind the writer.
    for index in range(17):
        handle = run.operation(f"burst-{index}")
        handle.decision(_retry())
        handle.finish(_success())


def _back_to_back_outputs(run: _Run) -> None:
    # A finished output waiting for the writer holds no live-output slot.
    for index in range(17):
        output = run.output(f"burst-{index}")
        output.observe("accepted", f"reply {index}")
        output.finish("success")


def _back_to_back_links(run: _Run) -> None:
    attempts = [f"linked-{index}" for index in range(5)]
    for index, attempt in enumerate(attempts):
        output = run.output(attempt)
        output.observe("accepted", "reply")
        output.finish("success")
        output.link_transcript(_entry(200 + index))
    run.checks.append(lambda: _assert_equal(_linked(run, attempts), attempts))


def _back_to_back_receipts(run: _Run) -> None:
    held = [run.output(f"held-{index}") for index in range(attempt_output.MAX_ACTIVE_OUTPUTS)]
    for index in range(33):
        refused = run.env.recorder.begin_attempt_output(f"refused-{index}", _facts(0), socket_path=run.env.socket_path)
        assert not refused.admitted
        refused.finish("success")
    for output in held:
        output.finish("success")


def _budget_full_opening(run: _Run) -> None:
    with _full_budget():
        handle = run.operation("row")
        handle.decision(_retry())  # disabled: never offered, never counted again
        handle.finish(_success())


def _budget_full_fact(run: _Run) -> None:
    handle = run.operation("row")
    with _full_budget():
        handle.decision(_retry())
    handle.finish(_success())


def _budget_full_output(run: _Run) -> None:
    with _full_budget():
        output = run.output("row")
        output.observe("accepted", "never queued")
    output.finish("success")


def _budget_full_link(run: _Run) -> None:
    output = run.output("row")
    output.observe("accepted", "reply")
    output.finish("success")
    with _full_budget():
        output.link_transcript(_entry(100))
    run.checks.append(lambda: _assert_equal(_linked(run, ["row"]), []))


def _budget_full_receipt(run: _Run) -> None:
    held = [run.output(f"held-{index}") for index in range(attempt_output.MAX_ACTIVE_OUTPUTS)]
    with _full_budget():
        refused = run.env.recorder.begin_attempt_output("refused", _facts(0), socket_path=run.env.socket_path)
        assert not refused.admitted
        refused.finish("success")
    for output in held:
        output.finish("success")


def _assert_equal(actual: object, expected: object) -> None:
    assert actual == expected, actual


_OPEN, _DECISION, _TERMINAL, _LOSS = "open", "decision", "terminal", "loss"
_BYSTANDER = [_OPEN, _DECISION, _TERMINAL]


def _expected(outputs: list[tuple[str | None, str | None, int]] = (),
              counts: dict[str, int] | None = None) -> dict[str, object]:
    """The row's own closed loss distribution; the bystanders add only successes."""
    return {"outputs": list(outputs), "capture_control_counts": counts or {}, "capture_terminals": {}}


_ROWS = [
    pytest.param([_success_row], _expected([("success", None, 1)]), {"row": _BYSTANDER}, id="success"),
    pytest.param([_operation_discard_queued], _expected(), {"row": [_OPEN, _DECISION]},
                 id="cancel-operation-discard-with-queued-facts"),
    pytest.param([_operation_disable_queued], _expected(counts={"receiver_unavailable": 1}), {"row": []},
                 id="cancel-operation-disabled-with-queued-facts"),
    pytest.param([_output_discard_queued], _expected(), {}, id="cancel-output-discard-while-queued"),
    pytest.param([_shutdown_drain_times_out], _expected([("success", None, 1)]), {"row": _BYSTANDER},
                 id="cancel-shutdown-drain-times-out-with-held-lease"),
    pytest.param([_output_batch_raises], _expected([("success", "content_invalid", 1)], {"content_invalid": 1}), {},
                 id="fail-output-batch-raises"),
    pytest.param([_receipt_raises], _expected([(None, None, 1)], {"content_invalid": 2}), {},
                 id="fail-receipt-raises"),
    pytest.param([_link_raises], _expected([("success", None, 1)], {"content_invalid": 1}), {},
                 id="fail-link-raises"),
    pytest.param([_fact_write_raises, _fact_write_raises_then_finish], _expected(counts={"content_invalid": 2}),
                 {"row": [_OPEN, _LOSS, _LOSS, _TERMINAL]}, id="fail-fact-write-raises"),
    pytest.param([_receiver_restart_mid_drain], _expected([("success", None, 2)]), {"row": [_OPEN, _DECISION]},
                 id="restart-receiver-mid-drain"),
    pytest.param([_receiver_restart_spanning_operation, _receiver_restart_then_finish], _expected(),
                 {"row": [_OPEN, _DECISION, _DECISION, _TERMINAL]}, id="restart-receiver-between-drains"),
    pytest.param([_producer_restart], _expected([("success", None, 2)]),
                 {"first": [_OPEN, _DECISION], "second": [_OPEN, _DECISION]},
                 id="restart-producer-with-queued-lanes", marks=pytest.mark.platform),
    pytest.param([_double_finish], _expected([("success", None, 1)]), {"row": [_OPEN, _TERMINAL]},
                 id="duplicate-finish"),
    pytest.param([_double_discard], _expected(), {"row": [_OPEN, _DECISION]}, id="duplicate-discard"),
    pytest.param([_repeated_link], _expected([("success", None, 1)]), {}, id="duplicate-link-transcript"),
    pytest.param([_back_to_back_operations], _expected(), {}, id="busy-writer-facts-no-loss"),
    pytest.param([_back_to_back_outputs], _expected([("success", None, 17)]), {}, id="busy-writer-outputs-no-loss"),
    pytest.param([_back_to_back_links], _expected([("success", None, 5)]), {}, id="busy-writer-links-no-loss"),
    pytest.param([_back_to_back_receipts], _expected([("success", None, 16), ("success", "output_active_limit", 33)]),
                 {}, id="busy-writer-receipts-no-loss"),
    pytest.param([_budget_full_opening], _expected(counts={"queue_full": 1}), {"row": []},
                 id="budget-full-refuses-opening-and-disables-operation"),
    pytest.param([_budget_full_fact], _expected(counts={"queue_full": 1}), {"row": [_OPEN, _LOSS, _TERMINAL]},
                 id="budget-full-refuses-one-fact"),
    pytest.param([_budget_full_output], _expected([("success", "telemetry_queue_budget", 1)], {"queue_full": 1}), {},
                 id="budget-full-refuses-output-record"),
    pytest.param([_budget_full_link], _expected([("success", None, 1)], {"queue_full": 1}), {},
                 id="budget-full-refuses-link"),
    pytest.param([_budget_full_receipt], _expected([("success", None, 16)], {"queue_full": 1}), {},
                 id="budget-full-refuses-receipt"),
]


def _fact_kinds(home, operation_id: str) -> list[str]:
    with closing(sqlite3.connect(database_path(home))) as db:
        rows = db.execute("SELECT ordinal,record_kind FROM fact_records WHERE operation_id=? ORDER BY ordinal",
                          (operation_id,)).fetchall()
    assert [ordinal for ordinal, _ in rows] == list(range(len(rows))), rows
    return [kind for _, kind in rows]


def _faulty(run: _Run, send: Callable[..., str | None]) -> Callable[..., str | None]:
    lock = threading.Lock()

    def exchange(home, socket_path, frame: bytes, *, tries: int) -> str | None:
        with lock:
            for index, (frame_type, markers, result) in enumerate(run.faults):
                if frame[4] == frame_type and all(marker in frame for marker in markers):
                    del run.faults[index]
                    if isinstance(result, str):
                        return result
                    raise result("publish step failed")
        return send(home, socket_path, frame, tries=tries)

    return exchange


@pytest.mark.parametrize(("steps", "expected", "operations"), _ROWS)
def test_capture_admission_table(tmp_path, monkeypatch, steps, expected, operations) -> None:
    with _capture_env(tmp_path) as env, ExitStack() as stack:
        (env.telemetry_dir / "home-id").write_text("a" * 32 + "\n")
        run = _Run(env, stack)
        faulty = _faulty(run, attempt_output._exchange)
        # test-contract: seam one publish step fails at the transport call the writer makes.
        monkeypatch.setattr(attempt_output, "_exchange", faulty)
        # test-contract: seam fact batches use the same transport call through their own import.
        monkeypatch.setattr(operation, "_exchange", faulty)
        for index, step in enumerate(steps):
            gate = threading.Event()
            busy = _WRITER.submit(gate.wait, hang_guard())
            try:
                _bystanders(run, f"before-{index}")
                step(run)
                _bystanders(run, f"after-{index}")
            finally:
                gate.set()
                busy.result(hang_guard())
            assert drain_capture(hang_guard())
        for task in run.writer_tasks:
            task.result(hang_guard())
        assert run.faults == [], "every armed publish fault fired"
        expected = dict(expected)
        outputs = collections.Counter({(terminal, reason): n for terminal, reason, n in expected.pop("outputs")})
        outputs["success", None] += 2 * len(steps)  # two bystander outputs per step
        expected["output_terminal_reason"] = sorted([(*key, n) for key, n in outputs.items()], key=repr)
        loss = _capture_loss(env)
        assert loss == expected, repr(loss)
        assert drain_capture(0) is True
        assert attempt_output._QUEUED.queued == 0, "every reserved byte was sent or dropped"
        for check in run.checks:
            check()
        for name, operation_id in run.operations.items():
            want = operations.get(name, _BYSTANDER)
            assert _fact_kinds(env.home, operation_id) == want, (name, _fact_kinds(env.home, operation_id))


def test_back_to_back_operations_queue_behind_a_busy_writer_without_loss(tmp_path) -> None:
    with _capture_env(tmp_path) as env:
        (env.telemetry_dir / "home-id").write_text("a" * 32 + "\n")
        # The ordered writer is still sending earlier work while seventeen short
        # operations open and finish back to back (one turn offers about six).
        gate = threading.Event()
        busy = _WRITER.submit(gate.wait, hang_guard())
        ids = []
        try:
            for _ in range(17):
                handle = env.recorder.begin_operation(Operation(Kind.MODEL), socket_path=env.socket_path)
                handle.decision(_retry())
                handle.finish(_success())
                ids.append(handle.operation_id)
        finally:
            gate.set()
            busy.result(hang_guard())
        assert drain_capture(hang_guard())
        loss = _capture_loss(env)
        with closing(sqlite3.connect(database_path(env.home))) as db:
            stored = dict(db.execute("SELECT operation_id, COUNT(*) FROM fact_records GROUP BY operation_id"))
        assert loss["capture_control_counts"] == {}, repr(loss)
        assert [stored.get(op) for op in ids] == [3] * 17, stored


def test_receiver_frees_link_admission_before_it_acknowledges(tmp_path, monkeypatch) -> None:
    from zeta.telemetry.receiver import capture

    # The ordered writer sends its next frame as soon as a link is acknowledged.
    # Hold the link's handler right after its ack until that next frame was served.
    linked, served, local = threading.Event(), threading.Event(), threading.local()
    serve_link, serve_output, ack = CaptureServer._serve_output_link, CaptureServer._serve_output, capture.send_json_frame

    def link(self, conn, packet) -> None:
        local.link = True
        try:
            serve_link(self, conn, packet)
        finally:
            local.link = False

    def output(self, conn, packet) -> None:
        try:
            serve_output(self, conn, packet)
        finally:
            if linked.is_set():
                served.set()

    def acknowledge(conn, frame_type, obj) -> None:
        ack(conn, frame_type, obj)
        if getattr(local, "link", False) and frame_type is FrameType.COMPLETE:
            linked.set()
            assert served.wait(hang_guard())

    # test-contract: seam widen the window between a link's ack and the end of its handler.
    monkeypatch.setattr(CaptureServer, "_serve_output_link", link)
    # test-contract: seam observe when the frame after the link has been served.
    monkeypatch.setattr(CaptureServer, "_serve_output", output)
    # test-contract: seam the receiver's ack call.
    monkeypatch.setattr(capture, "send_json_frame", acknowledge)
    with _capture_env(tmp_path) as env, ExitStack() as stack:
        (env.telemetry_dir / "home-id").write_text("a" * 32 + "\n")
        run = _Run(env, stack)
        first = run.output("first")
        first.observe("accepted", "reply")
        first.finish("success")
        first.link_transcript(_entry(1))
        second = run.output("second")
        second.observe("accepted", "next reply")
        second.finish("success")
        assert drain_capture(hang_guard())
        loss = _capture_loss(env)
        assert loss == {"output_terminal_reason": [("success", None, 2)], "capture_control_counts": {},
                        "capture_terminals": {}}, repr(loss)


def test_capture_after_the_writer_stops_counts_and_drops_without_raising(tmp_path, monkeypatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from zeta.session_incarnation import SessionOwner
    from zeta.telemetry.capture_client import CaptureFacts
    from zeta.telemetry.capture_sender import sender_for
    from zeta.telemetry.recorder import ObservationRecorder

    stopped = ThreadPoolExecutor(max_workers=1)
    stopped.shutdown()
    # test-contract: seam the writer as it is after interpreter-exit shutdown.
    monkeypatch.setattr(attempt_output, "_WRITER", stopped)
    recorder = ObservationRecorder(tmp_path, SessionOwner("session", "a" * 32))
    facts = CaptureFacts(
        method="POST", endpoint_class="messages", media_type="application/json", serializer_version="v2",
        wire_bytes=0, logical_owner_class="session", attempt_ordinal=0, group_id="call-1", kind="provider_attempt",
    )
    try:
        output = recorder.begin_attempt_output("late", facts)
        output.observe("accepted", "reply")
        output.finish("success")
    except RuntimeError as exc:
        pytest.fail(f"a late capture raised into the provider stream: {exc}")
    assert drain_capture(0), "a dropped output still holds its drain lane"
    assert sender_for(tmp_path)._live.counters == {"stopping": 1}
