"""Internal PR1 contracts; tests do not enroll, dispatch, or launch a node."""

import hashlib
import os
from dataclasses import replace

import pytest

from zeta.authority.policy import Admission, AuthorityTarget
from zeta.authority.wire import canonical
from zeta.config.tool_policy import ToolPolicy
from zeta.core.session_operation import InitialSessionSettings, OperationIdentity
from zeta.core.session_operation.transaction import PreparedInitialSession
from zeta.core.session_tree_budget.ledger import BudgetLimits
from zeta.orchestrator_launcher.policy import (
    PolicyRefusal,
    load_node_config,
    parse_node_config,
    require_launch_grant,
)
from zeta.orchestrator_launcher.request import InvalidRequest, decode_request
from zeta.orchestrator_launcher.state import (
    ControlReplay,
    ControlResult,
    Failure,
    Lifecycle,
    Publication,
    ReceiptJoin,
    ReservationIdentity,
    State,
    TransitionRefused,
    derive_relay_address,
)
from zeta.project_inbox import BODY_SPILL_BYTES

PROJECT = "p_0123456789abcdef0123456789abcdef"
SPAWN = {
    "version": 1, "action": "spawn", "operation_id": "front:é", "project_id": PROJECT,
    "launcher_id": "dev", "profile_id": "planner", "model": None,
    "workspace": {"kind": "project_root"}, "initial_work": None, "notify_on_complete": False,
}
CONFIG = f'''
version = 1
device_id = "dev"
max_active_launches = 1
[launchers.dev]
kind = "tmux"
profile_ids = ["planner"]
executable = "/usr/bin/tmux"
zeta_executable = "/usr/bin/zeta"
tmux_socket = "/var/tmp/slice5.sock"
tmux_session = "dev"
[profiles.planner]
projects = ["{PROJECT}"]
provider = "codex"
default_model = "codec"
models = ["codec"]
approval_mode = "deny"
tool_deny = ["bash"]
request_limit = 9
token_limit = 100
provider_turn_limit = 5
registered_subdirs = ["docs"]
'''.encode()


def spawn(**changes):
    return decode_request(canonical(SPAWN | changes))


def control(action, revision):
    return decode_request(canonical({
        "version": 1, "action": action, "operation_id": "control:1", "project_id": PROJECT,
        "spawn_operation_id": SPAWN["operation_id"], "expected_revision": revision,
        "reason": "operator_requested",
    }))


def test_request_identity_domains_and_session_owned_address():
    request = spawn()
    spawn_digest = hashlib.sha256(b"zeta.orchestrator.spawn.operation-id.v1\0front:\xc3\xa9").hexdigest()
    assert request.identity.operation_digest == spawn_digest
    wire_without_id = (
        b'{"action":"spawn","initial_work":null,"launcher_id":"dev","model":null,'
        b'"notify_on_complete":false,"profile_id":"planner",'
        b'"project_id":"p_0123456789abcdef0123456789abcdef","version":1,'
        b'"workspace":{"kind":"project_root"}}'
    )
    assert request.identity.request_digest == hashlib.sha256(
        b"zeta.orchestrator.spawn.request.v1\0" + wire_without_id,
    ).hexdigest()
    assert control("stop", 1).spawn_operation_digest == spawn_digest
    assert control("stop", 1).identity.operation_digest == hashlib.sha256(
        b"zeta.orchestrator.control.operation-id.v1\0stop\0control:1",
    ).hexdigest()
    assert control("stop", 1).identity != control("restart", 1).identity
    changed = spawn(notify_on_complete=True)
    assert changed.identity.operation_digest == request.identity.operation_digest
    assert changed.identity.request_digest != request.identity.request_digest
    identity = OperationIdentity.from_wire(request.operation_id, {})
    assert derive_relay_address("dev-1", PROJECT, identity) == f"dev-1/{PROJECT}/{identity.session_id}"
    with pytest.raises(TransitionRefused, match="state_unavailable"):
        derive_relay_address("other/path", PROJECT, identity)


@pytest.mark.parametrize("changes", [
    {"version": True}, {"version": 2}, {"project_id": "my-local-path"}, {"cwd": "/tmp"},
    {"operation_id": "💡" * 33}, {"launcher_id": "--option"}, {"model": "é" * 129},
    {"notify_on_complete": 1}, {"action": "status"}, {"workspace": {"kind": "project_root", "path": "/tmp"}},
    {"workspace": {"kind": "worktree", "name": "../bad", "base": "main", "branch": "x"}},
    {"workspace": {"kind": "worktree", "name": "clean", "base": "main"}},
    {"initial_work": {"kind": "reply", "title": "task", "body": "body"}},
    {"initial_work": {"kind": "change_request", "title": "a" * 201, "body": "body"}},
])
def test_closed_spawn_shape(changes):
    with pytest.raises(InvalidRequest, match="invalid orchestrator request"):
        spawn(**changes)


@pytest.mark.parametrize("path", ["/tmp", "docs/..", "docs/./x", "docs\\x", "docs//x", "docs/", "a\x85b", "/".join("a" * 17)])
def test_subdir_lexical_escapes_refused(path):
    with pytest.raises(InvalidRequest):
        spawn(workspace={"kind": "registered_subdir", "path": path})


def test_canonical_carrier_rejects_input_before_any_execution():
    valid = canonical(SPAWN)
    for malformed in (
        valid + b"\n", b'{"action":"spawn",' + valid[1:], valid.replace(b'"version":1', b'"version":1.0'),
        valid.replace("é".encode(), b"\\u00e9"), valid.replace("é".encode(), b"\\ud800"),
        b"[" * 4000 + b"]" * 4000, b" " * (BODY_SPILL_BYTES + 1),
        canonical({k: v for k, v in SPAWN.items() if k != "model"}),
    ):
        with pytest.raises(InvalidRequest):
            decode_request(malformed)
    for value in (0, -1, True, 2**63):
        with pytest.raises(InvalidRequest):
            control("stop", value)
    assert spawn(initial_work={"kind": "change_request", "title": "空", "body": ""}).initial_work.body == ""


def test_local_policy_can_only_narrow_models_tools_budget_and_approval(tmp_path):
    config = parse_node_config(CONFIG, device_id="dev")
    with pytest.raises(PolicyRefusal, match="policy_refused"):
        config.select(spawn(model="not-local"))
    with pytest.raises(PolicyRefusal, match="policy_refused"):
        config.select(spawn(workspace={"kind": "registered_subdir", "path": "src"}))
    with pytest.raises(PolicyRefusal, match="launcher_unavailable"):
        parse_node_config(CONFIG, device_id="another-device")
    prepared = PreparedInitialSession(
        InitialSessionSettings("codex", "codec", str(tmp_path), "ask", BudgetLimits(6, 120, 9)),
        project_id=PROJECT, tool_allow=("read", "bash"),
    )
    request = spawn(workspace={"kind": "registered_subdir", "path": "docs"})
    selected = config.select(request)
    with pytest.raises(PolicyRefusal, match="policy_refused"):
        selected.narrow(replace(prepared, project_id=None), signed_budget=BudgetLimits(7, 40, 3))
    narrowed = selected.narrow(prepared, signed_budget=BudgetLimits(7, 40, 3))
    assert narrowed.settings.approval_mode == "deny"
    assert narrowed.settings.session_tree_budget == BudgetLimits(6, 40, 3)
    assert narrowed.tool_deny == ("bash",)
    assert ToolPolicy.create(narrowed.tool_allow, narrowed.tool_deny).allows("read")
    deny_all = parse_node_config(CONFIG + b'tool_allow = []\n', device_id="dev")
    assert deny_all.digest != config.digest
    assert deny_all.select(request).narrow(prepared, signed_budget=BudgetLimits(7, 40, 3)).tool_allow_layers[-1] == ()
    assert parse_node_config(CONFIG + b'# ignored comment\n', device_id="dev").digest == config.digest
    for invalid in (b'command = "zeta"\n', b'tool_allow = [23]\n', b'tool_deny = []\n'):
        with pytest.raises(PolicyRefusal):
            parse_node_config(CONFIG + invalid, device_id="dev")


def test_local_config_caps_active_processes():
    assert parse_node_config(CONFIG.replace(b"launches = 1", b"launches = 32"), device_id="dev").max_active_launches == 32
    with pytest.raises(PolicyRefusal, match="^launcher_unavailable$"):
        parse_node_config(CONFIG.replace(b"launches = 1", b"launches = 33"), device_id="dev")


@pytest.mark.platform
def test_local_config_read_refuses_bad_modes_links_fifo_and_absence(tmp_path):
    mesh = tmp_path / "mesh"
    mesh.mkdir(mode=0o700)
    path = mesh / "node-launchers.toml"
    root = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(PolicyRefusal):
            load_node_config(root, device_id="dev")
        assert not path.exists()
        path.write_bytes(CONFIG)
        path.chmod(0o644)
        with pytest.raises(PolicyRefusal):
            load_node_config(root, device_id="dev")
        path.chmod(0o600)
        assert load_node_config(root, device_id="dev").device_id == "dev"
        alt = mesh / "other"
        os.link(path, alt)
        with pytest.raises(PolicyRefusal):
            load_node_config(root, device_id="dev")
        path.unlink()
        path.symlink_to(alt)
        with pytest.raises(PolicyRefusal):
            load_node_config(root, device_id="dev")
        path.unlink()
        os.mkfifo(path, 0o600)
        with pytest.raises(PolicyRefusal):
            load_node_config(root, device_id="dev")
    finally:
        os.close(root)


@pytest.mark.parametrize("action", ["spawn", "stop", "restart"])
def test_launcher_actions_share_exact_work_request_grant(action):
    target = AuthorityTarget("dev", PROJECT, "a" * 32)
    admission = Admission("permit", "policy_allowed", "r", "front_door", "agent_delegated", 1, {}, "peer")
    request = spawn() if action == "spawn" else control(action, 1)
    args = {"admission": admission, "capability": "work.request", "signed_target": target,
            "local_target": target}
    require_launch_grant(request, **args)
    for variant in (
        {"admission": replace(admission, principal="device")}, {"admission": replace(admission, result="deny")},
        {"admission": replace(admission, authority="operator_originated")},
        {"admission": replace(admission, authority="operator")},
        {"signed_target": replace(target, device_id="work")}, {"signed_target": replace(target, session_id="b" * 32)},
        {"capability": "peer.request"},
    ):
        with pytest.raises(PolicyRefusal, match="policy_refused"):
            require_launch_grant(request, **(args | variant))


def process_ready(*, initial_work):
    row = Lifecycle.reserve(initial_work=initial_work)
    for state in (State.SESSION_READY, State.STARTING, State.PROCESS_READY):
        row = row.advance(row.revision, state)
    return row


def test_publication_gate_goes_from_reservation_to_committed_before_ready():
    row = process_ready(initial_work=True)
    with pytest.raises(TransitionRefused, match="operation_busy"):
        row.advance(row.revision, State.READY)
    in_flight = row.publication_started(row.revision)
    with pytest.raises(TransitionRefused, match="revision_conflict"):
        in_flight.publication_committed(row.revision)
    with pytest.raises(TransitionRefused, match="operation_busy"):
        in_flight.advance(in_flight.revision, State.READY)
    committed = in_flight.publication_committed(in_flight.revision)
    ready = committed.advance(committed.revision, State.READY)
    assert ready.publication is Publication.COMMITTED
    assert ready.generation == 1


def test_retire_keeps_prior_readiness_separate_from_unpublished_work():
    row = process_ready(initial_work=True)
    terminal = row.advance(row.revision, State.CRASHED, failure=Failure.PROCESS_EXITED)
    with pytest.raises(TransitionRefused, match="state_unavailable"):
        terminal.retire(terminal.revision, process_and_lease_absent=True, initial_work_absent=False)
    retiring, outcome = terminal.retire(terminal.revision, process_and_lease_absent=True, initial_work_absent=True)
    assert (outcome, retiring.was_ready, retiring.generation) == ("never_published", True, 1)


def test_stop_and_restart_require_revision_and_positive_runtime_evidence():
    row = process_ready(initial_work=False)
    ready = row.advance(row.revision, State.READY)
    with pytest.raises(TransitionRefused, match="revision_conflict"):
        ready.begin_control(control("stop", row.revision), quiescent=True)
    stop = control("stop", ready.revision)
    with pytest.raises(TransitionRefused, match="not_quiescent"):
        ready.begin_control(stop)
    stopping = ready.begin_control(stop, quiescent=True)
    timeout = stopping.finish_stop(stopping.revision, process_and_lease_absent=False)
    assert timeout.state is State.STOPPING and timeout.failure is Failure.STOP_TIMEOUT
    stopped = timeout.finish_stop(timeout.revision, process_and_lease_absent=True)
    with pytest.raises(TransitionRefused, match="already_stopped"):
        stopped.begin_control(control("stop", stopped.revision))
    restart = control("restart", stopped.revision)
    with pytest.raises(TransitionRefused, match="state_unavailable"):
        stopped.begin_control(restart)
    restarted = stopped.begin_control(restart, old_process_and_lease_absent=True)
    assert (restarted.state, restarted.generation, restarted.publication) == (State.STARTING, 2, Publication.NONE)


def test_control_replay_preserves_exact_result_and_refuses_changed_receipt_or_request():
    outer = ReceiptJoin("sha256:" + "a" * 64, "b" * 64, "sha256:" + "c" * 64, "d" * 64, "e" * 32, "f" * 64)
    identity = ReservationIdentity(control("stop", 5).identity, outer)
    result = ControlResult("stop", 7, 1, "stopped")
    replay = ControlReplay(identity, result)
    assert replay.exact_result(identity) == result
    for changed in (replace(identity, request=control("stop", 6).identity),
                    replace(identity, outer=replace(outer, carrier_id="a" * 32))):
        with pytest.raises(TransitionRefused, match="operation_conflict"):
            replay.exact_result(changed)
    with pytest.raises(ValueError, match="invalid control result"):
        ControlResult("stop", 7, 1, "ready")


@pytest.mark.platform
def test_durable_spawn_start_fences_retries_and_caps(tmp_path):
    from zeta.authority import AuthorityRefusal
    from zeta.orchestrator_launcher.adapter import StartTicket, TmuxProcessProof
    from zeta.orchestrator_launcher.reservation import SpawnReservation
    from zeta.storage_format import advance

    advance(tmp_path, expected_epoch=0, target_epoch=30)
    config = parse_node_config(CONFIG, device_id="dev")
    join = ReceiptJoin("sha256:" + "a" * 64, "a" * 64, "sha256:" + "b" * 64,
                       "c" * 64, "d" * 32, "e" * 64)
    spawn = decode_request(canonical(SPAWN))
    target = {"slug": "dev", "node_session": "f" * 32}
    owner = SpawnReservation.reserve(tmp_path, config, spawn, join, **target)
    expected = OperationIdentity.from_wire(spawn.operation_id, {})
    assert owner.snapshot()["session_id"] == expected.session_id
    assert owner.snapshot()["relay_address"] == f"dev/{PROJECT}/{expected.session_id}"
    with pytest.raises(TransitionRefused, match="^operation_conflict$"):
        changed = decode_request(canonical(SPAWN | {"notify_on_complete": True}))
        SpawnReservation.reserve(tmp_path, config, changed, join, **target)
    owner.advance(1, State.SESSION_READY)
    start = owner.advance(2, State.STARTING, max_active=config.max_active_launches)
    with pytest.raises(TransitionRefused, match="^revision_conflict$"):
        owner.advance(2, State.STARTING, max_active=config.max_active_launches)
    second = decode_request(canonical(SPAWN | {"operation_id": "second"}))
    other_join = replace(join, receipt_id="sha256:" + "1" * 64, operation_key_digest="1" * 64,
                         carrier_id="2" * 32)
    other = SpawnReservation.reserve(tmp_path, config, second, other_join, **target)
    other.advance(1, State.SESSION_READY)
    with pytest.raises(AuthorityRefusal, match="^launcher_unavailable$"):
        other.advance(2, State.STARTING, max_active=config.max_active_launches)
    assert other.snapshot()["lifecycle"]["state"] == "session_ready"
    proof = TmuxProcessProof(123, "42:23", "a" * 32, start.generation, "@1")
    ticket = StartTicket(spawn.identity.operation_digest, start.generation)
    owner.commit(ticket, proof)
    reopened = SpawnReservation.reserve(tmp_path, config, spawn, join, **target)
    with pytest.raises(AuthorityRefusal, match="^effect_conflict$"):
        reopened.commit(ticket, proof)
    assert reopened.snapshot()["process"]["execution_epoch"] == proof.execution_epoch
    assert reopened.advance(start.revision + 1, State.PROCESS_READY).was_ready
