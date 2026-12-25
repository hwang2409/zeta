"""Local CLI for mesh authority management and inspection."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from ..authority import (
    AuthorityPolicy,
    AuthorityRefusal,
    AutonomySource,
    TrustedRootPins,
    already_joined,
    join_lock,
    run_invite,
    run_join,
    setup_root,
)
from ..authority.autonomy_source import SOURCE_PATH
from ..authority.controller_policy import PolicyUnavailable, offline_command
from ..authority.distribution import DistributeResult, run_distribute
from ..authority.join import STATUS_GRANT_HINT, JoinLock, check_invite_preconditions
from ..storage_format import StorageFeature, StorageFormatError, feature_enabled, verify
from ._hidden_input import read_hidden_input

_MAX_ANSWER_BYTES = 64


def add_mesh_parser(commands):
    mesh = commands.add_parser("mesh", help="inspect or manage local mesh authority")
    actions = mesh.add_subparsers(dest="mesh_action", required=True)
    actions.add_parser("inspect")
    autonomy = actions.add_parser("autonomy", help="manage the local autonomy policy")
    activate = autonomy.add_subparsers(dest="autonomy_action", required=True).add_parser(
        "activate", help=f"sign and commit {SOURCE_PATH}",
        description=f"Sign and commit {SOURCE_PATH} (owner-only regular file, mode 0600).",
    )
    activate.add_argument("--expected-state-revision", required=True, type=int)
    controller = actions.add_parser("controller", help="manage offline trusted controller public keys")
    controller_actions = controller.add_subparsers(dest="controller_action", required=True)
    controller_actions.add_parser("list")
    for action in ("enroll", "rotate", "revoke"):
        command = controller_actions.add_parser(action)
        command.add_argument("--name", required=True)
        if action != "revoke":
            command.add_argument("--public-key", required=True, type=Path)
        if action != "enroll":
            command.add_argument("--expected-generation", required=True, type=int)
    receivers = actions.add_parser("status-receivers")
    rebuild = receivers.add_subparsers(dest="receiver_action", required=True).add_parser("rebuild")
    rebuild.add_argument("--expected", choices=("missing", "corrupt"), required=True)
    setup = actions.add_parser("setup-root", help="enroll a Secure Enclave root and bootstrap offline")
    setup.add_argument("--recovery-public-key", required=True, type=Path)
    bootstrap = actions.add_parser("bootstrap", help="pin a new verifier to externally verified roots")
    bootstrap.add_argument("--bundle", required=True, type=Path)
    bootstrap.add_argument("--operator-key-id", required=True, help="out-of-band operator key id")
    bootstrap.add_argument("--recovery-key-id", required=True, help="out-of-band recovery key id")
    bootstrap.add_argument("--expected-absent", required=True, action="store_true")
    recovery = actions.add_parser("recover", help="replace the operator root offline")
    recovery.add_argument("file", type=Path)
    certificate = actions.add_parser("certificate")
    install = certificate.add_subparsers(dest="certificate_action", required=True).add_parser("install")
    install.add_argument("file", type=Path)
    invite = actions.add_parser("invite", help="invite a device to join this mesh over the relay")
    invite.add_argument("--device", required=True, help="device id (also the device relay slug)")
    invite.add_argument("--project", required=True, help="project id for this device")
    invite.add_argument("--status-recipient", default=None, help="status recipient relay address (<machine>/<project>/<name>)")
    actions.add_parser("distribute", help="send issued device certificates and the current policy over the relay")
    join = actions.add_parser("join", help="join this device to a mesh using a pasted invite")
    join.add_argument("--renew", action="store_true", help="rotate device key and request a renewed certificate")


def _public_file(path: Path, limit: int) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise AuthorityRefusal("input_too_large")
    return data


async def _confirm_pairing(prompt: str) -> bool:
    sys.stderr.write(prompt)
    sys.stderr.flush()
    answer = await _read_answer() if sys.stdin.isatty() else await asyncio.to_thread(sys.stdin.readline)
    return answer.strip().lower() in {"y", "yes"}


async def _read_answer() -> str:
    """Read one short terminal line on the event loop, so one Ctrl-C cancels the wait (a thread read would not)."""
    loop = asyncio.get_running_loop()
    fd = sys.stdin.fileno()
    readable = asyncio.Event()
    data = bytearray()
    loop.add_reader(fd, readable.set)
    try:
        while b"\n" not in data and len(data) < _MAX_ANSWER_BYTES:
            readable.clear()
            await readable.wait()
            chunk = os.read(fd, _MAX_ANSWER_BYTES)
            if not chunk:
                break
            data += chunk
    finally:
        loop.remove_reader(fd)
    return data.split(b"\n", 1)[0].decode("utf-8", "replace")


def _invite(args, policy: AuthorityPolicy, home: Path) -> int:
    with join_lock(home) as lock:
        # Refuse a home that cannot invite before the operator types a secret.
        check_invite_preconditions(policy, device_id=args.device, project_id=args.project,
                                   status_recipient=args.status_recipient)
        # Secrets are read before the event loop: a reader thread would ignore Ctrl-C and leave echo off.
        token = read_hidden_input("relay enrollment token (press enter to skip if device is already enrolled): ")
        invite_result = asyncio.run(run_invite(
            policy,
            device_id=args.device,
            project_id=args.project,
            status_recipient=args.status_recipient,
            relay_token=token.strip() or None,
            emit_invite=_emit_line,
            confirm=_confirm_pairing,
            held_lock=lock,
        ))
        print("certificate sent", flush=True)
        _report_distribution(policy, held_lock=lock, skip_node=invite_result.node_address)
    print(
        f"next (on status recipient {invite_result.status_recipient}, a non-launcher session): "
        f"add {invite_result.authority_address} and {invite_result.node_address} "
        "to relay_assignment_senders (keep existing members in the full list), "
        f"then run `zeta mesh distribute` here: until {invite_result.authority_address} is listed, "
        "the recipient drops authority objects",
        flush=True,
    )
    return 0


def _activate(args, policy: AuthorityPolicy, home: Path) -> int:
    with join_lock(home) as lock:
        result = AutonomySource(policy).activate(args.expected_state_revision, held_lock=lock)
        print(json.dumps(asdict(result), sort_keys=True), flush=True)
        if feature_enabled(verify(home).writer_epoch, StorageFeature.MESH_DEVICE_ISSUER):
            _report_distribution(policy, held_lock=lock)
    return 0


def _report_distribution(policy: AuthorityPolicy, *, held_lock: JoinLock, skip_node: str | None = None) -> None:
    try:
        result = asyncio.run(run_distribute(policy, held_lock=held_lock, skip_node=skip_node))
    except AuthorityRefusal as exc:
        _emit_warning(f"distribute refused ({exc.code}); run `zeta mesh distribute` later")
        return
    if result.sent or result.pending:
        pending = f"; pending (rerun `zeta mesh distribute`): {', '.join(result.pending)}" if result.pending else ""
        _emit_warning(f"distributed {result.sent} authority object(s){pending}")
    _warn_policy_not_sent(result)


def _warn_policy_not_sent(result: DistributeResult) -> None:
    if not result.policy_sent:
        _emit_warning("head policy not cached (over 60 KiB or activated outside zeta mesh autonomy activate); "
                      "send it with mesh_activate_policy on each home")


def _join(args, policy: AuthorityPolicy, home: Path) -> int:
    # The node steps import the resident runtime; keep it out of every other mesh command.
    from ..mesh_status.node import NodeRefused, NodeSetupRequired, run_node

    with join_lock(home) as lock:
        join_result = None if args.renew else already_joined(policy, held_lock=lock)
        if join_result is None:
            invite = read_hidden_input("paste invite: ")
            join_result = asyncio.run(run_join(
                policy,
                invite=invite,
                renew=args.renew,
                emit_pairing_code=lambda code: _emit_line(f"pairing code: {code}"),
                emit_warning=_emit_warning,
                held_lock=lock,
            ))
        status = "already joined" if join_result.already_joined else "joined"
        print(
            f"{status} {join_result.device_id} ({join_result.project_id}); "
            f"certificate valid until {join_result.not_after}",
            flush=True,
        )
        try:
            return asyncio.run(run_node(home, join_result, emit=_emit_line))
        except NodeSetupRequired as exc:
            print(f"zeta mesh: setup_required {exc.reason}: {exc.action}", file=sys.stderr, flush=True)
            return 2
        except NodeRefused as exc:
            print(f"zeta mesh: {exc.code}: {exc.detail}", file=sys.stderr, flush=True)
            return 2


def _emit_line(text: str) -> None:
    print(text, flush=True)


def _emit_warning(text: str) -> None:
    print(f"zeta mesh: {text}", file=sys.stderr, flush=True)


def run_mesh(args, home: Path) -> int:
    policy = AuthorityPolicy(home)
    try:
        if args.mesh_action == "controller":
            result = offline_command(home, args.controller_action, credential_name=getattr(args, "name", None),
                                     public_key_file=getattr(args, "public_key", None),
                                     expected_generation=getattr(args, "expected_generation", None))
        elif args.mesh_action == "inspect":
            result = asdict(policy.inspect())
        elif args.mesh_action == "autonomy":
            return _activate(args, policy, home)
        elif args.mesh_action == "distribute":
            with join_lock(home) as lock:
                distributed = asyncio.run(run_distribute(policy, held_lock=lock))
            _warn_policy_not_sent(distributed)
            result = asdict(distributed)
        elif args.mesh_action == "status-receivers":
            from ..mesh_status.receiver import MeshStatusReceiver
            from ..storage_format import offline_home

            with offline_home(home) as (epoch, _):
                result = {"state": MeshStatusReceiver(home, epoch).rebuild(args.expected)}
        elif args.mesh_action == "setup-root":
            result = asdict(setup_root(policy, args.recovery_public_key))
        elif args.mesh_action == "bootstrap":
            pins = TrustedRootPins(args.operator_key_id, args.recovery_key_id)
            with policy._offline_setup(pins) as auth:
                result = asdict(policy.bootstrap_inactive(_public_file(args.bundle, 4 << 20), pins, auth))
        elif args.mesh_action == "recover":
            with policy._offline_setup() as auth:
                result = asdict(policy.recover_offline(_public_file(args.file, 32 << 10), auth))
        elif args.mesh_action == "invite":
            return _invite(args, policy, home)
        elif args.mesh_action == "join":
            return _join(args, policy, home)
        else:
            result = {"certificate_id": policy.install_certificate(_public_file(args.file, 64 << 10))}
    except AuthorityRefusal as exc:
        if exc.code == "autonomy_source_unavailable":
            detail = f": {SOURCE_PATH} must be a single-link, owner-only regular file (mode 0600)"
        elif exc.code == "status_grant_missing":
            detail = f": add grant once in {SOURCE_PATH}: {STATUS_GRANT_HINT}"
        elif exc.code == "status_recipient_required":
            detail = ": pass --status-recipient <machine>/<project>/<name>"
        else:
            detail = ""
        print(f"zeta mesh: {exc.code}{detail}", file=sys.stderr)
        return 2
    except PolicyUnavailable:
        print("zeta mesh: trusted_controller_unavailable", file=sys.stderr)
        return 2
    except (OSError, ValueError, StorageFormatError):
        print("zeta mesh: offline_home_or_input_unavailable", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0
