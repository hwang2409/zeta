"""Local CLI for mesh authority management and inspection."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from ..authority import (
    AuthorityPolicy,
    AuthorityRefusal,
    AutonomySource,
    TrustedRootPins,
    setup_root,
)
from ..authority.autonomy_source import SOURCE_PATH
from ..authority.controller_policy import PolicyUnavailable, offline_command
from ..storage_format import StorageFormatError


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


def _public_file(path: Path, limit: int) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise AuthorityRefusal("input_too_large")
    return data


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
            result = asdict(AutonomySource(policy).activate(args.expected_state_revision))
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
        else:
            result = {"certificate_id": policy.install_certificate(_public_file(args.file, 64 << 10))}
    except AuthorityRefusal as exc:
        source_detail = f": {SOURCE_PATH} must be a single-link, owner-only regular file (mode 0600)" if (
            exc.code == "autonomy_source_unavailable"
        ) else ""
        print(f"zeta mesh: {exc.code}{source_detail}", file=sys.stderr)
        return 2
    except PolicyUnavailable:
        print("zeta mesh: trusted_controller_unavailable", file=sys.stderr)
        return 2
    except (OSError, ValueError, StorageFormatError):
        print("zeta mesh: offline_home_or_input_unavailable", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0
