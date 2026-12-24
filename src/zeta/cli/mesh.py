"""Offline-only CLI for pinned public mesh trust and inspection."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from ..authority import AuthorityPolicy, AuthorityRefusal, TrustedRootPins
from ..storage_format import StorageFormatError


def add_mesh_parser(commands):
    mesh = commands.add_parser("mesh", help="inspect or import offline mesh public authority")
    actions = mesh.add_subparsers(dest="mesh_action", required=True)
    actions.add_parser("inspect")
    receivers = actions.add_parser("status-receivers")
    rebuild = receivers.add_subparsers(dest="receiver_action", required=True).add_parser("rebuild")
    rebuild.add_argument("--expected", choices=("missing", "corrupt"), required=True)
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
    install.add_argument("--expected-state-revision", required=True, type=int)


def _public_file(path: Path, limit: int) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise AuthorityRefusal("input_too_large")
    return data


def run_mesh(args, home: Path) -> int:
    policy = AuthorityPolicy(home)
    try:
        if args.mesh_action == "inspect":
            result = asdict(policy.inspect())
        elif args.mesh_action == "status-receivers":
            from ..mesh_status.receiver import MeshStatusReceiver
            from ..storage_format import offline_home

            with offline_home(home) as (epoch, _):
                result = {"state": MeshStatusReceiver(home, epoch).rebuild(args.expected)}
        elif args.mesh_action == "bootstrap":
            pins = TrustedRootPins(args.operator_key_id, args.recovery_key_id)
            with policy._offline_setup(pins) as auth:
                result = asdict(policy.bootstrap_inactive(_public_file(args.bundle, 4 << 20), pins, auth))
        elif args.mesh_action == "recover":
            with policy._offline_setup() as auth:
                result = asdict(policy.recover_offline(_public_file(args.file, 32 << 10), auth))
        else:
            with policy._offline_setup() as auth:
                result = {"certificate_id": policy.install_certificate(_public_file(args.file, 64 << 10),
                                                                        args.expected_state_revision, auth)}
    except AuthorityRefusal as exc:
        print(f"zeta mesh: {exc.code}", file=sys.stderr)
        return 2
    except (OSError, ValueError, StorageFormatError):
        print("zeta mesh: offline_home_or_input_unavailable", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0
