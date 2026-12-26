"""Standalone relay enrollment; no session is joined by this command."""
from __future__ import annotations

import argparse


def add_relay_parser(commands: argparse._SubParsersAction) -> None:
    relay = commands.add_parser("relay", help="enroll this machine in a relay")
    enroll = relay.add_subparsers(dest="relay_action", required=True).add_parser(
        "enroll", description="read the enrollment token from a hidden prompt or from one line on stdin"
    )
    enroll.add_argument("--server", required=True, help="relay https origin")
    enroll.add_argument("--machine", required=True, help="machine slug")
    enroll.add_argument("--replace", action="store_true", help="replace the stored machine credential")
    enroll.set_defaults(relay_handler=_enroll)


def _enroll(args: argparse.Namespace) -> int:
    import asyncio
    import sys
    import warnings
    from getpass import GetPassWarning, getpass

    from ..core.session import env_home
    from ..relay.client import (
        RelayError,
        RelayProtocolError,
        RelayTransportError,
        exchange_enrollment,
    )
    from ..relay.credential import (
        CredentialError,
        load_credential,
        require_safe_credential,
        save_credential,
        validate_origin,
    )

    home = env_home()
    try:
        validate_origin(args.server)
        # Check before the exchange so an unsafe credential does not use up the token.
        if args.replace:
            require_safe_credential(home)
        elif load_credential(home) is not None:
            raise CredentialError("relay credential already exists; use --replace to replace it")
        if sys.stdin.isatty():
            with warnings.catch_warnings():
                # Fail rather than let getpass fall back to echoed input.
                warnings.simplefilter("error", GetPassWarning)
                token = getpass("relay enrollment token: ")
        else:
            token = sys.stdin.readline()
        token = token.strip()
        if not token:
            raise CredentialError("relay enrollment token is missing")
        credential = asyncio.run(exchange_enrollment(args.server, args.machine, token))
        path = save_credential(home, credential, replace=args.replace)
    except RelayError as exc:
        if exc.status == 409 and exc.code == "machine_slug_in_use":
            message = "slug belongs to a live machine; revoke it on /relay first or choose another slug"
        elif exc.status == 401:
            message = "token invalid, expired, or used"
        else:
            message = str(exc)
    except (CredentialError, RelayProtocolError, RelayTransportError) as exc:
        message = str(exc)
    except (EOFError, GetPassWarning, OSError, UnicodeError):
        message = "cannot read relay enrollment token"
    else:
        print(f"enrolled {credential.slug} ({credential.machine_id}); credential saved to {path}")
        return 0
    print(f"zeta relay enroll: {message}", file=sys.stderr)
    return 1
