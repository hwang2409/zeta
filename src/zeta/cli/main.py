"""Command-line entry point for zeta."""

from __future__ import annotations

import argparse
import asyncio
import copy
import errno
import json
import os
import sys
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from ..config.tool_policy import parse_tool_patterns
from ..core.commands.completion import completion_script
from ..core.gc_policy import freeze_heap_at_exit
from ..core.session import SessionError, account_home, env_home
from ..models.catalog import PROVIDERS, REMOVED_PROVIDER_ERROR
from ..remote.update import add_remote_parser, run_remote_update
from ..storage_format import (
    StorageFeature,
    StorageFormatError,
    feature_enabled,
)
from ..upgrade.host import park_finished
from ..upgrade.lifecycle import RecoveryRequired
from ..upgrade.pane import restart_argv
from .relay import add_relay_parser
from .resident import add_resident_parser
from .retention import create_tui_app
from .storage_format import add_storage_format_parser
from .upgrade.command import add_upgrade_parser

if TYPE_CHECKING:
    import httpx

    from ..accounts import AccountId, AccountStore
    from ..oauth import OAuthTokens


def __getattr__(name: str) -> object:
    # Keep existing test patch seams without importing command dependencies at startup.
    if name == "httpx":
        import httpx

        return httpx
    if name == "credential_store":
        from ..providers.factory import credential_store

        return credential_store
    if name == "run_login":
        from ..core.login_flow import run_login

        return run_login
    if name == "patch_stdout":
        from prompt_toolkit.patch_stdout import patch_stdout

        return patch_stdout
    if name == "TerminalRenderError":
        from ..tui.errors import TerminalRenderError

        return TerminalRenderError
    if name == "OAUTH_REFRESH_TIMEOUT_SECONDS":
        from ..oauth import OAUTH_REFRESH_TIMEOUT_SECONDS

        return OAUTH_REFRESH_TIMEOUT_SECONDS
    raise AttributeError(name)


def _tool_patterns_arg(value: str) -> str:
    try:
        parse_tool_patterns(value, field="tool patterns")
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


class _RemovedCompactionAction(argparse.Action):
    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | None,
        option_string: str | None = None,
    ) -> None:
        del namespace, values, option_string
        parser.error("summary compaction mode was removed; eviction is always used")


class _ArgumentParser(argparse.ArgumentParser):
    """Parse the ``mcp add --`` command tail independently of argparse internals."""

    def parse_args(
        self,
        args: list[str] | None = None,
        namespace: argparse.Namespace | None = None,
    ) -> argparse.Namespace:
        argv = list(sys.argv[1:] if args is None else args)
        server_command: list[str] | None = None
        option_actions = {
            option: action
            for action in self._actions
            for option in action.option_strings
        }
        index = 0
        while index < len(argv):
            token = argv[index]
            if token == "--" or not token.startswith("-"):
                break
            option, equals, _ = token.partition("=")
            has_value = bool(equals)
            action = option_actions.get(option)
            if action is None:
                break
            nargs = action.nargs
            if nargs in (None, 1):
                if not has_value:
                    index += 1
            elif nargs == 0:
                if has_value:
                    break
            elif nargs == "?":
                if (
                    not has_value
                    and index + 1 < len(argv)
                    and not argv[index + 1].startswith("-")
                ):
                    index += 1
            else:
                break
            index += 1
        mcp_index = (
            index
            if index + 1 < len(argv) and argv[index : index + 2] == ["mcp", "add"]
            else None
        )
        try:
            separator = (
                argv.index("--", mcp_index + 2) if mcp_index is not None else None
            )
        except ValueError:
            separator = None
        if separator is not None:
            server_command = argv[separator + 1 :]
            del argv[separator:]
        parsed, extras = super().parse_known_args(argv, namespace)
        if extras:
            if getattr(parsed, "command", None) == "decisions":
                # A misquoted --question can leave private text in argv extras.
                self.error("unexpected arguments for decisions; see zeta decisions --help")
            self.error(f"unrecognized arguments: {' '.join(extras)}")
        if server_command is not None:
            parsed.server_command = server_command
        return parsed


def _provider_name(value: str) -> str:
    if value == "fake":
        raise argparse.ArgumentTypeError(REMOVED_PROVIDER_ERROR)
    if value not in PROVIDERS:
        raise argparse.ArgumentTypeError(
            f"invalid provider {value!r}; choose claude, codex, ollama or openai"
        )
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        description="chat with the zeta harness",
        epilog="install shell completion with: zeta completion zsh > ~/.zsh/completions/_zeta",
    )
    parser.add_argument(
        "--provider",
        type=_provider_name,
        choices=sorted(PROVIDERS),
        help="completion provider",
    )
    parser.add_argument("--model", help="provider model override")
    parser.add_argument("--profile", help="agent profile for a new session")
    parser.add_argument("--model-class", help="model class for a new session")
    session_group = parser.add_mutually_exclusive_group()
    session_group.add_argument(
        "--continue",
        "-c",
        dest="continue_session",
        action="store_true",
        help="resume the most recent session in this directory",
    )
    session_group.add_argument(
        "--resume",
        nargs="?",
        const="",
        help="resume a session by id, or choose one from the recent-session picker",
    )
    session_group.add_argument(
        "--role",
        metavar="NAME",
        help="host a durable role by name ([a-z][a-z0-9-]*, up to 64 characters) or 32-hex id; take it over if releasable",
    )
    session_group.add_argument(
        "--no-session",
        dest="no_session",
        action="store_true",
        help="run one ephemeral session; nothing is written to the sessions store",
    )
    parser.add_argument(
        "--new", action="store_true",
        help="with --role: start the role on a fresh root that inherits its children, lanes and attention. "
        "--new is not idempotent: a replay after a lane commit returns role_conflict",
    )
    parser.add_argument(
        "--force-provider",
        action="store_true",
        help="allow provider or model overrides during resume",
    )
    parser.add_argument("--verbose", action="store_true", help="show raw stream events")
    parser.add_argument(
        "--yolo",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "set default tool approval to allow; --no-yolo sets it to ask; "
            "explicit approval rules still apply"
        ),
    )
    parser.add_argument(
        "--auto-memory",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="automatically reconcile durable project memory (default: on)",
    )
    parser.add_argument(
        "--token-budget",
        type=int,
        default=None,
        help="override the compaction/context token budget for this run",
    )
    parser.add_argument(
        "--compaction",
        nargs="?",
        action=_RemovedCompactionAction,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--tools",
        metavar="PATTERN,...",
        type=_tool_patterns_arg,
        help=(
            "trusted override: replace settings allowlists and advertise only "
            "matching tool names or name(action) selectors"
        ),
    )
    parser.add_argument(
        "--disallowed-tools",
        metavar="PATTERN,...",
        type=_tool_patterns_arg,
        help=(
            "trusted override: replace the settings denylist and omit matching "
            "tool names or name(action) selectors"
        ),
    )
    parser.add_argument(
        "--require-tools",
        action="store_true",
        help=(
            "fail headless startup when an exact --tools name or "
            "name(action) capability is unavailable"
        ),
    )
    parser.add_argument(
        "--allow-hooks",
        action="store_true",
        default=None,
        help=(
            "run trusted global command hooks even when a tool allowlist is active "
            "or the bash tool is denied"
        ),
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="cap the assistant's tool-use loop turns per user message",
    )
    parser.add_argument(
        "-p",
        "--print",
        dest="prompt",
        metavar="PROMPT",
        default=None,
        help=(
            "run one turn without the TUI: print the final assistant text "
            "and exit; combine with --format json to emit a JSONL event stream"
        ),
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="headless output format (text or json); requires --print",
    )
    parser.add_argument(
        "--system-prompt",
        dest="system_prompt",
        metavar="TEXT-OR-@FILE",
        default=None,
        help=(
            "replace the base system prompt (~/.zeta/AGENTS.md and walked AGENTS.md); "
            "pass @path to load from a file. Overrides ~/.zeta/SYSTEM.md and "
            "drops any --append-system-prompt for this session"
        ),
    )
    parser.add_argument(
        "--append-system-prompt",
        dest="append_system_prompt",
        metavar="TEXT-OR-@FILE",
        default=None,
        help=(
            "append text after the default system prompt; pass @path to load "
            "from a file. Overrides ~/.zeta/APPEND_SYSTEM.md. Ignored when "
            "--system-prompt is set"
        ),
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    bridge_parser = commands.add_parser("__remote_bridge")
    bridge_parser.set_defaults(_hidden=True)
    bridge_parser.add_argument("bridge_action", choices=("list", "attach"))
    bridge_parser.add_argument("descriptor", nargs="?")
    proxy = commands.add_parser(
        "subscription-proxy", help="run the local subscription proxy",
        epilog="Codex: zeta subscription-proxy codex --account codex:<name> -- [USER_ARGS]",
    )
    proxy.add_argument("--port", type=int, default=0, metavar="PORT")

    login_parser = commands.add_parser(
        "login", help="log in to a named provider account",
    )
    login_parser.add_argument(
        "provider",
        choices=("anthropic", "codex", "openai"),
        nargs="?",
        default="anthropic",
    )
    login_parser.add_argument("--account")
    login_parser.add_argument("--replace", action="store_true")
    login_parser.add_argument("--profile", help="OpenAI endpoint profile for login")
    login_parser.add_argument("--paste", action="store_true", help="import an API key without echo")
    accounts_parser = commands.add_parser(
        "accounts", help="manage named provider accounts",
    )
    accounts_parser.add_argument(
        "action",
        nargs="?",
        choices=("default", "login", "logout", "refresh", "rename", "status"),
    )
    accounts_parser.add_argument("account", nargs="?")
    accounts_parser.add_argument("new_label", nargs="?")
    accounts_parser.add_argument("--json", action="store_true")
    accounts_parser.add_argument(
        "--refresh", dest="status_refresh", action="store_true"
    )
    accounts_parser.add_argument("--replace", action="store_true")
    accounts_parser.add_argument("--profile")
    accounts_parser.add_argument("--paste", action="store_true")
    from .decisions import add_subcommand as _add_decisions_subcommand
    from .fleet import add_subcommand as _add_fleet_subcommand
    from .inbox import add_subcommand as _add_inbox_subcommand
    from .project import add_subcommand as _add_project_subcommand
    from .session import add_subcommand as _add_session_subcommand
    from .usage import add_subcommand as _add_usage_subcommand
    from .web import add_subcommand as _add_web_subcommand

    _add_session_subcommand(commands)
    _add_project_subcommand(commands)
    _add_inbox_subcommand(commands)
    _add_decisions_subcommand(commands)
    _add_fleet_subcommand(commands)
    _add_usage_subcommand(commands)
    _add_web_subcommand(commands)

    otel = commands.add_parser("otel", help="OpenTelemetry tools")
    otel_commands = otel.add_subparsers(dest="otel_action", required=True)
    otel_receiver = otel_commands.add_parser("receiver", help="run the built-in OTLP receiver at http://127.0.0.1:4323/v1/traces")
    otel_receiver.add_argument(
        "--idle-exit",
        action="store_true",
        help="exit after 15 minutes with no OTLP ingest and no /health request (zeta passes this when it starts the receiver; without it, the receiver runs until stopped)",
    )

    otel_commands.add_parser("reclaim", help="compact this home's telemetry database while its receiver is stopped")

    mcp = commands.add_parser("mcp", help="manage MCP servers")
    mcp_commands = mcp.add_subparsers(dest="mcp_action", required=True)
    add = mcp_commands.add_parser("add")
    add.add_argument("name")
    add.add_argument("--scope", choices=("user", "project"), default="user")
    add.add_argument("--url")
    add.add_argument("--oauth", action="store_true")
    add.add_argument("--env", action="append", default=[])
    add.add_argument("--header", action="append", default=[])
    add.add_argument("server_command", nargs="*")
    listing = mcp_commands.add_parser("list")
    listing.add_argument(
        "--scope", choices=("user", "project", "effective"), default="effective"
    )
    listing.add_argument("--json", action="store_true")
    show = mcp_commands.add_parser("show")
    show.add_argument("name")
    show.add_argument(
        "--scope", choices=("user", "project", "effective"), default="effective"
    )
    show.add_argument("--json", action="store_true")
    for action in ("remove", "enable", "disable", "trust", "untrust"):
        sub = mcp_commands.add_parser(action)
        sub.add_argument("name")
        if action not in {"trust", "untrust"}:
            sub.add_argument("--scope", choices=("user", "project"), required=True)
    for action in ("test", "login", "logout"):
        sub = mcp_commands.add_parser(action)
        sub.add_argument("name")
        sub.add_argument(
            "--scope", choices=("user", "project", "effective"), default="effective"
        )
        if action == "login":
            sub.add_argument("--no-browser", action="store_true")
    serve_parser = commands.add_parser(
        "serve", help="serve zeta to a local controller and observers"
    )
    serve_parser.add_argument(
        "--socket", dest="socket_path", help="Unix socket path protected by a private owner-only directory"
    )
    serve_parser.add_argument(
        "--port", type=int,
        help="listen on localhost TCP instead of a Unix socket; token in $ZETA_HOME/run/serve.tcp.<port>.json",
    )
    serve_parser.add_argument(
        "--ws", dest="ws_port", type=int, help="also listen for WebSocket clients"
    )
    serve_parser.add_argument(
        "--web", action="store_true", help="host the web app on the loopback WebSocket listener"
    )
    serve_parser.add_argument(
        "--web-origin", metavar="URL", help="private HTTPS reverse-proxy origin (requires --web)"
    )
    serve_parser.add_argument(
        "--ws-discovery", help="write WebSocket discovery data to PATH instead of the default"
    )
    serve_parser.add_argument(
        "--ws-origin",
        dest="ws_origins",
        action="append",
        default=[],
        metavar="URL",
        help="allow one exact browser Origin; repeat to allow more",
    )
    serve_parser.add_argument(
        "--provider",
        dest="serve_provider",
        type=_provider_name,
        choices=sorted(PROVIDERS),
    )
    serve_parser.add_argument("--model", dest="serve_model")
    serve_parser.add_argument("--cwd", help="working directory for new sessions")
    serve_parser.add_argument(
        "--read-scope",
        choices=("launch", "home"),
        default="launch",
        help="stored-session read scope: launch project only (default) or every session in the home",
    )
    serve_parser.add_argument(
        "--approval-reconnect-grace",
        type=int,
        default=90,
        metavar="SECONDS",
        help=(
            "keep approvals pending, and turn_reconnect turns running, after a controller drops; "
            "a multi_controller session stays held this long after its controller closes, "
            "even when idle (default: 90)"
        ),
    )
    serve_parser.add_argument(
        "--auto-memory",
        dest="serve_auto_memory",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="automatically reconcile durable project memory (default: on)",
    )
    serve_parser.add_argument(
        "--tools",
        dest="serve_tools",
        metavar="PATTERN,...",
        type=_tool_patterns_arg,
        help=(
            "trusted override: replace settings allowlists with tool-name or "
            "name(action) selectors for served sessions"
        ),
    )
    serve_parser.add_argument(
        "--disallowed-tools",
        dest="serve_disallowed_tools",
        metavar="PATTERN,...",
        type=_tool_patterns_arg,
        help=(
            "trusted override: replace the settings denylist with tool-name or "
            "name(action) selectors for served sessions"
        ),
    )
    serve_parser.add_argument(
        "--require-tools", dest="serve_require_tools", action="store_true"
    )
    serve_parser.add_argument(
        "--allow-hooks",
        dest="serve_allow_hooks",
        action="store_true",
        default=None,
        help="run trusted global command hooks in restricted served sessions",
    )
    from .devices import add_subcommand as _add_devices_subcommand
    _add_devices_subcommand(serve_parser)
    add_remote_parser(commands)
    add_relay_parser(commands)
    add_resident_parser(commands)
    add_upgrade_parser(commands)
    add_storage_format_parser(commands)
    completion_parser = commands.add_parser(
        "completion",
        help="print a static shell completion script",
        description="print a static shell completion script",
        epilog="example: zeta completion zsh > ~/.zsh/completions/_zeta",
    )
    completion_parser.add_argument("shell", choices=("zsh", "bash"))
    return parser


def _run_login(
    provider: str, label: str = "default", replace_existing: bool = False,
    *, profile: str | None = None, paste: bool = False,
) -> str | None:
    from ..accounts.login import login_named_account
    from ..core.login_flow import run_login as default_run_login

    return login_named_account(
        env_home(),
        provider,
        label,
        replace_existing=replace_existing,
        profile=profile,
        paste=paste,
        login=globals().get("run_login") or default_run_login,
    )


def _login_label(args: argparse.Namespace) -> str:
    from ..accounts import AccountError, AccountStore

    if args.account is not None:
        return args.account
    if not sys.stdin.isatty():
        raise AccountError("account label required; use --account <label>")
    store = AccountStore(account_home(env_home()))
    store.migrate()
    first = not any(item.provider == args.provider for item in store.list())
    prompt = "account label [default]: " if first else "account label: "
    label = input(prompt).strip() or ("default" if first else "")
    if not label:
        raise AccountError("account label is required")
    return label


def _handle_login(args: argparse.Namespace) -> int:
    from ..accounts import AccountId
    from ..accounts.login import login_failure_message, same_identity_warning

    try:
        label = _login_label(args)
        options = {}
        if (profile := getattr(args, "profile", None)) is not None:
            options["profile"] = profile
        if getattr(args, "paste", False):
            options["paste"] = True
        handle = _run_login(args.provider, label, args.replace, **options)
    except KeyboardInterrupt:
        print("login cancelled", file=sys.stderr)
        return 1
    except StorageFormatError:
        raise
    except Exception as exc:
        print(login_failure_message(exc), file=sys.stderr)
        return 1
    print(f"logged in as {handle}" if handle else "ok")
    if (warning := same_identity_warning(env_home(), AccountId(args.provider, label))) is not None:
        print(warning, file=sys.stderr)
    return 0


def _print_accounts(store: AccountStore, *, as_json: bool) -> None:
    from ..accounts.login import no_accounts_message
    from ..accounts.usage import format_usage_lines, usage_json

    accounts = store.list_display()
    if as_json:
        print(
            json.dumps(
                [
                    {
                        "account": str(item),
                        "id": str(item.account),
                        "detail": item.detail,
                        "available": item.available,
                        "default": store.default(item.account.provider) == item.account,
                        "usage": usage_json(item.usage),
                    }
                    for item in accounts
                ]
            )
        )
        return
    lines: list[str] = []
    for item in accounts:
        marker = (
            "  ★ default"
            if store.default(item.account.provider) == item.account
            else ""
        )
        availability = ""
        if not item.available:
            availability = (
                "  unavailable: sign in or import credentials again" if item.account.provider == "openai"
                else "  unavailable: credentials missing"
            )
        lines.append(
            str(item)
            + (f"  {item.detail}" if item.detail else "")
            + availability
            + marker
        )
        lines.extend(f"  {line}" for line in format_usage_lines(item.usage))
    print("\n".join(lines) or no_accounts_message())


def _expiry_iso(expires_at: float) -> str:
    return datetime.fromtimestamp(expires_at, UTC).isoformat().replace("+00:00", "Z")


def _refresh_failure(exc: RuntimeError) -> dict[str, object]:
    from ..accounts import AccountCredentialLockTimeoutError

    if isinstance(exc, AccountCredentialLockTimeoutError) or isinstance(
        exc.__cause__, AccountCredentialLockTimeoutError
    ):
        return {"ok": False, "code": "lock_timeout", "retryable": True}
    code = getattr(exc, "code", "http_error")
    if code not in {"auth_error", "http_error"}:
        code = "http_error"
    return {
        "ok": False,
        "code": code,
        "retryable": (
            getattr(exc, "retryable", None) if code == "http_error" else None
        ),
    }


async def _read_safe_account_status(
    read: Callable[..., OAuthTokens | str | None],
) -> tuple[OAuthTokens | str | None, dict[str, object]]:
    from ..accounts import AccountCredentialLockTimeoutError, AccountError
    from ..oauth import OAUTH_REFRESH_TIMEOUT_SECONDS as default_refresh_timeout

    refresh_timeout = globals().get(
        "OAUTH_REFRESH_TIMEOUT_SECONDS", default_refresh_timeout
    )
    try:
        tokens = await asyncio.to_thread(
            read, lock_timeout=refresh_timeout
        )
    except AccountCredentialLockTimeoutError:
        return None, {
            "logged_in": None,
            "access_token_expires_at": None,
            "error": "lock_timeout",
            "retryable": True,
        }
    except AccountError:
        return None, {
            "logged_in": False,
            "access_token_expires_at": None,
            "error": "invalid_credentials",
        }
    except OSError as exc:
        # the file could not be read, so the login state is unknown, not bad
        exhausted = exc.errno in (errno.EMFILE, errno.ENFILE)
        return None, {
            "logged_in": None,
            "access_token_expires_at": None,
            "error": "too_many_open_files" if exhausted else "unreadable_credentials",
            "retryable": exhausted,
        }
    try:
        expiry = _expiry_iso(tokens.expires_at) if tokens is not None and not isinstance(tokens, str) else None
    except (OSError, OverflowError, ValueError):
        return None, {
            "logged_in": False,
            "access_token_expires_at": None,
            "error": "invalid_credentials",
        }
    return tokens, {
        "logged_in": tokens is not None,
        "access_token_expires_at": expiry,
    }


async def _account_status(
    store: AccountStore,
    account: AccountId,
    label: str,
    default: AccountId | None,
    *,
    refresh: bool,
    client: httpx.AsyncClient | None,
) -> tuple[dict[str, object], bool]:
    from ..accounts.static import StaticCredentials
    from ..providers.factory import credential_store as default_credential_store

    if account.provider == "openai":
        tokens, safe_status = await _read_safe_account_status(StaticCredentials(store, account).read)
        return {
            "provider": account.provider, "account": label, "is_default": default == account,
            **safe_status,
        }, tokens is not None

    credentials = (globals().get("credential_store") or default_credential_store)(
        "claude" if account.provider == "anthropic" else account.provider,
        home=store.home,
        account=account,
    )
    assert credentials is not None
    tokens, safe_status = await _read_safe_account_status(credentials.read)
    status: dict[str, object] = {
        "provider": account.provider,
        "account": label,
        "is_default": default == account,
        **safe_status,
    }
    if (unknown := safe_status.get("error")) in {
        "lock_timeout",
        "too_many_open_files",
        "unreadable_credentials",
    }:
        if refresh:
            status["refresh"] = {
                "ok": False,
                "code": unknown,
                "retryable": safe_status["retryable"],
            }
        return status, False
    if not refresh:
        return status, tokens is not None
    if tokens is None:
        result: dict[str, object] = {
            "ok": False,
            "code": "auth_error",
            "retryable": None,
        }
    else:
        try:
            assert client is not None
            await credentials.refresh_existing_token(client)
        except RuntimeError as exc:
            result = _refresh_failure(exc)
        else:
            result = {"ok": True, "code": None, "retryable": None}
            _, refreshed_status = await _read_safe_account_status(credentials.read)
            status.update(refreshed_status)
            if refreshed_status["logged_in"] is not True:
                status["refresh"] = result
                return status, False
    status["refresh"] = result
    return status, bool(result["ok"])


def _migration_pending_status(
    provider: str, default: AccountId | None, *, refresh: bool
) -> dict[str, object]:
    from ..accounts import AccountId

    status: dict[str, object] = {
        "provider": provider,
        "account": "default",
        "is_default": default in {None, AccountId(provider, "default")},
        "logged_in": None,
        "access_token_expires_at": None,
        "error": "migration_pending",
        "retryable": False,
    }
    if refresh:
        status["refresh"] = {
            "ok": False,
            "code": "migration_pending",
            "retryable": False,
        }
    return status


async def _account_statuses(
    store: AccountStore, provider: str | None, *, refresh: bool
) -> tuple[list[dict[str, object]], bool]:
    accounts = [
        item
        for item in await asyncio.to_thread(store.list_catalog)
        if provider is None or item.account.provider == provider
    ]
    catalog_providers = {item.account.provider for item in accounts}
    pending_providers = {
        name
        for name in ("anthropic", "codex")
        if (store.home / f"{name}-oauth.json").is_file()
        and provider in {None, name}
        and name not in catalog_providers
    }
    defaults = {
        name: await asyncio.to_thread(store.default, name)
        for name in {item.account.provider for item in accounts}
    }
    statuses = [
        _migration_pending_status(name, defaults.get(name), refresh=refresh)
        for name in sorted(pending_providers)
    ]
    all_ok = bool(accounts) and not pending_providers
    import httpx as httpx_module

    async with AsyncExitStack() as stack:
        client = None
        if refresh and accounts:
            client = await stack.enter_async_context(
                (globals().get("httpx") or httpx_module).AsyncClient()
            )
        for item in accounts:
            status, ok = await _account_status(
                store,
                item.account,
                item.label,
                defaults[item.account.provider],
                refresh=refresh,
                client=client,
            )
            statuses.append(status)
            all_ok = all_ok and ok
    return statuses, all_ok


def _print_account_statuses(
    statuses: list[dict[str, object]], provider: str | None, *, as_json: bool
) -> None:
    from ..accounts.login import no_accounts_message

    if as_json:
        print(json.dumps(statuses))
        return
    if not statuses:
        # status exits 1 here, so the hint goes to stderr like other failures.
        print(no_accounts_message(provider), file=sys.stderr)
        return
    lines = []
    for status in statuses:
        if error := status.get("error"):
            # logged_in None: the login could not be checked, not a bad login
            known = status["logged_in"] is not None
            state = f"login {'invalid' if known else 'unknown'} ({error})"
        else:
            state = "logged in" if status["logged_in"] else "login missing"
        default = "  default" if status["is_default"] else ""
        expiry = status["access_token_expires_at"] or "unknown"
        line = f"{status['provider']}:{status['account']}  {state}  expires {expiry}{default}"
        refresh = status.get("refresh")
        if isinstance(refresh, dict):
            line += (
                "  refresh ok"
                if refresh["ok"]
                else f"  refresh failed ({refresh['code']})"
            )
        lines.append(line)
    print("\n".join(lines))


def _run_accounts_action(store: AccountStore, args: argparse.Namespace) -> int:
    from ..accounts import AccountError, AccountUsage

    if args.action == "default":
        if not args.account:
            raise AccountError("default requires provider:name")
        from ..accounts.selection import set_default_account
        from ..config.home_settings import HomeSettingsError

        try:
            _, result = set_default_account(store, env_home(), args.account)
        except HomeSettingsError as exc:
            raise AccountError(f"account default set; could not set global provider ({exc.code})") from exc
        if result.notice:
            print(result.notice, file=sys.stderr)
        return 0
    if args.action == "logout":
        if not args.account:
            raise AccountError("logout requires provider:name")
        account = store.resolve_qualified_reference(args.account)
        print(store.logout(account, sessions_root=env_home() / "sessions"))
        return 0
    if args.action == "refresh":
        asyncio.run(AccountUsage(store).refresh_stale())
        _print_accounts(store, as_json=args.json)
        return 0
    if args.action == "rename":
        if not args.account or not args.new_label:
            raise AccountError("rename requires provider:old and a new label")
        account = store.resolve_qualified_reference(args.account)
        print(store.rename(account, args.new_label))
        return 0
    if args.action == "status":
        provider = args.account
        if provider not in {None, "anthropic", "codex", "openai"}:
            raise AccountError("status provider must be anthropic, codex, or openai")
        statuses, all_ok = asyncio.run(
            _account_statuses(store, provider, refresh=args.status_refresh)
        )
        _print_account_statuses(statuses, provider, as_json=args.json)
        return 0 if all_ok else 1
    _print_accounts(store, as_json=args.json)
    return 0


def _handle_accounts(args: argparse.Namespace) -> int:
    from ..accounts import AccountError, AccountStore

    if args.action == "login":
        if args.account not in {"anthropic", "codex", "openai"}:
            print("login requires anthropic, codex, or openai", file=sys.stderr)
            return 1
        return _handle_login(
            argparse.Namespace(
                provider=args.account,
                account=args.new_label,
                replace=args.replace,
                profile=args.profile,
                paste=args.paste,
            )
        )
    try:
        store = AccountStore(account_home(env_home()))
        if args.action != "status":
            store.migrate()
        return _run_accounts_action(store, args)
    except (AccountError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


def _cleanup_ephemeral(app: object) -> None:
    import shutil

    root = app.ephemeral_root
    if root is None:
        return
    shutil.rmtree(root, ignore_errors=True)


def _tui_print(message: str) -> None:
    from ..tui.stderr_capture import write_terminal

    write_terminal(message)


def _create_tui_app(args: argparse.Namespace) -> object | None:
    return create_tui_app(args, _tui_print, _has_console_message)


def _print_exit_hint(app: object) -> None:
    if app.ephemeral_root is not None:
        return
    session_id = app.loop.store.session_id
    if (moved_to := getattr(app, "moved_to", None)) is not None:  # set by a take-over release
        _tui_print(f"moved to {moved_to}; `zeta --resume {session_id}` takes it back")
        return
    _tui_print(f"resume with: zeta --resume {session_id}")


@dataclass(frozen=True, slots=True)
class _UnsavedDraft:
    session_id: str
    text: str
    attachment_names: tuple[str, ...]


def _unsaved_draft(app: object) -> _UnsavedDraft | None:
    text = app._draft.pending_text
    if text is None:
        return None
    return _UnsavedDraft(
        session_id=app.loop.store.session_id,
        text=text,
        attachment_names=tuple(path.name for path in app._pending_attachments),
    )


def _print_unsaved_draft(draft: _UnsavedDraft, *, current_session_id: str) -> None:
    _tui_print("unsaved composer draft:")
    if draft.session_id != current_session_id:
        _tui_print(f"session: {draft.session_id}")
    if draft.text:
        _tui_print(draft.text)
    if draft.attachment_names:
        _tui_print("attachments:")
        for name in draft.attachment_names:
            _tui_print(f"- {name}")


def _retain_active_draft(
    app: object | None,
    retained_drafts: list[_UnsavedDraft],
) -> None:
    if app is not None and (draft := _unsaved_draft(app)) is not None:
        retained_drafts.append(draft)


def _attach_retention_owner(app: object, owner: object | None) -> None:
    app._retention_owner = owner
    app._before_prompt_exit = owner.stop if owner is not None else None
    app._before_terminal_restore = owner.stop if owner is not None else None


def _run_tui_lifecycle_captured(
    args: argparse.Namespace,
) -> tuple[int, str | None]:
    from ..first_run import SetupRequired
    from ..runtime.headless import report_setup
    from ..tui.first_run import SetupCancelled

    retained_drafts: list[_UnsavedDraft] = []
    current_session_id = ""
    restart_session_id: str | None = None
    exit_status = 0
    app: object | None = None
    next_app: object | None = None  # a first-screen pick, opened before its source exited
    retention_owner: object | None = None
    try:
        while True:
            try:
                app, next_app = next_app or _create_tui_app(args), None
            except SetupRequired as exc:
                exit_status = report_setup(exc)
                break
            except SetupCancelled:
                _tui_print("zeta: setup cancelled")
                break
            if app is None:
                exit_status = 1
                break
            current_session_id = app.loop.store.session_id
            if retention_owner is None and not args.no_session and feature_enabled(app.loop.store._storage_lease.observed_epoch, StorageFeature.SESSION_RETENTION_ACTIVATION):
                from ..session_retention.activation import make_retention_owner
                retention_owner = make_retention_owner(env_home(), app.loop.store._storage_lease)
            run_app = app
            _attach_retention_owner(run_app, retention_owner)
            if retention_owner is not None:
                from ..tui.cards.retention import render_retention_card
                retention_owner.set_publish(lambda projection, app=app: app._print_unit(render_retention_card(projection)) if projection.get("mode") != "none" else None)
            restart_requested = False
            restart_cancels_work = False
            new_session_requested = False
            try:
                from ..tui.errors import (
                    TerminalRenderError as default_terminal_render_error,
                )
                terminal_render_error = (
                    globals().get("TerminalRenderError") or default_terminal_render_error
                )
                from ..tui.stderr_capture import run_tui_session
                restart_requested, restart_cancels_work = run_tui_session(
                    run_app, args, _run_tui, retention_owner
                )
                next_app = run_app.resume_choices.take_opened()
                new_session_requested = run_app.new_session_requested or next_app is not None
                if new_session_requested:
                    _retain_active_draft(app, retained_drafts)
                    app = None
                    args.continue_session = False
                    args.resume = next_app.loop.store.session_id if next_app is not None else None
                    args.profile, args.model_class = (
                        (None, None) if next_app is not None else getattr(run_app, "new_session_overrides", (None, None))
                    )
            except terminal_render_error as exc:
                _tui_print(f"zeta: {exc}")
                _print_exit_hint(app)
                exit_status = 1
                break
            except Exception as exc:
                if _has_console_message(exc):
                    raise
                from ..tui.loop_errors import log_tui_crash
                _tui_print(f"zeta: crashed; details in {log_tui_crash(exc, run_app)}")
                _print_exit_hint(app)
                exit_status = 1
                break
            finally:
                _cleanup_ephemeral(run_app)
            if new_session_requested:
                retention_owner = None
                continue
            if restart_requested:
                if restart_cancels_work:
                    _tui_print("restart · running children or background tasks will be cancelled")
                restart_session_id = current_session_id
                break
            _print_exit_hint(app)
            break
    finally:
        if next_app is not None:  # opened, then the loop ended before running it
            asyncio.run(next_app.close())
        if retention_owner is not None:
            asyncio.run(retention_owner.stop())
        _retain_active_draft(app, retained_drafts)
        for retained_draft in retained_drafts:
            _print_unsaved_draft(
                retained_draft,
                current_session_id=current_session_id,
            )
    return exit_status, restart_session_id
def _exec_restart(entrypoint: str, argv: list[str], session_id: str) -> int:
    from ..core.session_execution import RESTARTED_SESSION_ENV
    from ..tui.stderr_capture import restore_stderr_for_cli
    restore_stderr_for_cli()
    command = restart_argv(entrypoint, argv, session_id)
    # The resumed root's first lease reads this and shows the resume line.
    os.environ[RESTARTED_SESSION_ENV] = session_id
    park_finished(command=tuple(command))
    try:
        os.execv(entrypoint, command)
    except OSError as exc:
        print(f"restart failed: {exc}", file=sys.stderr)
        print(f"resume manually: zeta --resume {session_id}", file=sys.stderr)
        return 1
    return 0
def _has_console_message(exc: Exception) -> bool:
    from ..accounts import AccountError
    from ..oauth import CredentialReadError
    # An upgrade relaunch that cannot restore its exact root names it and stops.
    return isinstance(exc, StorageFormatError | AccountError | CredentialReadError | RecoveryRequired)
def _run_console(run: Callable[[], int]) -> int:
    try:
        return run()
    except Exception as exc:
        if not _has_console_message(exc):
            raise
        from ..tui.stderr_capture import write_terminal
        write_terminal(f"zeta: {exc}")
        return 2

def _run_tui_command(
    args: argparse.Namespace,
    entrypoint: str,
    original_argv: list[str],
) -> int:
    from ..tui import early_keys

    with early_keys.hold():
        exit_status, restart_session_id = _run_tui_lifecycle_captured(args)
    if restart_session_id is not None:
        return _exec_restart(entrypoint, original_argv, restart_session_id)
    return exit_status


def _bootstrap_opener(args: argparse.Namespace, target: str) -> Callable[[str], object]:
    """Open a first-screen pick (``resume``) or `/role <name>` (``role``) through its CLI bootstrap, off the event loop."""
    from ..tui.bootstrap import create_app

    def open_target(value: str) -> object:
        opened = copy.copy(args)
        opened.resume, opened.continue_session, opened.role, opened.new = None, False, None, False
        opened.profile = opened.model_class = None
        setattr(opened, target, value)
        return create_app(opened)

    return open_target


async def _run_tui(app: object, args: argparse.Namespace) -> tuple[bool, bool]:
    """Run the main TUI, keeping it live while discussion forks are shown.

    Opening an attention discussion suspends the main UI and runs a fork app on
    top in the same process and event loop, so the main runtime's turn,
    background children, tasks, notifications, and inbox keep running. Returning
    closes the fork and re-shows the main UI; only a real exit closes the main
    runtime.
    """
    from ..tui.bootstrap import create_app
    from ..tui.fork_session import run_fork_stack

    def _build_fork(fork_id: str) -> object:
        fork_args = copy.copy(args)
        fork_args.resume = fork_id
        fork_args.continue_session = False
        fork_args.prompt = None
        fork_args.no_session = False
        fork_args.profile = fork_args.model_class = None
        return create_app(fork_args, account_homes=app._account_homes)

    async def build_fork(fork_id: str) -> object:
        return await asyncio.to_thread(_build_fork, fork_id)

    app.resume_choices.opener = _bootstrap_opener(args, "resume")
    app.resume_choices.role_opener = _bootstrap_opener(args, "role")

    return await run_fork_stack(app, build_fork)


def _main(
    argv: list[str] | None = None, *, name_process: Callable[[], None] | None = None,
    enter: Callable[[], None] | None = None,
) -> int:
    original_argv = list(sys.argv[1:] if argv is None else argv)
    entrypoint = sys.argv[0]
    if original_argv[:2] == ["subscription-proxy", "codex"]:
        from ..subscription_proxy.codex_command import run_codex

        if name_process is not None:
            name_process()
        if enter is not None:
            enter()
        return asyncio.run(run_codex(original_argv[2:]))
    parser = build_parser()
    args = parser.parse_args(original_argv)
    # The installed launcher names the process only once the route is known, so a
    # read-only route (it sets names_process=False) never publishes the alias.
    if name_process is not None and getattr(args, "names_process", True):
        name_process()
    # Every route, after any naming exec: the final image consumes an upgrade handoff.
    if enter is not None:
        enter()
    if args.command == "relay":
        return args.relay_handler(args)
    if args.command == "resident":
        return args.resident_handler(args)
    if args.command == "upgrade":
        return args.upgrade_handler(args)
    if args.command == "__remote_bridge":
        from ..remote.bridge import run as run_remote_bridge

        return run_remote_bridge(
            env_home(),
            session_id=args.descriptor,
            list_mode=args.bridge_action == "list",
        )
    if args.command == "subscription-proxy":
        from ..subscription_proxy.runtime import run_foreground
        from ..telemetry.receiver.process import set_producer_kind

        set_producer_kind("subscription_proxy")
        return asyncio.run(run_foreground(args.port))
    if args.command == "login":
        return _handle_login(args)
    if args.command == "accounts":
        return _handle_accounts(args)
    if args.command == "decisions":
        from .decisions import run

        return run(args)
    if args.command == "mcp":
        from ..core.project_context import discover_repo_root
        from ..mcp.management import MCPManagementError, MCPManagementService
        from ..mcp.oauth_store import (
            MCPCredentialStoreError,
            public_credential_store_error,
        )

        service = MCPManagementService(project_dir=discover_repo_root(os.getcwd()))
        try:
            if args.mcp_action == "add":
                server_command = list(args.server_command)
                if server_command[:1] == ["--"]:
                    server_command.pop(0)
                command = server_command[0] if server_command else None
                result = asyncio.run(
                    service.add(
                        args.name,
                        scope=args.scope,
                        command=command,
                        args=tuple(server_command[1:]),
                        url=args.url,
                        oauth=args.oauth,
                        env=dict(item.split("=", 1) for item in args.env),
                        headers=dict(item.split("=", 1) for item in args.header),
                    )
                )
                item = next(
                    value
                    for value in result.entries
                    if value.name == args.name and value.scope == args.scope
                )
                print(json.dumps(item.as_json(), sort_keys=True))
                if item.status == "pending trust":
                    print(f"pending trust: run zeta mcp trust {args.name}", file=sys.stderr)
                return 0
            if args.mcp_action == "list":
                view = asyncio.run(service.refresh_credentials())
                values = [
                    item.as_json()
                    for item in view.entries
                    if args.scope == "effective" or item.scope == args.scope
                ]
                output = (
                    json.dumps(values, sort_keys=True)
                    if args.json
                    else "\n".join(
                        f"{item['name']}\t{item['scope']}\t{item['status']}"
                        + (
                            f"\t(run zeta mcp trust {item['name']})"
                            if item["status"] == "pending trust"
                            else ""
                        )
                        for item in values
                    )
                )
                print(output)
                return 0
            if args.mcp_action == "show":
                asyncio.run(service.refresh_credentials())
                value = asyncio.run(
                    service.resolve(args.name, scope=args.scope)
                ).as_json()
                output = (
                    json.dumps(value, indent=2, sort_keys=True)
                    if args.json
                    else f"{value['name']}\t{value['scope']}\t{value['status']}"
                )
                print(output)
                return 0
            if args.mcp_action in {"enable", "disable"}:
                asyncio.run(
                    service.set_enabled(
                        args.name,
                        scope=args.scope,
                        enabled=args.mcp_action == "enable",
                    )
                )
                return 0
            if args.mcp_action == "remove":
                asyncio.run(service.remove(args.name, scope=args.scope))
                return 0
            if args.mcp_action == "trust":
                asyncio.run(service.set_trusted(args.name, trusted=True))
                return 0
            if args.mcp_action == "untrust":
                asyncio.run(service.set_trusted(args.name, trusted=False))
                return 0
            if args.mcp_action == "logout":
                asyncio.run(service.logout(args.name, scope=args.scope))
                print(f"logged out {args.name}.")
                return 0
            result = (
                asyncio.run(service.test(args.name, scope=args.scope))
                if args.mcp_action == "test"
                else asyncio.run(
                    service.login(
                        args.name,
                        scope=args.scope,
                        no_browser=getattr(args, "no_browser", False),
                    )
                )
            )
            if result is not None:
                print(json.dumps(result, sort_keys=True))
            return 0
        except MCPCredentialStoreError as exc:
            print(public_credential_store_error(exc)["text"], file=sys.stderr)
            return 2
        except (MCPManagementError, OSError, ValueError, KeyError) as exc:
            print(f"mcp error: {exc}", file=sys.stderr)
            return 2
    if args.command == "otel" and args.otel_action == "receiver":
        from ..telemetry.receiver import run_receiver
        return run_receiver(env_home(), idle_exit=args.idle_exit)
    if args.command == "otel" and args.otel_action == "reclaim":
        from ..telemetry.receiver.reclaim import run_reclaim
        return run_reclaim(env_home())
    devices = args.command == "serve" and args.serve_devices is not None
    if devices or args.command in {"session", "usage", "project", "inbox", "fleet", "web"}:
        from importlib import import_module

        return import_module(".devices" if devices else f".{args.command}", __package__).run(args)
    if args.command == "serve":
        from ..server import ServerAlreadyListeningError, ZetaServer, run_server
        from .process_name import ensure_darwin_process_name_after_admission

        try:
            ensure_darwin_process_name_after_admission(env_home())
            server = ZetaServer(
                cwd=args.cwd,
                socket_path=args.socket_path,
                port=args.port,
                ws_port=args.ws_port,
                web=args.web,
                web_origin=args.web_origin,
                ws_discovery=args.ws_discovery,
                ws_origins=tuple(args.ws_origins),
                provider=args.serve_provider or args.provider,
                model=args.serve_model or args.model,
                tools=args.serve_tools if args.serve_tools is not None else args.tools,
                disallowed_tools=(
                    args.serve_disallowed_tools
                    if args.serve_disallowed_tools is not None
                    else args.disallowed_tools
                ),
                require_tools=args.require_tools or args.serve_require_tools,
                allow_hooks=(
                    args.serve_allow_hooks
                    if args.serve_allow_hooks is not None
                    else args.allow_hooks
                ),
                auto_memory=(
                    args.serve_auto_memory
                    if args.serve_auto_memory is not None
                    else args.auto_memory
                ),
                cli_yolo=args.yolo,
                max_turns=args.max_turns,
                approval_reconnect_grace=args.approval_reconnect_grace,
                read_scope=args.read_scope,
            )
            asyncio.run(run_server(server))
            park_finished(command=(entrypoint, *original_argv))
        except RecoveryRequired as exc:
            print(f"zeta serve: {exc}", file=sys.stderr)
            return 1
        except ServerAlreadyListeningError as exc:
            print(
                f"zeta serve: {exc}. Connect your client to that socket, "
                "or stop the running server before retrying.",
                file=sys.stderr,
            )
            return 1
        except StorageFormatError:
            raise
        except (SessionError, ValueError) as exc:
            print(f"zeta serve: {exc}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            return 130
        return 0
    if args.command == "remote":
        return run_remote_update(args.host)
    if args.command == "storage-format":
        return args.storage_format_handler(args)
    if args.command == "completion":
        print(completion_script(args.shell), end="")
        return 0
    if args.force_provider and args.model is None:
        parser.error("--force-provider requires --model")
    if args.new and args.role is None:
        parser.error("--new requires --role")
    if (args.profile or args.model_class) and (args.continue_session or args.resume is not None or args.role is not None):
        parser.error("--profile and --model-class apply only to a new session")
    if args.prompt is not None:
        from ..runtime.headless import run_headless
        from .process_name import ensure_darwin_process_name_after_admission

        return run_headless(
            args,
            args.prompt,
            before_writers=ensure_darwin_process_name_after_admission,
        )
    if args.format != "text":
        parser.error("--format requires --print")
    return _run_tui_command(args, entrypoint, original_argv)


# macOS OPEN_MAX: setrlimit refuses a higher RLIMIT_NOFILE even when the hard limit is unlimited.
_OPEN_FILE_TARGET = 10240


def _raise_open_file_limit() -> None:
    """Lift the soft open-file limit (256 on macOS), which many live children exhaust."""
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = (
        _OPEN_FILE_TARGET
        if hard == resource.RLIM_INFINITY
        else min(hard, _OPEN_FILE_TARGET)
    )
    if soft == resource.RLIM_INFINITY or soft >= target:
        return
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (OSError, ValueError):
        pass  # kern.maxfilesperproc may be lower; keep the inherited limit


def main(
    argv: list[str] | None = None, *, name_process: Callable[[], None] | None = None,
    enter: Callable[[], None] | None = None,
) -> int:
    freeze_heap_at_exit()
    _raise_open_file_limit()
    return _run_console(lambda: _main(argv, name_process=name_process, enter=enter))


__all__ = ["build_parser", "main"]
