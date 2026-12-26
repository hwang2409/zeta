"""Environment policy for child processes."""

from __future__ import annotations

import os
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path

# These names cover the sensitive-name basket used by auth redaction, plus
# credentials that commonly appear in a developer environment.
CREDENTIAL_ENV_NAMES = (
    "AUTHORIZATION",
    "PROXY_AUTHORIZATION",
    "WWW_AUTHENTICATE",
    "AUTHENTICATION",
    "X_API_KEY",
    "X_AUTH_TOKEN",
    "X_AMZ_SECURITY_TOKEN",
    "X_AMZ_SIGNATURE",
    "X_GOOG_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "SEC_WEBSOCKET_KEY",
    "SEC_WEBSOCKET_ACCEPT",
    "COOKIE",
    "SET_COOKIE",
    "PASSWORD",
    "PASSWD",
    "PGPASSWORD",
    "MYSQL_PWD",
    "SECRET",
    "CLIENT_SECRET",
    "ACCESS_TOKEN",
    "REFRESH_TOKEN",
    "ID_TOKEN",
    "TOKEN",
    "API_KEY",
    "APIKEY",
    "PERSONAL_ACCESS_TOKEN",
    "BEARER_TOKEN",
    "SIGNING_SECRET",
    "WEBHOOK_SECRET",
    "SECRET_KEY",
    "CREDENTIALS",
    "WEBSOCKET_KEY",
    "FORM_ID_TOKEN",
    "SESSION_TOKEN",
    "PRIVATE_KEY",
    "CLIENT_ASSERTION",
    "DEVICE_CODE",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "X_AMZ_CREDENTIAL",
    "X_GOOG_CREDENTIAL",
    "X_GOOG_SIGNATURE",
    "AUTH_TOKEN",
    "API_SECRET",
    "CONSUMER_SECRET",
    "SIGNING_KEY",
    "GITHUB_TOKEN",
    "SESSION_COOKIE",
    "MY_PASSWORD",
    "OAUTH_BEARER",
    "ZETA_ALLOW_API_KEY",
)


def _normalize_env_name(name: str) -> str:
    return name.upper().replace("_", "").replace("-", "")


_DENIED_ENV_NAMES = frozenset(_normalize_env_name(name) for name in CREDENTIAL_ENV_NAMES)


def is_credential_env_name(name: str) -> bool:
    return _normalize_env_name(name) in _DENIED_ENV_NAMES or name.upper().endswith(
        ("_TOKEN", "_KEY", "_SECRET", "_PASSWORD", "_PASSWD", "_APIKEY")
    )


def credential_env_passthrough(home: str | Path | None = None) -> frozenset[str]:
    from ..config.settings import SettingsError, load_settings
    from .session import env_home

    try:
        settings = load_settings(home=home if home is not None else env_home()).settings
    except SettingsError:
        # A broken settings edit cannot turn off scrubbing for a running session.
        return frozenset()
    return frozenset(settings.env_passthrough)


def subprocess_env(overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    """Read home settings and return a scrubbed parent env with explicit overrides."""

    passthrough = credential_env_passthrough()
    environment = {
        name: value
        for name, value in os.environ.items()
        if name in passthrough or not is_credential_env_name(name)
    }
    # Child processes launched by tools are distinguishable from direct user
    # commands. This blocks accidental model authorization through the shell.
    environment["ZETA_TOOL_SUBPROCESS"] = "1"
    _apply_subprocess_defaults(environment)
    if overrides is not None:
        environment.update(overrides)
    return environment


_EXTERNAL_ENV_NAMES = frozenset(["PATH", "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "TMP", "TEMP", "LANG", "LANGUAGE", "LC_ALL", "LC_COLLATE", "LC_CTYPE", "LC_MESSAGES", "LC_MONETARY", "LC_NUMERIC", "LC_TIME", "LC_ADDRESS", "LC_IDENTIFICATION", "LC_MEASUREMENT", "LC_NAME", "LC_PAPER", "LC_TELEPHONE", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR", "TERM", "COLORTERM", "NO_COLOR", "FORCE_COLOR", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "APPDATA", "LOCALAPPDATA"])


def external_subprocess_env() -> dict[str, str]:
    env = {}
    for name in os.environ:
        if name not in _EXTERNAL_ENV_NAMES:
            continue
        if (is_credential_env_name(name) or name.startswith((
            "ANTHROPIC_", "OPENAI_", "CODEX_", "GOOGLE_", "AWS_", "AZURE_", "ZETA_",
            "GIT_CONFIG_", "LD_", "DYLD_",
        )) or name.endswith("_PROXY") or name in {"SSH_AUTH_SOCK", "GIT_ASKPASS"}):
            continue
        try:
            env[name] = os.environ[name]
        except KeyError:
            pass  # The name was removed concurrently.
    return env


def _apply_subprocess_defaults(environment: dict[str, str]) -> None:
    environment.setdefault("GIT_TERMINAL_PROMPT", "0")
    environment.setdefault("DEBIAN_FRONTEND", "noninteractive")
    environment.setdefault("PAGER", "cat")
    environment.setdefault("GIT_PAGER", "cat")
    # A tool shell inherits the user's $TMUX/$TMUX_PANE, so a bare `tmux ...`
    # (including `kill-server`) controls the host server that hosts every zeta
    # session. Drop those and point tmux at a private per-home socket dir so a
    # bare agent tmux only reaches its own server. To drive the host server on
    # purpose, target it explicitly, e.g. `tmux -S /private/tmp/tmux-$(id -u)/default`.
    environment.pop("TMUX", None)
    environment.pop("TMUX_PANE", None)
    if "TMUX_TMPDIR" not in environment:
        environment["TMUX_TMPDIR"] = _tmux_tmpdir()


def _tmux_tmpdir() -> str:
    """Return a private, per-home tmux socket dir, creating each missing component 0700.

    Runs before the first-run home check (project discovery's git env), so a
    home it creates must already be owner-only. On any filesystem error or
    unproven path (read-only home, a symlink or file at the path, an unowned
    dir) fall back to a per-process temp dir so a tool spawn never fails and
    still never reaches the host tmux server.
    """

    from .._unix_permissions import prepare_socket_directory
    from .session import env_home

    try:
        path = env_home() / "run" / "tmux"
        prepare_socket_directory(path)
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
            raise OSError(f"{path} is not a directory owned by this user")
        path.chmod(0o700)
        return str(path)
    except (OSError, ValueError):
        global _FALLBACK_TMUX_TMPDIR
        if _FALLBACK_TMUX_TMPDIR is None:
            _FALLBACK_TMUX_TMPDIR = tempfile.mkdtemp(prefix="zeta-tmux-")
        return _FALLBACK_TMUX_TMPDIR


_FALLBACK_TMUX_TMPDIR: str | None = None
