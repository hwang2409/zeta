"""Provider-neutral OAuth storage for zeta."""

from __future__ import annotations

import base64
import binascii
import errno
import fcntl
import hashlib
import io
import json
import os
import re
import resource
import secrets
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import unquote_plus

from .storage_format import reject_unknown_keys, require_closed_variant

DEFAULT_STREAM_STALL_SECONDS = 90.0

OAUTH_REFRESH_TIMEOUT_SECONDS = DEFAULT_STREAM_STALL_SECONDS
# A model turn waits this long per attempt, so its account-lock retries show a notice.
ACCOUNT_LOCK_TURN_WAIT_SECONDS = 30.0


class ProviderLoginRequiredError(RuntimeError):
    """Raised when a provider cannot run until the operator logs in."""


class CredentialReadError(OSError):
    """A credential or account file exists but could not be read; the login is unknown."""


def raise_if_out_of_files(exc: BaseException, what: str) -> None:
    """Re-raise descriptor exhaustion honestly: the file was not read at all."""
    if isinstance(exc, OSError) and exc.errno in (errno.EMFILE, errno.ENFILE):
        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        message = f"too many open files (soft limit {soft}); {what} was not read"
        raise CredentialReadError(exc.errno, message, exc.filename) from exc


def raise_if_unreadable(exc: BaseException, what: str) -> None:
    """Re-raise a failed read honestly: it is not a bad or missing login.

    A missing file is left to the caller, which knows whether it means logged out.
    ELOOP is left too: O_NOFOLLOW refusing a symlinked file is a bad file, not a failed read.
    """
    if isinstance(exc, CredentialReadError):
        raise exc
    if (
        not isinstance(exc, OSError)
        or isinstance(exc, FileNotFoundError)
        or exc.errno == errno.ELOOP
    ):
        return
    raise_if_out_of_files(exc, what)
    name = errno.errorcode.get(exc.errno or 0, "unknown error")
    message = f"{what} could not be read ({name}: {exc.strerror})"
    raise CredentialReadError(exc.errno, message, exc.filename) from exc


class OAuthRefreshFailure(Enum):
    LOGIN_REQUIRED = "login_required"
    TRANSIENT = "transient"
    PERMANENT = "permanent"


def classify_oauth_refresh_failure(
    *,
    status_code: int | None = None,
    response_body: object = None,
    exception: BaseException | None = None,
) -> OAuthRefreshFailure:
    """Classify one failed token refresh without provider-specific error types."""
    if exception is not None or status_code == 429 or (
        status_code is not None and status_code >= 500
    ):
        return OAuthRefreshFailure.TRANSIENT
    oauth_error = (
        response_body.get("error") if isinstance(response_body, Mapping) else None
    )
    if status_code == 401 or (
        status_code == 400
        and (
            oauth_error == "invalid_grant"
            or isinstance(oauth_error, Mapping)
            and oauth_error.get("code") in (
                "invalid_grant",
                "refresh_token_reused",
                "refresh_token_expired",
                "refresh_token_invalidated",
            )
        )
    ):
        return OAuthRefreshFailure.LOGIN_REQUIRED
    return OAuthRefreshFailure.PERMANENT


_SENSITIVE_ERROR_NAMES = frozenset(
    {
        "authorization",
        "proxyauthorization",
        "wwwauthenticate",
        "authentication",
        "xapikey",
        "xauthtoken",
        "xamzsecuritytoken",
        "xamzsignature",
        "xgoogapikey",
        "anthropicapikey",
        "openaiapikey",
        "secwebsocketkey",
        "secwebsocketaccept",
        "cookie",
        "setcookie",
        "password",
        "passwd",
        "secret",
        "clientsecret",
        "accesstoken",
        "refreshtoken",
        "idtoken",
        "formidtoken",
        "sessiontoken",
        "privatekey",
        "clientassertion",
        "devicecode",
        "awsaccesskeyid",
        "awssecretaccesskey",
        "xamzcredential",
        "xgoogcredential",
        "xgoogsignature",
        "authtoken",
        "apisecret",
        "consumersecret",
        "signingkey",
        "credentials",
        "personalaccesstoken",
        "bearertoken",
        "signingsecret",
        "webhooksecret",
        "secretkey",
        "token",
        "apikey",
        "websocketkey",
    }
)
_FIELD_NAME_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.%+-"
)
_BARE_TOKEN_PREFIXES = (
    "access-token-",
    "access_token-",
    "refresh-token-",
    "refresh_token-",
)
_TOKEN_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
)


def _is_sensitive_name(name: str) -> bool:
    decoded = unquote_plus(name).strip().strip("\"'")
    normalized: list[str] = []
    for index, character in enumerate(decoded):
        if not character.isalnum():
            continue
        if character.isupper() and index:
            previous = decoded[index - 1]
            following = decoded[index + 1] if index + 1 < len(decoded) else ""
            if (
                previous.islower()
                or previous.isdigit()
                or (previous.isupper() and following.islower())
            ):
                normalized.append("_")
        normalized.append(character.lower())
    return "".join(normalized).replace("_", "") in _SENSITIVE_ERROR_NAMES


def _line_parts(line: str) -> tuple[str, str]:
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith(("\n", "\r")):
        return line[:-1], line[-1]
    return line, ""


def _field_name_before(line: str, separator: int) -> str:
    prefix = line[:separator].rstrip()
    prefix = prefix.rstrip("\"'")
    end = len(prefix)
    start = end
    while start and prefix[start - 1] in _FIELD_NAME_CHARS:
        start -= 1
    return prefix[start:end]


def _sensitive_separator(line: str) -> tuple[int, str] | None:
    for index, character in enumerate(line):
        if character not in ":=":
            continue
        name = _field_name_before(line, index)
        if _is_sensitive_name(name):
            return index, character
    return None


def _looks_like_header(line: str) -> bool:
    separator = line.find(":")
    if separator <= 0:
        return False
    name = line[:separator].strip().strip("\"'")
    return bool(name) and all(character in _FIELD_NAME_CHARS for character in name)


def _header_value(headers: list[str], name: str) -> str | None:
    for header in headers:
        separator = header.find(":")
        if separator > 0 and header[:separator].strip().lower() == name:
            return header[separator + 1 :].strip()
    return None


def _header_parameter(value: str | None, name: str) -> str | None:
    if value is None:
        return None
    clean = _strip_mime_comments(value)
    if '"' not in clean:
        segments = clean.split(";")
    else:
        segments = []
        fragment: list[str] = []
        quoted = False
        escaped = False
        for character in clean:
            if escaped:
                fragment.append(character)
                escaped = False
            elif quoted and character == "\\":
                fragment.append(character)
                escaped = True
            elif character == '"':
                fragment.append(character)
                quoted = not quoted
            elif character == ";" and not quoted:
                segments.append("".join(fragment))
                fragment = []
            else:
                fragment.append(character)
        segments.append("".join(fragment))
    for segment in segments:
        key, separator, parameter = segment.partition("=")
        if separator and key.strip().lower() == name:
            parameter = parameter.strip()
            if len(parameter) >= 2 and parameter[0] == parameter[-1] == '"':
                return parameter[1:-1]
            return parameter
    return None


def _strip_mime_comments(value: str) -> str:
    if "(" not in value and ")" not in value:
        return value
    result: list[str] = []
    depth = 0
    quoted = False
    escaped = False
    for character in value:
        if escaped:
            if depth == 0:
                result.append(character)
            escaped = False
        elif quoted:
            result.append(character)
            if character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
        elif character == '"':
            quoted = True
            result.append(character)
        elif character == "(":
            depth += 1
        elif character == ")" and depth:
            depth -= 1
        elif depth == 0:
            result.append(character)
    return "".join(result)


def _multipart_name(headers: list[str]) -> str | None:
    disposition = _header_value(headers, "content-disposition")
    return _header_parameter(disposition, "name")


def _boundary_kind(line: str, boundary: str) -> str | None:
    content, _ = _line_parts(line)
    content = content.rstrip(" \t")
    if content == f"--{boundary}":
        return "open"
    if content == f"--{boundary}--":
        return "close"
    return None


def _read_headers(lines: list[str], start: int) -> tuple[list[str], int]:
    headers: list[str] = []
    fragments: list[str] = []
    index = start
    while index < len(lines):
        content, _ = _line_parts(lines[index])
        if not content:
            if fragments:
                headers.append(" ".join(fragments))
            return headers, index + 1
        if content[:1] in " \t" and fragments:
            fragments.append(content.strip())
        else:
            if fragments:
                headers.append(" ".join(fragments))
            fragments = [content]
        index += 1
    if fragments:
        headers.append(" ".join(fragments))
    return headers, index


@dataclass(slots=True)
class _MultipartFrame:
    boundary: str
    inherited_sensitive: bool
    awaiting_boundary: bool = False
    part_sensitive: bool = False


def _redact_multipart(text: str, *, depth_observer: list[int] | None = None) -> str:
    lines = text.splitlines(keepends=True)
    if not lines:
        return text

    headers, header_end = _read_headers(lines, 0)
    boundary = _header_parameter(_header_value(headers, "content-type"), "boundary")
    first_boundary = header_end
    if boundary is None:
        first_boundary = next(
            (
                index
                for index, line in enumerate(lines)
                if (
                    (content := _line_parts(line)[0]).startswith("--")
                    and not content.startswith("-- ")
                )
            ),
            len(lines),
        )
        if first_boundary == len(lines):
            return text
        first_line = _line_parts(lines[first_boundary])[0].rstrip(" \t")
        boundary = first_line[2:]
    if not boundary:
        return text
    while (
        first_boundary < len(lines)
        and _boundary_kind(lines[first_boundary], boundary) != "open"
    ):
        first_boundary += 1
    if first_boundary == len(lines):
        return text

    boundary_stack = [_MultipartFrame(boundary, False)]
    index = first_boundary
    while index < len(lines) and boundary_stack:
        line = lines[index]
        match_index: int | None = None
        match_kind: str | None = None
        if line.startswith("--"):
            for depth in range(len(boundary_stack) - 1, -1, -1):
                kind = _boundary_kind(line, boundary_stack[depth].boundary)
                if kind is not None:
                    match_index = depth
                    match_kind = kind
                    break
        if match_index is not None:
            if match_kind == "close":
                del boundary_stack[match_index:]
                index += 1
            else:
                del boundary_stack[match_index + 1 :]
                frame = boundary_stack[-1]
                frame.awaiting_boundary = False
                headers, index = _read_headers(lines, index + 1)
                frame.part_sensitive = frame.inherited_sensitive or _is_sensitive_name(
                    _multipart_name(headers) or ""
                )
                nested_boundary = _header_parameter(
                    _header_value(headers, "content-type"), "boundary"
                )
                if nested_boundary:
                    boundary_stack.append(
                        _MultipartFrame(nested_boundary, frame.part_sensitive, True)
                    )
                    if depth_observer is not None:
                        depth_observer.append(len(boundary_stack))
            continue

        frame = boundary_stack[-1]
        if frame.awaiting_boundary:
            if frame.inherited_sensitive:
                ending = line[len(line.rstrip("\r\n")) :]
                lines[index] = f"[redacted]{ending}"
        elif frame.part_sensitive:
            ending = line[len(line.rstrip("\r\n")) :]
            lines[index] = f"[redacted]{ending}"
        index += 1
    return "".join(lines)


def _redact_error_text(text: str) -> str:
    if "content-disposition" in text.lower():
        text = _redact_multipart(text)

    def redact_bare_tokens(line: str) -> str:
        lower = line.lower()
        if not any(prefix in lower for prefix in _BARE_TOKEN_PREFIXES):
            return line
        result: list[str] = []
        cursor = 0
        while cursor < len(line):
            prefix = next(
                (
                    candidate
                    for candidate in _BARE_TOKEN_PREFIXES
                    if lower.startswith(candidate, cursor)
                    and (cursor == 0 or line[cursor - 1] not in _TOKEN_CHARS)
                ),
                None,
            )
            if prefix is None:
                result.append(line[cursor])
                cursor += 1
                continue
            end = cursor + len(prefix)
            while end < len(line) and line[end] in _TOKEN_CHARS:
                end += 1
            result.append("[redacted]")
            cursor = end
        return "".join(result)

    result: list[str] = []
    redact_continuation = False
    for line in io.StringIO(text):
        content, ending = _line_parts(line)
        if redact_continuation:
            if not content.strip():
                redact_continuation = False
                result.append(line)
                continue
            if _looks_like_header(content):
                redact_continuation = False
            else:
                result.append(f"[redacted]{ending}")
                break
        found = _sensitive_separator(content)
        if found is None:
            result.append(redact_bare_tokens(line))
        else:
            separator, kind = found
            result.append(f"{content[: separator + 1]}[redacted]{ending}")
            redact_continuation = kind == ":"
    return "".join(result)


def _redact_error_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: "[redacted]"
            if isinstance(key, str) and _is_sensitive_name(key)
            else _redact_error_value(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_error_value(item) for item in value]
    if isinstance(value, str):
        return _redact_error_text(value)
    return value


def error_body_excerpt(body: bytes, *, limit: int = 300) -> str:
    """Return a short, whitespace-collapsed provider error without secrets."""

    try:
        value = _redact_error_value(json.loads(body))
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        text = body[: max(limit * 4, 4096)].decode("utf-8", errors="replace")
        if text.lstrip("\ufeff \t\r\n").startswith("<"):
            text = f"HTML error page ({len(body)} bytes)"
        else:
            text = _redact_error_text(text)
    return " ".join(text.split())[:limit]


def _jwt_payload(token: str | None) -> Mapping[str, Any]:
    if not token:
        return {}
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return {}
        encoded = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(encoded).decode("utf-8"))
        return payload if isinstance(payload, Mapping) else {}
    except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return {}


_GOOGLE_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_GOOGLE_ACCOUNT_BINDING = re.compile(r"[0-9a-f]{64}")
_GOOGLE_API_ORIGIN = re.compile(
    r"https://(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)*googleapis\.com"
)


@dataclass(frozen=True, slots=True)
class GoogleAccountState:
    """Closed credential metadata. Never projected to an account display."""

    project_id: str
    paid_tier_id: str
    api_endpoint: str
    account_binding: str
    region: str | None = None
    version: ClassVar[int] = 1
    access_mode: ClassVar[str] = "antigravity"

    def __post_init__(self) -> None:
        for value in (
            self.project_id, self.paid_tier_id,
            *(() if self.region is None else (self.region,)),
        ):
            if type(value) is not str or not _GOOGLE_IDENTIFIER.fullmatch(value):
                raise ValueError("invalid Google account state")
        if type(self.account_binding) is not str or not _GOOGLE_ACCOUNT_BINDING.fullmatch(self.account_binding):
            raise ValueError("invalid Google account state")
        if (
            type(self.api_endpoint) is not str
            or len(self.api_endpoint) > 261  # scheme plus the DNS host limit
            or not _GOOGLE_API_ORIGIN.fullmatch(self.api_endpoint)
        ):
            raise ValueError("invalid Google account state")

    @classmethod
    def from_mapping(cls, value: object) -> GoogleAccountState:
        if not isinstance(value, Mapping) or type(value.get("version")) is not int:
            raise ValueError("invalid Google account state")
        try:
            reject_unknown_keys(value, "oauth.google")
            require_closed_variant("oauth.google.version", value["version"])
            require_closed_variant("oauth.google.access_mode", value["access_mode"])
            if "region" in value and type(value["region"]) is not str:
                raise ValueError
            return cls(
                project_id=value["project_id"], paid_tier_id=value["paid_tier_id"],
                api_endpoint=value["api_endpoint"],
                account_binding=value["account_binding"], region=value.get("region"),
            )
        except (KeyError, TypeError, ValueError):
            raise ValueError("invalid Google account state") from None

    def to_dict(self) -> dict[str, Any]:
        value = {
            "version": self.version, "access_mode": self.access_mode,
            "project_id": self.project_id, "paid_tier_id": self.paid_tier_id,
            "api_endpoint": self.api_endpoint,
            "account_binding": self.account_binding,
        }
        if self.region is not None:
            value["region"] = self.region
        return value


@dataclass(frozen=True, slots=True)
class OAuthTokens:
    access_token: str = field(repr=False)
    refresh_token: str = field(repr=False)
    expires_at: float
    email: str | None = None
    workspace: str | None = None
    provider_state: GoogleAccountState | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.provider_state is not None:
            if type(self.provider_state) is not GoogleAccountState:
                raise ValueError("invalid OAuth provider state")
            return
        profile = _jwt_payload(self.access_token).get(
            "https://api.openai.com/profile"
        )
        if not self.email and isinstance(profile, Mapping):
            object.__setattr__(self, "email", _first_string(profile, "email"))

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
        *,
        error_type: type[RuntimeError],
    ) -> OAuthTokens:
        access_token = _first_string(value, "access_token", "accessToken", "access")
        refresh_token = _first_string(value, "refresh_token", "refreshToken", "refresh")
        expires_at = value.get(
            "expires_at", value.get("expiresAt", value.get("expires", 0))
        )
        if not access_token or not refresh_token:
            raise error_type("OAuth credentials are incomplete")
        if type(expires_at) not in {int, float}:
            raise error_type("OAuth expiry is invalid")
        if expires_at > 100_000_000_000:
            expires_at /= 1000
        email, workspace = _display_metadata(value)
        state = None
        if "provider_state" in value:
            try:
                state = GoogleAccountState.from_mapping(value["provider_state"])
            except ValueError:
                raise error_type("OAuth provider state is invalid") from None
        return cls(access_token, refresh_token, float(expires_at), email, workspace, state)

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "version": 1,
            "access_token": self.access_token,
            "refresh_token": self.refresh_token,
            "expires_at": self.expires_at,
        }
        if self.email:
            value["email"] = self.email
        if self.workspace:
            value["workspace"] = self.workspace
        if self.provider_state is not None:
            value["provider_state"] = self.provider_state.to_dict()
        return value

    def is_valid(self, *, skew: float = 60) -> bool:
        return self.expires_at > time.time() + skew


@dataclass(frozen=True, slots=True)
class PKCEParameters:
    """The verifier, challenge, and state for one OAuth authorization."""

    verifier: str
    challenge: str
    state: str


def build_pkce_parameters() -> PKCEParameters:
    """Create the PKCE values required by an OAuth authorization request."""

    verifier = secrets.token_urlsafe(32)
    challenge = hashlib.sha256(verifier.encode("ascii")).digest()
    return PKCEParameters(
        verifier=verifier,
        challenge=base64.urlsafe_b64encode(challenge).decode("ascii").rstrip("="),
        state=secrets.token_urlsafe(32),
    )


def _display_metadata(value: Mapping[str, Any]) -> tuple[str | None, str | None]:
    account = value.get("account")
    organization = value.get("organization")
    identity = _jwt_payload(_first_string(value, "id_token", "idToken"))
    email = _first_string(value, "email") or _first_string(identity, "email")
    workspace = _first_string(
        value, "workspace", "organization_name"
    ) or _first_string(identity, "workspace", "organization_name")
    if isinstance(account, Mapping):
        email = email or _first_string(account, "email_address")
        workspace = workspace or _first_string(account, "workspace", "name")
    if isinstance(organization, Mapping):
        workspace = workspace or _first_string(organization, "name")
    return email, workspace


def _first_string(value: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        candidate = value.get(key)
        if type(candidate) is str and candidate:
            return candidate
    return None


@contextmanager
def credential_file_lock(path: str | Path) -> Iterator[None]:
    """Serialize access to one OAuth credential file across processes."""

    credential_path = Path(path)
    credential_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(credential_path.parent, 0o700)
    lock_path = credential_path.with_name(f".{credential_path.name}.lock")
    with lock_path.open("a+") as handle:
        os.chmod(lock_path, 0o600)
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
