"""The one validator and one-shot slot for provider OAuth redirect callbacks.

Every callback path (each loopback listener, and later a submitted URL) feeds
one ``CallbackSlot``. No result, exception, or repr carries input text.
"""

from __future__ import annotations

import asyncio
import hmac
import re
from dataclasses import dataclass, field
from enum import Enum, auto
from urllib.parse import parse_qsl


class LoginError(RuntimeError):
    """Raised for user-facing login failures."""


@dataclass(frozen=True, slots=True)
class CallbackContract:
    """The one redirect a pending login accepts."""

    host: str
    port: int
    path: str
    state: str = field(repr=False)

    @property
    def redirect_uri(self) -> str:
        return f"http://{self.host}:{self.port}{self.path}"


@dataclass(frozen=True, slots=True)
class AuthorizationCode:
    code: str = field(repr=False)
    state: str = field(repr=False)


class Rejected(Enum):
    MALFORMED = "callback_url_invalid"
    STATE_MISMATCH = "state_mismatch"


MAX_CALLBACK_URL_LENGTH = 4096
_BAD_ESCAPE = re.compile(r"%(?![0-9a-fA-F]{2})")
_SUCCESS_REQUIRED = frozenset({"code", "state"})
_SUCCESS_ALLOWED = _SUCCESS_REQUIRED | {"scope", "iss"}
_ERROR_REQUIRED = frozenset({"error", "state"})
_ERROR_ALLOWED = _ERROR_REQUIRED | {"error_description", "error_uri", "iss"}


def _printable_ascii(text: str, *, space: bool) -> bool:
    low = 0x20 if space else 0x21
    return all(low <= ord(char) <= 0x7E for char in text)


def _query_fields(query: str) -> dict[str, str] | None:
    if _BAD_ESCAPE.search(query):
        return None
    try:
        pairs = parse_qsl(query, keep_blank_values=True, strict_parsing=True, errors="strict")
    except ValueError:
        return None
    fields = dict(pairs)
    if len(fields) != len(pairs) or not all(
        _printable_ascii(value, space=True) for value in fields.values()
    ):
        return None
    return fields


def validate_callback(
    contract: CallbackContract, url: str
) -> AuthorizationCode | LoginError | Rejected:
    """Classify one absolute redirect URL. Never raises; never puts input text in a result."""

    if (
        not isinstance(url, str)
        or len(url) > MAX_CALLBACK_URL_LENGTH
        or not _printable_ascii(url, space=False)
        or "#" in url
    ):
        return Rejected.MALFORMED
    prefix = contract.redirect_uri + "?"
    if not url.startswith(prefix):
        return Rejected.MALFORMED
    fields = _query_fields(url[len(prefix):])
    if fields is None:
        return Rejected.MALFORMED
    keys = fields.keys()
    success = _SUCCESS_REQUIRED <= keys <= _SUCCESS_ALLOWED
    if success:
        code = fields["code"]
        if not code or code != code.strip():
            return Rejected.MALFORMED
    elif not (_ERROR_REQUIRED <= keys <= _ERROR_ALLOWED and fields["error"]):
        return Rejected.MALFORMED
    if not hmac.compare_digest(
        fields["state"].encode("ascii"), contract.state.encode("ascii")
    ):
        return Rejected.STATE_MISMATCH
    if success:
        return AuthorizationCode(fields["code"], fields["state"])
    return LoginError("OAuth provider declined authorization")


class SubmitOutcome(Enum):
    ACCEPTED = auto()
    """A valid code was handed to the login."""
    DECLINED = auto()
    """A valid provider error was handed to the login; the login fails."""
    ALREADY_SUBMITTED = auto()
    NOT_OPEN = auto()


class CallbackSlot:
    """Hands the first valid redirect to a waiting login. Event-loop thread only.

    ``offer`` has no await between its check and its set, so when a listener
    and a submission race on one loop, the first wins and the rest get
    ``ALREADY_SUBMITTED``.
    """

    def __init__(self) -> None:
        self._contract: CallbackContract | None = None
        self._result: asyncio.Future[AuthorizationCode] | None = None
        self._closed = False

    def __repr__(self) -> str:
        return f"CallbackSlot(open={self._result is not None})"

    def open(self, contract: CallbackContract) -> None:
        if self._closed or self._result is not None:
            raise RuntimeError("a callback slot serves one login")
        self._contract = contract
        self._result = asyncio.get_running_loop().create_future()

    def offer(self, url: str) -> SubmitOutcome | Rejected:
        if self._contract is None or self._result is None:
            return SubmitOutcome.NOT_OPEN
        if self._result.done():
            return SubmitOutcome.ALREADY_SUBMITTED
        outcome = validate_callback(self._contract, url)
        if isinstance(outcome, Rejected):
            return outcome
        if isinstance(outcome, LoginError):
            self._result.set_exception(outcome)
            return SubmitOutcome.DECLINED
        self._result.set_result(outcome)
        return SubmitOutcome.ACCEPTED

    def fail(self, error: LoginError) -> None:
        """Let a transport end the wait, for example after too many bad callbacks."""

        if self._result is not None and not self._result.done():
            self._result.set_exception(error)

    async def wait(self) -> AuthorizationCode:
        if self._result is None:
            raise LoginError("OAuth callback was not received")
        return await self._result

    def close(self) -> None:
        """Drop the contract (state) and any undelivered code or error."""

        result = self._result
        self._contract = None
        self._result = None
        self._closed = True
        if result is None:
            return
        if not result.done():
            result.cancel()
        elif not result.cancelled():
            result.exception()  # mark a delivered error as retrieved


__all__ = [
    "MAX_CALLBACK_URL_LENGTH",
    "AuthorizationCode",
    "CallbackContract",
    "CallbackSlot",
    "LoginError",
    "Rejected",
    "SubmitOutcome",
    "validate_callback",
]
