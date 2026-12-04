"""Closed synthetic Google wire operations over one injected transport."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import time
import unicodedata
from contextlib import aclosing
from dataclasses import dataclass, field
from email.errors import HeaderParseError
from email.headerregistry import Address
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlencode
from uuid import uuid4

import httpx

from ..core.upstream_response import UpstreamResponse
from ..oauth import (
    _GOOGLE_API_ORIGIN,
    _GOOGLE_IDENTIFIER,
    GoogleAccountState,
    OAuthTokens,
)
from ..protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolUseContent,
)

if TYPE_CHECKING:
    from .google import _GoogleAttemptContext


type GoogleOperation = Literal[
    "token_exchange", "token_refresh", "identity", "load_code_assist", "onboard_post", "onboard_poll",
    "downscope", "fetch_available_models", "fetch_config", "fetch_licenses", "fetch_quota_status",
    "generate_content", "stream_generate_content",
]

_CLOUD = "https://daily-cloudcode-pa.googleapis.com"
_OAUTH = "https://oauth2.googleapis.com/token"
_AICODE = "https://aicode.googleapis.com"
_SCOPE = "https://www.googleapis.com/auth/aicode"
_SCOPES = (
    "https://www.googleapis.com/auth/cloud-platform",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/userinfo.profile",
    "https://www.googleapis.com/auth/cclog",
    "https://www.googleapis.com/auth/experimentsandconfigs",
    _SCOPE,
)
GOOGLE_REDIRECT_URI = "http://localhost:51121/oauth-callback"
_METADATA = {"ideType": "ANTIGRAVITY"}
_USER_AGENT = "zeta-google-g0/1"
_TIMEOUT = httpx.Timeout(30, connect=10)
_MODEL_ID = re.compile(r"[a-z0-9._-]{1,256}")
_MODEL_ENUM = re.compile(r"MODEL_[A-Z0-9_]{1,128}")
_EXPERIENCE = re.compile(r"[ -~]{1,256}")
_BEARER = re.compile(r"[!-~]+")
_OP_NAME = re.compile(r"/v1internal/operations/(?:[A-Za-z0-9_.~-]+/)*[A-Za-z0-9_.~-]+")
# Status name -> (canonical RPC code, HTTP equivalent). The scope error is HTTP-only.
_RPC = {
    "CANCELLED": (1, 499), "UNKNOWN": (2, 500), "INVALID_ARGUMENT": (3, 400),
    "DEADLINE_EXCEEDED": (4, 504), "NOT_FOUND": (5, 404), "ALREADY_EXISTS": (6, 409),
    "PERMISSION_DENIED": (7, 403), "RESOURCE_EXHAUSTED": (8, 429),
    "FAILED_PRECONDITION": (9, 400), "ABORTED": (10, 409), "OUT_OF_RANGE": (11, 400),
    "UNIMPLEMENTED": (12, 501), "INTERNAL": (13, 500), "UNAVAILABLE": (14, 503),
    "DATA_LOSS": (15, 500), "UNAUTHENTICATED": (16, 401),
    "ACCESS_TOKEN_SCOPE_INSUFFICIENT": (None, 403),
}


@dataclass(frozen=True, slots=True)
class GooglePublicClientConfig:
    client_id: str = field(repr=False)
    client_secret: str = field(repr=False)


class GoogleWireError(RuntimeError):
    def __init__(
        self, operation: GoogleOperation, kind: str, http_status: int | None = None,
        *, wire_code: str | None = None,
    ) -> None:
        self.operation = operation
        self.kind = kind
        self.http_status = http_status
        self.upstream_response = UpstreamResponse(http_status) if http_status is not None else None
        self.wire_code = wire_code
        super().__init__(operation, kind, http_status, wire_code)


class _Invalid(ValueError):
    pass


def _shape(obj: object, required: str = "", optional: str = "") -> dict:
    needed = set(required.split())
    if type(obj) is not dict or not needed <= obj.keys() <= needed | set(optional.split()):
        raise _Invalid
    return obj


def _matching(value: object, pattern: re.Pattern[str]) -> str:
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise _Invalid
    return value


def _string(value: object) -> str:
    if type(value) is not str or not value:
        raise _Invalid
    return value


def _entries(value: object, cap: int) -> list:
    if type(value) is not list or not 1 <= len(value) <= cap:
        raise _Invalid
    return value


def _unique(keyed):
    result = {}
    for key, value in keyed:
        if key in result:
            raise _Invalid
        result[key] = value
    return result


def _bool(value: object) -> bool:
    if type(value) is not bool:
        raise _Invalid
    return value


def _validate_strings(value: object) -> None:
    if isinstance(value, str):
        if any(unicodedata.category(ch) in {"Cc", "Cf", "Cs"} for ch in value):
            raise _Invalid
    elif isinstance(value, dict):
        for key, item in value.items():
            _validate_strings(key)
            _validate_strings(item)
    elif isinstance(value, list):
        for item in value:
            _validate_strings(item)
    elif isinstance(value, float):
        # No accepted operation has a floating point field.
        raise _Invalid


def _parse(body: bytes) -> dict:
    data = json.loads(body.decode("utf-8"), object_pairs_hook=_unique)
    _validate_strings(data)
    if type(data) is not dict:
        raise _Invalid
    return data


def _message(body: dict, key: str) -> None:
    if key in body:
        value = body[key]
        if type(value) is not str or len(value.encode()) > 8192:
            raise _Invalid


def _status_kind(code: int) -> str:
    if code == 401:
        return "login_required"
    if code == 403:
        return "denied"
    if code in {408, 425, 429} or 500 <= code <= 599:
        return "transient"
    return "terminal"


def _rpc_status(body: object, http_status: int) -> tuple[str, int]:
    obj = _shape(body, "code status", "message")
    code, status = obj["code"], obj["status"]
    if type(code) is not int or type(status) is not str or status not in _RPC:
        raise _Invalid
    canonical, mapped = _RPC[status]
    if code not in (canonical, mapped) or not (200 <= http_status <= 299 or http_status == mapped):
        raise _Invalid
    _message(obj, "message")
    return status, mapped


def _oauth_error(body: dict, status: int) -> str:
    if status == 200:
        return "protocol"
    obj = _shape(body, "error", "error_description")
    error = _matching(obj["error"], re.compile(r"[A-Za-z0-9_.-]{1,128}"))
    _message(obj, "error_description")
    if error == "invalid_grant":
        return "login_required"
    if error in {"temporarily_unavailable", "server_error"}:
        return "transient"
    return _status_kind(status)


def _wire_result(op: str, status: int, body: dict, *, oauth: bool) -> dict:
    if "error" in body:
        if oauth:
            raise GoogleWireError(op, _oauth_error(body, status), status)
        _shape(body, "error", "done" if op in {"onboard_post", "onboard_poll"} else "")
        if "done" in body and body["done"] is not True:
            raise _Invalid
        wire_code, mapped = _rpc_status(body["error"], status)
        if "done" in body:
            wire_code = "onboarding_completed"
        raise GoogleWireError(op, _status_kind(mapped), status, wire_code=wire_code)
    if status != 200:
        raise _Invalid
    return body


def _check_content_type(response: httpx.Response, media: str) -> None:
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise _Invalid
    content_type = response.headers.get("content-type", "")
    if re.fullmatch(rf'{media}(?:\s*;\s*charset\s*=\s*(?:utf-8|"utf-8"))?', content_type, re.IGNORECASE) is None:
        raise _Invalid


async def _body(response: httpx.Response, cap: int) -> bytes:
    _check_content_type(response, "application/json")
    if response.is_stream_consumed:
        if len(response.content) > cap:
            raise _Invalid
        return response.content
    data = bytearray()
    async for chunk in response.aiter_raw():
        data.extend(chunk[: cap + 1 - len(data)])
        if len(data) > cap:
            raise _Invalid
    return bytes(data)


def _token_reply(body: dict, *, exchange: bool, downscope: bool) -> tuple[str, str | None, int]:
    required = "access_token expires_in" + (" refresh_token" if exchange else "")
    optional = "token_type scope" + (" refresh_token" if not exchange and not downscope else "")
    _shape(body, required, optional)
    token = _matching(body["access_token"], _BEARER)
    refresh = _string(body["refresh_token"]) if "refresh_token" in body else None
    expiry = body["expires_in"]
    if type(expiry) is not int or not 1 <= expiry <= 86400:
        raise _Invalid
    if "token_type" in body and _string(body["token_type"]).lower() != "bearer":
        raise _Invalid
    if "scope" in body:
        scopes = _string(body["scope"]).split(" ")
        allowed = {_SCOPE} if downscope else set(_SCOPES)
        if len(set(scopes)) != len(scopes) or not {_SCOPE} <= set(scopes) <= allowed:
            raise _Invalid
    return token, refresh, expiry


def _identity(body: dict) -> tuple[str, str]:
    _shape(body, "id email verified_email")
    subject = _matching(body["id"], re.compile(r"[0-9]{1,128}"))
    email = _matching(body["email"], re.compile(r"[!-~]{1,240}"))
    if email.count("@") != 1 or ".." in email or any(ch in email for ch in '/\\:*?"<>|'):
        raise _Invalid
    try:
        parsed = Address(addr_spec=email)
    except HeaderParseError:
        raise _Invalid from None
    if parsed.addr_spec != email or not parsed.username or not parsed.domain:
        raise _Invalid
    if body["verified_email"] is not True:
        raise GoogleWireError("identity", "denied" if body["verified_email"] is False else "protocol")
    return email, hashlib.sha256(f"antigravity-google-subject:{subject}".encode()).hexdigest()


def _identifier(value: object) -> str:
    return _matching(value, _GOOGLE_IDENTIFIER)


def _tier(obj: object) -> str:
    return _identifier(_shape(obj, "id")["id"])


def _allowed(obj: object) -> tuple[str, bool]:
    entry = _shape(obj, "id", "isDefault")
    return _identifier(entry["id"]), _bool(entry.get("isDefault", False))


def _ineligible(obj: object) -> tuple[str, str]:
    entry = _shape(obj, "tierId reasonCode")
    return _identifier(entry["tierId"]), _identifier(entry["reasonCode"])


@dataclass(frozen=True, slots=True)
class _Tiers:
    paid: str | None
    current: str | None
    defaults: frozenset[str]
    blocked: frozenset[str]


def _parse_tiers(body: dict) -> _Tiers:
    allowed = _unique(map(_allowed, _entries(body["allowedTiers"], 64))) if "allowedTiers" in body else {}
    blocked = (
        _unique(map(_ineligible, _entries(body["ineligibleTiers"], 64)))
        if "ineligibleTiers" in body else {}
    )
    paid = _tier(body["paidTier"]) if "paidTier" in body else None
    current = _tier(body["currentTier"]) if "currentTier" in body else None
    if "projectValidationError" in body:
        _identifier(_shape(body["projectValidationError"], "reasonCode")["reasonCode"])
        raise GoogleWireError("load_code_assist", "denied")
    defaults = frozenset(tier for tier, default in allowed.items() if default)
    return _Tiers(paid, current, defaults, frozenset(blocked))


def _tier_candidates(tiers: _Tiers, project: str | None) -> set[str] | frozenset[str]:
    if project is None:
        preferred = {tier for tier in (tiers.paid, tiers.current) if tier is not None} - tiers.blocked
        return preferred or tiers.defaults - tiers.blocked
    selected = (tiers.paid if tiers.paid != "free-tier" else None) or tiers.current
    return {selected} if selected else tiers.defaults


def _selected_tier(tiers: _Tiers, project: str | None) -> str:
    candidates = _tier_candidates(tiers, project)
    if len(candidates) > 1:
        raise _Invalid
    if not candidates and project is not None:
        raise _Invalid
    selected = next(iter(candidates), None)
    if selected is None or selected in tiers.blocked:
        raise GoogleWireError("load_code_assist", "denied")
    return selected


@dataclass(frozen=True, slots=True)
class _Setup:
    project: str | None
    tier: str
    region: str | None
    origin: str


def _setup(body: dict) -> _Setup:
    _shape(body, optional=(
        "cloudaicompanionProject paidTier currentTier allowedTiers ineligibleTiers "
        "region endpointUrl projectValidationError"
    ))
    project = _identifier(body["cloudaicompanionProject"]) if "cloudaicompanionProject" in body else None
    region = _identifier(body["region"]) if "region" in body else None
    origin = _matching(body.get("endpointUrl", _CLOUD), _GOOGLE_API_ORIGIN)
    if len(origin) > 261:
        raise _Invalid
    return _Setup(project, _selected_tier(_parse_tiers(body), project), region, origin)


def _progress(body: dict) -> tuple[str | None, str | None]:
    if _bool(body.get("done", False)):
        _shape(body, "done response")
        return _identifier(_shape(body["response"], "cloudaicompanionProject")["cloudaicompanionProject"]), None
    name = _matching(_shape(body, "name", "done")["name"], _OP_NAME)
    if len(name) > 512 or {".", ".."}.intersection(name.split("/")):
        raise _Invalid
    return None, name


def _onboard_fallback(error: GoogleWireError) -> bool:
    if error.kind == "protocol" or error.wire_code == "onboarding_completed":
        return False
    status = _RPC[error.wire_code][1] if error.wire_code in _RPC else error.http_status
    return status in {404, 405, 501}


def _enum(value: object) -> str:
    enum = _matching(value, _MODEL_ENUM)
    if enum == "MODEL_UNSPECIFIED":
        raise _Invalid
    return enum


def _models(body: dict) -> dict[str, str]:
    models = _shape(body, "models")["models"]
    if type(models) is not dict or not 1 <= len(models) <= 1024:
        raise _Invalid
    return {_matching(key, _MODEL_ID): _enum(_shape(value, "model")["model"]) for key, value in models.items()}


def _experience(obj: object) -> tuple[str, str, str, bool]:
    item = _shape(obj, "name model surfaceConfig", "disabled")
    return (
        _matching(item["name"], _EXPERIENCE),
        _matching(_shape(item["model"], "modelId")["modelId"], _MODEL_ID),
        _enum(_shape(item["surfaceConfig"], "clientModelEnumName")["clientModelEnumName"]),
        _bool(item.get("disabled", False)),
    )


def _experiences(body: dict) -> dict[str, str]:
    _shape(body, "agySurfaceConfig availableExperiences")
    surface = _shape(body["agySurfaceConfig"], "agentExperiences")
    agent = _shape(surface["agentExperiences"], "experienceNames", "defaultExperience")
    names = agent["experienceNames"]
    if type(names) is not list or len(names) > 1024:
        raise _Invalid
    selected = _unique((_matching(name, _EXPERIENCE), None) for name in names)
    if "defaultExperience" in agent:
        selected[_matching(agent["defaultExperience"], _EXPERIENCE)] = None
    rows = tuple(map(_experience, _entries(body["availableExperiences"], 1024)))
    by_name = _unique((name, model) for name, model, _, _ in rows)
    _unique((model, None) for model in by_name.values())
    if not selected.keys() <= by_name.keys():
        raise _Invalid
    accepted = {model: enum for name, model, enum, disabled in rows if name in selected and not disabled}
    if not accepted:
        raise _Invalid
    return accepted


def _licenses(body: dict) -> frozenset[str]:
    values = _entries(_shape(body, "licenses")["licenses"], 16)
    return frozenset(_unique((_identifier(_shape(e, "userTier")["userTier"]), None) for e in values))


def _quota(body: dict) -> None:
    _shape(_shape(body, "quotaSummary")["quotaSummary"])


class GoogleWire:
    def __init__(self, config: GooglePublicClientConfig, transport: httpx.AsyncBaseTransport) -> None:
        self._config = config
        self._transport = transport

    async def _request(self, op, parser, url, *, token=None, form=None, payload=None, project=None):
        headers = {"Accept": "application/json", "Accept-Encoding": "identity", "User-Agent": _USER_AGENT}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        if project is not None:
            headers["X-Goog-User-Project"] = project
        request = httpx.Request(
            "GET" if form is None and payload is None else "POST", url,
            data=form, json=payload, headers=headers, extensions={"timeout": _TIMEOUT.as_dict()},
        )
        status = None
        try:
            async with asyncio.timeout(30):
                # Send directly to the injected seam: no ambient client, redirect or URL logging.
                response = await self._transport.handle_async_request(request)
                try:
                    status = response.status_code
                    if not 200 <= status <= 599 or 300 <= status <= 399:
                        raise _Invalid
                    body = _parse(await _body(response, 1048576 if status < 300 else 65536))
                finally:
                    await response.aclose()
                return parser(_wire_result(op, status, body, oauth=form is not None))
        except (TimeoutError, OSError, httpx.HTTPError):
            kind = "transient"
        except (ValueError, RecursionError):
            kind = "protocol"
        # Raise outside the handler so provider data cannot appear in exception context.
        raise GoogleWireError(op, kind, status if status is not None and 100 <= status <= 599 else None)

    def generate_content(self, context: _GoogleAttemptContext, session_id: str, prepared: bytes) -> asyncio.Task[httpx.Response]:
        return self._generation_request(context, session_id, prepared, stream=False)

    def stream_generate_content(self, context: _GoogleAttemptContext, session_id: str, prepared: bytes) -> asyncio.Task[httpx.Response]:
        return self._generation_request(context, session_id, prepared, stream=True)

    def _generation_request(
        self, context: _GoogleAttemptContext, session_id: str, prepared: bytes, *, stream: bool,
    ) -> asyncio.Task[httpx.Response]:
        path = "streamGenerateContent?alt=sse" if stream else "generateContent"
        # The inner request is validated before credential acquisition.
        metadata = _compact({
            "project": context.project, "model": _matching(context.model, _MODEL_ID),
            "sessionId": session_id, "requestId": f"req_{uuid4().hex}",
        })
        content = metadata[:-1] + b',"request":' + prepared + b"}"
        if len(content) > _GENERATION_CAP:
            raise _Invalid
        request = httpx.Request(
            "POST", f"{context.endpoint}/v1alpha:{path}", content=content,
            headers={
                "Accept": "text/event-stream" if stream else "application/json",
                "Accept-Encoding": "identity", "User-Agent": "zeta-google-g1/1",
                "Authorization": f"Bearer {context.downscoped_token}",
                "X-Goog-User-Project": context.project, "Content-Type": "application/json",
            }, extensions={"timeout": _TIMEOUT.as_dict()},
        )
        # Eager start hands the request to the transport before the credential guard releases.
        return asyncio.Task(self._transport.handle_async_request(request), loop=asyncio.get_running_loop(), eager_start=True)

    def authorization_url(self, state: str, challenge: str, redirect: str) -> str:
        if redirect != GOOGLE_REDIRECT_URI:
            raise GoogleWireError("token_exchange", "protocol")
        return "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode({
            "client_id": self._config.client_id, "response_type": "code", "access_type": "offline",
            "prompt": "consent", "scope": " ".join(_SCOPES), "state": state,
            "code_challenge": challenge, "code_challenge_method": "S256", "redirect_uri": redirect,
        })

    async def _oauth(self, op, **form):
        return await self._request(
            op, lambda body: _token_reply(body, exchange=op == "token_exchange", downscope=op == "downscope"),
            _OAUTH, form={"client_id": self._config.client_id, "client_secret": self._config.client_secret, **form},
        )

    async def login(self, _client, code: str, _state: str, verifier: str, redirect: str) -> OAuthTokens:
        if redirect != GOOGLE_REDIRECT_URI or not re.fullmatch(r"[A-Za-z0-9._~-]{43,128}", verifier) or not code:
            raise GoogleWireError("token_exchange", "protocol")
        access, refresh, ttl = await self._oauth(
            "token_exchange", code=code, grant_type="authorization_code", redirect_uri=redirect, code_verifier=verifier,
        )
        expires_at = time.time() + ttl
        email, binding = await self._request(
            "identity", _identity, "https://www.googleapis.com/oauth2/v2/userinfo?alt=json", token=access,
        )
        setup = await self._load(access)
        project = setup.project or await self._onboard(access, setup)
        final = await self._load(access, project)
        if final.project != project:
            raise GoogleWireError("load_code_assist", "protocol")
        assert refresh is not None
        return OAuthTokens(
            access, refresh, expires_at, email=email,
            provider_state=GoogleAccountState(project, final.tier, final.origin, binding, final.region),
        )

    async def _load(self, access: str, project: str | None = None) -> _Setup:
        body = {"metadata": _METADATA, "mode": "FULL_ELIGIBILITY_CHECK"}
        if project is not None:
            body["cloudaicompanionProject"] = project
        return await self._request(
            "load_code_assist", _setup, _CLOUD + "/v1internal:loadCodeAssist", token=access, payload=body,
        )

    async def _onboard(self, access: str, setup: _Setup) -> str:
        origin = setup.origin
        payload = {"tierId": setup.tier, "metadata": _METADATA}
        op = "onboard_post"
        try:
            async with asyncio.timeout(30):
                try:
                    project, name = await self._post_onboard(origin, access, payload)
                except GoogleWireError as exc:
                    if origin == _CLOUD or not _onboard_fallback(exc):
                        raise
                    origin = _CLOUD
                    project, name = await self._post_onboard(origin, access, payload)
                op = "onboard_poll"
                for _ in range(30):
                    if project is not None:
                        return project
                    prior = name
                    await asyncio.sleep(1)
                    project, name = await self._request(op, _progress, origin + prior, token=access)
                    if name is not None and name != prior:
                        raise GoogleWireError(op, "protocol")
                if project is not None:
                    return project
        except TimeoutError:
            pass
        raise GoogleWireError(op, "transient")

    async def _post_onboard(self, origin, access, payload):
        return await self._request("onboard_post", _progress, origin + "/v1internal:onboardUser", token=access, payload=payload)

    async def refresh(self, refresh_token: str) -> OAuthTokens:
        access, rotated, ttl = await self._oauth("token_refresh", grant_type="refresh_token", refresh_token=refresh_token)
        # Refresh has no verified identity; AccountCredentials preserves it at publication.
        return OAuthTokens(access, rotated or refresh_token, time.time() + ttl)

    async def downscope(self, refresh_token: str) -> tuple[str, int]:
        access, _, ttl = await self._oauth("downscope", grant_type="refresh_token", refresh_token=refresh_token, scope=_SCOPE)
        return access, ttl

    async def catalog(self, access: str, downscoped: str, project: str) -> tuple[frozenset[str], frozenset[str]]:
        models = await self._request(
            "fetch_available_models", _models, _CLOUD + "/v1internal:fetchAvailableModels",
            token=access, payload={"project": project},
        )
        experiences = await self._request(
            "fetch_config", _experiences, _AICODE + "/v1alpha:fetchConfig", token=downscoped, project=project,
        )
        licenses = await self._request(
            "fetch_licenses", _licenses, _AICODE + "/v1alpha:fetchLicenses", token=downscoped, project=project,
        )
        await self._request(
            "fetch_quota_status", _quota, _AICODE + "/v1alpha:fetchQuotaStatus", token=downscoped, project=project,
        )
        return frozenset(model for model, enum in experiences.items() if models.get(model) == enum), licenses


# Generation permits ordinary JSON text and schema data, unlike the g0 RPCs.
_GENERATION_CAP = 8 * 1024 * 1024
_FIELD_CAP = 1024 * 1024
_USAGE_CAP = 9_007_199_254_740_991
_CALL_ID = re.compile(r"[!-~]{1,256}")
_FUNCTION_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,127}")
_FINISH = {"STOP": "stop", "FUNCTION_CALL": "tool_calls", "MAX_TOKENS": "length", "SAFETY": "content_filter"}


def _generation_json(value, depth=0):
    if isinstance(value, (dict, list)) and depth >= 64:
        raise _Invalid
    if isinstance(value, dict):
        for key, child in value.items():
            _generation_json(key, depth + 1)
            _generation_json(child, depth + 1)
    elif isinstance(value, list):
        for child in value:
            _generation_json(child, depth + 1)
    elif isinstance(value, str):
        if len(value.encode()) > _FIELD_CAP:
            raise _Invalid
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise _Invalid
    elif value is not None and type(value) not in (bool, int):
        raise _Invalid
    return value


def _compact(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _generation_part(part: object) -> TextContent | ToolUseContent:
    if type(part) is dict and part.keys() == {"text"}:
        if type(part["text"]) is not str:
            raise _Invalid
        return TextContent(part["text"])
    call = _shape(_shape(part, "functionCall")["functionCall"], "id name args")
    args = call["args"]
    if type(args) is not dict or len(_compact(args)) > _FIELD_CAP:
        raise _Invalid
    return ToolUseContent(ToolCall(_matching(call["id"], _CALL_ID), _matching(call["name"], _FUNCTION_NAME), args))


def _generation_candidate(obj: dict) -> dict:
    candidates = _entries(obj["candidates"], 1)
    candidate = _shape(candidates[0], "index", "content finishReason")
    if type(candidate["index"]) is not int or candidate["index"] != 0:
        raise _Invalid
    return candidate


def _generation_parts(value: object) -> list[TextContent | ToolUseContent]:
    content = _shape(value, "role parts")
    if content["role"] != "model":
        raise _Invalid
    return [_generation_part(part) for part in _entries(content["parts"], 256)]


class _GenerationResult:
    def __init__(self) -> None:
        self.parts: list[TextContent | ToolUseContent] = []
        self.calls: set[str] = set()

    def append(self, part: TextContent | ToolUseContent) -> None:
        if isinstance(part, ToolUseContent):
            call_id = part.tool_call.id
            if call_id in self.calls or len(self.calls) == 256:
                raise _Invalid
            self.calls.add(call_id)
        self.parts.append(part)

    def finish(self, reason: object, usage: object) -> StreamEvent:
        if type(reason) is not str or reason not in _FINISH or not self.parts:
            raise _Invalid
        if (reason == "FUNCTION_CALL" and len(self.calls) != len(self.parts)) or (reason != "FUNCTION_CALL" and self.calls):
            raise _Invalid
        obj = _shape(usage, "promptTokenCount candidatesTokenCount totalTokenCount")
        if any(type(value) is not int or not 0 <= value <= _USAGE_CAP for value in obj.values()):
            raise _Invalid
        prompt, completion, total = (obj[key] for key in ("promptTokenCount", "candidatesTokenCount", "totalTokenCount"))
        if total != prompt + completion:
            raise _Invalid
        return StreamEvent(StreamEventType.MESSAGE_END, message=Message(MessageRole.ASSISTANT, self.parts), data={
            "stop_reason": _FINISH[reason],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total},
        })


def _decode_generation(raw: bytes) -> dict:
    return _shape(_generation_json(json.loads(raw.decode(), object_pairs_hook=_unique)), "candidates", "usageMetadata")


def _nonstream_generation(raw: bytes) -> StreamEvent:
    obj = _shape(_decode_generation(raw), "candidates usageMetadata")
    candidate = _shape(_generation_candidate(obj), "index content finishReason")
    result = _GenerationResult()
    for part in _generation_parts(candidate["content"]):
        result.append(part)
    return result.finish(candidate["finishReason"], obj["usageMetadata"])


async def _raw_chunks(response: httpx.Response):
    if response.is_stream_consumed:
        yield response.content
    else:
        async for chunk in response.aiter_raw():
            yield chunk


async def _sse_records(response: httpx.Response):
    pending = bytearray()
    total = count = 0
    async for chunk in _raw_chunks(response):
        total += len(chunk)
        if total > _GENERATION_CAP:
            raise _Invalid
        cursor = 0
        while cursor < len(chunk):
            end = chunk.find(b"\n", cursor)
            stop = end + 1 if end >= 0 else len(chunk)
            if len(pending) + stop - cursor > _FIELD_CAP:
                raise _Invalid
            pending.extend(chunk[cursor:stop])
            cursor = stop
            if pending.endswith(b"\r\n\r\n"):
                count += 1
                if count > 8192:
                    raise _Invalid
                yield bytes(pending)
                pending.clear()
    if pending:
        raise _Invalid


async def _stream_generation(response: httpx.Response):
    result = _GenerationResult()
    terminal = None
    done = False
    async for record in _sse_records(response):
        if terminal is not None:
            if done or record != b"event: done\r\ndata: [DONE]\r\n\r\n":
                raise _Invalid
            done = True
            continue
        prefix = b"event: message\r\ndata: "
        if not record.startswith(prefix):
            raise _Invalid
        data = record[len(prefix):-4]
        if not data.startswith(b"{") or not data.endswith(b"}") or b"\r" in data or b"\n" in data:
            raise _Invalid
        obj = _decode_generation(data)
        candidate = _generation_candidate(obj)
        if "usageMetadata" in obj:
            _shape(candidate, "index finishReason")
            terminal = result.finish(candidate["finishReason"], obj["usageMetadata"])
            continue
        for part in _generation_parts(_shape(candidate, "index content")["content"]):
            result.append(part)
            if isinstance(part, TextContent):
                yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta=part.text)
            else:
                yield StreamEvent(StreamEventType.MESSAGE_UPDATE, tool_call=part.tool_call)
    if not done:
        raise _Invalid
    yield terminal


async def generation_events(response: httpx.Response, *, stream: bool):
    status = response.status_code
    if status != 200:
        if not 400 <= status <= 599:
            raise _Invalid
        operation = "stream_generate_content" if stream else "generate_content"
        _wire_result(operation, status, _parse(await _body(response, 65536)), oauth=False)
        raise _Invalid
    if not stream:
        yield _nonstream_generation(await _body(response, _GENERATION_CAP))
        return
    _check_content_type(response, "text/event-stream")
    async with aclosing(_stream_generation(response)) as events:
        async for event in events:
            yield event
