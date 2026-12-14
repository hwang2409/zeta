"""The fixed r10 Responses grammar and a byte-preserving SSE validator."""
from __future__ import annotations

import base64
import binascii
import ipaddress
import json
import math
import re
from collections.abc import AsyncIterator
from functools import cache
from importlib.resources import files

from ..providers.transport import CODEX_STREAM_BYTES
from ..telemetry.attempt_output import AttemptOutput

MODEL = "gpt-5.6-luna"
MIB = 1 << 20
BODY = 8 * MIB


class InvalidResponses(ValueError):
    pass


class ResponsesLimit(InvalidResponses):
    pass


def _reject_constant(_: str) -> None:
    raise InvalidResponses


class _Json:
    """Drive the strict stdlib scalar decoder without losing member token offsets."""

    def __init__(self, data: bytes, *, depth: int, values: int, key_bytes: int) -> None:
        self.text = data.decode("utf-8")
        self.depth, self.values, self.key_bytes = depth, values, key_bytes
        self.i = 0
        self.model_span: tuple[int, int] | None = None
        self.decoder = json.JSONDecoder(parse_constant=_reject_constant)

    def load(self):
        value = self._value(1)
        self._skip()
        if self.i != len(self.text):
            raise InvalidResponses
        return value

    def _skip(self) -> None:
        while self.i < len(self.text) and self.text[self.i] in " \t\r\n":
            self.i += 1

    def _eat(self, token: str) -> bool:
        self._skip()
        if self.text.startswith(token, self.i):
            self.i += len(token)
            return True
        return False

    def _scalar(self, max_bytes: int):
        value, self.i = self.decoder.raw_decode(self.text, self.i)
        if isinstance(value, str) and len(value.encode("utf-8")) > max_bytes:
            raise ResponsesLimit
        if isinstance(value, float) and not math.isfinite(value):
            raise InvalidResponses
        return value

    def _value(self, depth: int, *, image: bool = False):
        self.values -= 1
        if not self.values >= 0 or depth > self.depth:
            raise ResponsesLimit
        if self._eat("{"):
            return self._object(depth)
        if self._eat("["):
            return self._array(depth)
        return self._scalar(BODY if image else MIB)

    def _object(self, depth: int) -> dict:
        result = {}
        if self._eat("}"):
            return result
        while True:
            if len(result) == 10_000:
                raise ResponsesLimit
            self._skip()
            if not self.text.startswith('"', self.i):
                raise InvalidResponses
            key = self._scalar(self.key_bytes)
            if key in result or not self._eat(":"):
                raise InvalidResponses
            self._skip()
            start = self.i
            result[key] = self._value(depth + 1, image=key == "image_url")
            if depth == 1 and key == "model":
                self.model_span = start, self.i
            if self._eat("}"):
                return result
            if not self._eat(","):
                raise InvalidResponses

    def _array(self, depth: int) -> list:
        result = []
        if self._eat("]"):
            return result
        while True:
            if len(result) == 10_000:
                raise ResponsesLimit
            result.append(self._value(depth + 1))
            if self._eat("]"):
                return result
            if not self._eat(","):
                raise InvalidResponses


def _json(data: bytes, *, depth: int = 64, values: int = 100_000, key_bytes: int = MIB) -> _Json:
    return _Json(data, depth=depth, values=values, key_bytes=key_bytes)


@cache
def _catalog() -> dict:
    return json.loads(files(__package__).joinpath("data/codex_wire_catalog.json").read_bytes())


_DNS = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
_HTTPS = re.compile(r"https://(\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.-]+)(?::443)?((?:/[A-Za-z0-9._~!$&'()*+,;=:@/%-]*)?)")
_PATH_PERCENT = re.compile(r"%(?![0-9A-Fa-f]{2})")
_DATA_IMAGE = re.compile(r"data:image/(?:png|jpeg|gif|webp);base64,")


def _https(value: str, *, dns_only: bool = False) -> bool:
    match = _HTTPS.fullmatch(value) if len(value) <= 2048 else None
    if match is None or _PATH_PERCENT.search(match[2]):
        return False
    host = match[1]
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return len(host) <= 253 and all(_DNS.fullmatch(label) for label in host.split(".")) and not re.fullmatch(r"[0-9.]+", host)
    return not dns_only and ip.is_global and not any((ip.is_private, ip.is_loopback, ip.is_link_local, ip.is_multicast, ip.is_reserved, ip.is_unspecified))


def _image(value: str) -> bool:
    match = _DATA_IMAGE.match(value) if len(value) <= BODY else None
    if match is None:
        return _https(value)
    payload = value[match.end():]
    if not payload or not payload.isascii() or len(payload) % 4:
        return False
    try:
        return base64.b64encode(base64.b64decode(payload, validate=True)).decode("ascii") == payload
    except binascii.Error:
        return False


def _short(value: str, limit: int) -> bool:
    return 1 <= len(value.encode("utf-8")) <= limit and not re.search(r"[\x00-\x1f\x7f]", value)


def _nested_object(value: str) -> bool:
    return isinstance(_json(value.encode("utf-8"), depth=32, values=10_000).load(), dict)


_LEAVES = {
    "identifier": lambda v: _short(v, 256), "agent_name": lambda v: _short(v, 128),
    "text": lambda v: len(v.encode("utf-8")) <= MIB,
    "custom_input_output": lambda v: len(v.encode("utf-8")) <= MIB,
    "encrypted_content": lambda v: len(v.encode("utf-8")) <= MIB,
    "function_arguments": lambda v: len(v.encode("utf-8")) <= MIB and _nested_object(v),
    "git_hash": lambda v: re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", v),
    "lark_definition": lambda v: 1 <= len(v.encode("utf-8")) <= 262_144 and "\0" not in v,
    "image_url": _image, "audio_url": _https,
    "file_id": lambda v: 1 <= len(v.encode("utf-8")) <= 256,
    "workspace_path": lambda v: len(v.encode("utf-8")) <= 4096 and "\0" not in v and (
        v == "/" or v.startswith("/") and all(part not in {"", ".", ".."} for part in v[1:].split("/"))
    ),
    "remote_name": lambda v: re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", v),
    "sanitized_remote_url": lambda v: _https(v, dns_only=True),
    "turn_trigger": lambda v: v in {"user", "resume", "follow_up", "compact", "review", "guardian", "memory_consolidation"},
}


class _Grammar:
    def __init__(self, route: str) -> None:
        self.route = route
        self.unions = _catalog()["unions"]

    def request(self, value: object) -> None:
        self.object(value, _catalog()["request"])

    def object(self, value: object, spec: dict, common: dict | None = None) -> None:
        required, optional = set(spec["required"]), set(spec["optional"])
        if not isinstance(value, dict) or not required <= value.keys() <= required | optional:
            raise InvalidResponses
        if "exactly_one" in spec and len(value.keys() & set(spec["exactly_one"])) != 1:
            raise InvalidResponses
        fields = spec["fields"] if common is None else common | spec["fields"]
        for key, item in value.items():
            self.value(item, fields[key])
        if "content_types" in spec and any(part["type"] not in spec["content_types"] for part in value["content"]):
            raise InvalidResponses

    def union(self, value: object, name: str) -> None:
        if not isinstance(value, dict):
            raise InvalidResponses
        spec = self.unions[name]
        if "discriminator" not in spec:
            self.object(value, spec)
            return
        tag = value.get(spec["discriminator"])
        if not isinstance(tag, str) or tag not in spec["variants"]:
            raise InvalidResponses
        form = spec["variants"][tag]
        if "role_variants" not in form:
            self.object(value, form)
        else:
            role = value.get("role")
            if not isinstance(role, str) or role not in form["role_variants"]:
                raise InvalidResponses
            self.object(value, form["role_variants"][role], form["common"])

    def value(self, item, spec: dict) -> None:
        for key in ("const", "enum", "leaf", "union", "one_of", "integer", "encoding", "rule", "type"):
            if key in spec:
                if not self._check(key, item, spec):
                    raise InvalidResponses
                return
        raise ValueError("invalid Responses catalog entry")

    def _check(self, kind: str, item, spec: dict) -> bool:
        arg = spec[kind]
        if kind == "const":
            return type(item) is type(arg) and item == arg
        if kind == "enum":
            return any(type(item) is type(choice) and item == choice for choice in arg)
        if kind == "leaf":
            if arg == "json_schema":
                return isinstance(item, dict) and _schema(item)
            return isinstance(item, str) and bool(_LEAVES[arg](item))
        if kind == "union":
            self.union(item, arg)
        elif kind == "one_of":
            return sum(self.accepts(item, form) for form in arg) == 1
        elif kind == "integer":
            return type(item) is int and arg["min"] <= item <= {"u64": 2**64 - 1, "i64": 2**63 - 1}[arg["max"]]
        elif kind == "encoding":
            if arg != "ASCII JSON string" or not isinstance(item, str) or not item.isascii():
                return False
            self.union(_json(item.encode("ascii")).load(), spec["parsed_union"])
        elif kind == "rule":
            return self._rule(item, arg)
        else:
            return self._typed(item, arg, spec)
        return True

    def accepts(self, item, spec: dict) -> bool:
        try:
            self.value(item, spec)
        except InvalidResponses:
            return False
        return True

    def _rule(self, item, name: str) -> bool:
        if name == "finite non-negative fractional Unix seconds":
            return type(item) in {int, float} and 0 <= item <= 253402300799.999999
        if name == "must equal request remote-model after canonical model resolution":
            return item == MODEL
        if name == "canonical codex:<account>/<remote-model>; replace only with its catalog-accepted remote model":
            return item == self.route
        raise ValueError("invalid Responses catalog rule")

    def _typed(self, item, kind: str, spec: dict) -> bool:
        if kind == "boolean":
            return type(item) is bool
        if kind == "array":
            if not isinstance(item, list) or spec.get("unique") and len(item) != len({str(x) for x in item}):
                return False
            for part in item:
                self.value(part, spec["items"])
        elif kind == "object":
            self.object(item, spec)
        elif kind == "map":
            if not isinstance(item, dict):
                return False
            for key, value in item.items():
                self.value(key, {"leaf": spec["key_leaf"]})
                self.value(value, {"union": spec["value_union"]} if "value_union" in spec else {"leaf": spec["value_leaf"]})
        else:
            raise ValueError("invalid Responses catalog type")
        return True


def _schema(value: dict) -> bool:
    encoded = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(encoded) > MIB:
        raise ResponsesLimit
    _json(encoded, depth=32, values=10_000, key_bytes=256).load()
    return True


def rewrite_request(data: bytes, route: str) -> bytes:
    if len(data) > BODY:
        raise ResponsesLimit
    try:
        parser = _json(data)
        _Grammar(route).request(parser.load())
        assert parser.model_span is not None
        start, end = (len(parser.text[:offset].encode("utf-8")) for offset in parser.model_span)
        return data[:start] + b'"gpt-5.6-luna"' + data[end:]
    except (UnicodeError, json.JSONDecodeError, OverflowError, RecursionError) as exc:
        raise InvalidResponses from exc


_EVENTS = frozenset(["done", "keepalive", "error", "response.created", "response.in_progress", "response.metadata", "response.output_item.added", "response.output_item.done", "response.content_part.added", "response.content_part.done", "response.output_text.delta", "response.output_text.done", "response.refusal.delta", "response.refusal.done", "response.reasoning_summary_part.added", "response.reasoning_summary_part.done", "response.reasoning_summary_text.delta", "response.reasoning_summary_text.done", "response.reasoning_text.delta", "response.reasoning_text.done", "response.function_call_arguments.delta", "response.function_call_arguments.done", "response.completed", "response.done", "response.incomplete", "response.failed"])
_TERMINAL = {"response.completed", "response.done", "response.incomplete", "response.failed", "error"}
_FAILED = {"response.incomplete", "response.failed", "error"}
_LIVENESS = {"keepalive", "response.in_progress", "response.metadata", "done"}


class _SSE:
    def __init__(self, observation: AttemptOutput | None = None) -> None:
        self.observation = observation
        self.created = self.terminal = self.done = False
        self.event: str | None = None
        self.data: list[str] = []
        self.frame = bytearray()
        self.count = 0

    def line(self, wire: bytes) -> bytes | None:
        self.frame.extend(wire)
        if self.done or len(self.frame) > MIB:
            raise InvalidResponses
        line = wire.removesuffix(b"\n").removesuffix(b"\r").decode("utf-8")
        if "\r" in line:
            raise InvalidResponses
        if not line:
            return self.end_event()
        if line.startswith(":"):
            return None
        key, colon, value = line.partition(":")
        if not colon:
            raise InvalidResponses
        value = value.removeprefix(" ")
        if key == "data":
            self.data.append(value)
        elif key == "event" and self.event is None:
            self.event = value
        else:
            raise InvalidResponses
        return None

    def end_event(self) -> bytes:
        self.count += 1
        if self.count > 100_000 or self.event is not None and not self.data:
            raise InvalidResponses
        if self.data:
            self.payload("\n".join(self.data))
        elif self.terminal:
            raise InvalidResponses
        elif self.observation is not None:
            self.observation.observe("raw", {"comment_or_heartbeat": True})
        wire = bytes(self.frame)
        self.event = None
        self.data.clear()
        self.frame.clear()
        return wire

    def payload(self, data: str) -> None:
        if data == "[DONE]":
            if not self.terminal or self.event is not None or self.frame != b"data: [DONE]\n\n" and self.frame != b"data: [DONE]\r\n\r\n":
                raise InvalidResponses
            self.done = True
            if self.observation is not None:
                self.observation.observe("raw", "[DONE]")
            return
        item = _json(data.encode("utf-8")).load()
        name = item.get("type") if isinstance(item, dict) else None
        if not isinstance(name, str) or name not in _EVENTS or self.terminal or self.event not in {None, name}:
            raise InvalidResponses
        if name == "response.created":
            if self.created:
                raise InvalidResponses
            self.created = True
        elif name in _TERMINAL:
            if name in _FAILED or not self.created:
                raise InvalidResponses
            self.terminal = True
        elif name not in _LIVENESS and not self.created:
            raise InvalidResponses
        if self.observation is not None:
            self.observation.raw_event(name, self.event, item)


async def validated_sse(chunks: AsyncIterator[bytes], observation: AttemptOutput | None = None) -> AsyncIterator[bytes]:
    parser = _SSE(observation)
    line = bytearray()
    total = 0
    incomplete = None
    try:
        async for chunk in chunks:
            total += len(chunk)
            if total > CODEX_STREAM_BYTES:
                raise ResponsesLimit
            start = 0
            while start < len(chunk):
                lf = chunk.find(b"\n", start)
                end = len(chunk) if lf < 0 else lf + 1
                if len(line) + end - start > 65_536:
                    raise ResponsesLimit
                line.extend(memoryview(chunk)[start:end])
                if lf >= 0:
                    frame = parser.line(bytes(line))
                    line.clear()
                    if frame is not None:
                        yield frame
                start = end
        if not parser.done or line or parser.frame:
            incomplete = "eof_ambiguity"
            raise InvalidResponses
    except InvalidResponses as exc:
        if observation is not None:
            if isinstance(exc, ResponsesLimit) or len(parser.frame) > MIB:
                incomplete = "product_record_limit"
            observation.rejected_bytes(parser.frame or line, incomplete=incomplete)
        raise
    except (UnicodeError, json.JSONDecodeError, OverflowError, RecursionError) as exc:
        if observation is not None:
            observation.rejected_bytes(parser.frame, incomplete="undecodable" if isinstance(exc, UnicodeError) else None)
        raise InvalidResponses from exc
