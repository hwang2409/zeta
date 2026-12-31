from __future__ import annotations

import asyncio
import base64
import io
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from PIL import Image

from tests.support.credentials import named_account_credentials
from zeta.accounts import AccountId, AccountStore
from zeta.accounts.store import AccountCredentials
from zeta.accounts.usage import read_usage
from zeta.core.session import account_home
from zeta.core.store import ConversationStore
from zeta.oauth import OAuthTokens
from zeta.protocol.types import StreamEvent, StreamEventType, ToolCall
from zeta.runtime.loop.agent import _validated_tool_result
from zeta.server import event_contract
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry
from zeta.tools.generate_image import codex
from zeta.tui.cards.base import Fold
from zeta.tui.render import render_event

_REAL_ASYNC_CLIENT = httpx.AsyncClient


@pytest.fixture(autouse=True)
def _private_home(monkeypatch, tmp_path):
    # account records written here must not leak into the suite-wide test home
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.delenv("CODEX_HOME", raising=False)


def _png(width: int, height: int) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (width, height), "teal").save(output, format="PNG")
    return output.getvalue()


def _sse(*events: dict) -> bytes:
    return b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events)


def _image_done(**item: object) -> dict:
    return {
        "type": "response.output_item.done",
        "item": {"type": "image_generation_call", "id": "ig_1", **item},
    }


def _install_codex(
    monkeypatch: pytest.MonkeyPatch, status: int, body: bytes, *, logged_in: bool = True
) -> list[dict]:
    requests: list[dict] = []

    async def access_token(_store, _client, **_kwargs):
        return "test-token"

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(status, content=body)

    def client_factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return _REAL_ASYNC_CLIENT(*args, **kwargs)

    if logged_in:
        monkeypatch.setattr(AccountCredentials, "access_token", access_token)
    monkeypatch.setattr(AccountCredentials, "auth_headers", lambda _store, _token: {})
    monkeypatch.setattr(codex.httpx, "AsyncClient", client_factory)
    return requests


async def _run(tmp_path: Path, arguments: dict, *, cwd: Path | None = None, **registry_options):
    cwd = cwd or tmp_path
    store = ConversationStore(tmp_path / "sessions", cwd=cwd, bash_cwd=cwd)
    registry = ToolRegistry(
        cwd, skill_catalog=SkillCatalog.empty(), session_store=store, **registry_options
    )
    try:
        raw = await registry.execute(ToolCall("img-1", "generate_image", arguments))
        return raw, store.session_dir
    finally:
        await registry.close()
        store.close()


@pytest.mark.asyncio
async def test_generate_image_saves_file_returns_image_and_renders(monkeypatch, tmp_path):
    png = _png(12, 8)
    requests = _install_codex(monkeypatch, 200, _sse(
        {"type": "response.created", "response": {"status": "in_progress"}},
        _image_done(status="completed", result=base64.b64encode(png).decode(),
                    size="12x8", revised_prompt="a teal square", output_format="png"),
        {"type": "response.completed", "response": {"status": "completed"}},
    ))

    raw, session_dir = await _run(tmp_path, {"prompt": "teal square", "size": "1024x1024"})

    assert raw["isError"] is False
    (tool,) = requests[0]["tools"]
    assert tool == {"type": "image_generation", "output_format": "png", "size": "1024x1024"}
    (message,) = requests[0]["input"]
    assert message["content"] == [{"type": "input_text", "text": "teal square"}]
    assert "editor" not in requests[0]["instructions"]
    assert "source" not in raw["structuredContent"]
    saved = Path(raw["structuredContent"]["path"])
    assert saved.parent == session_dir / "images"
    assert saved.read_bytes() == png
    assert os.stat(saved).st_mode & 0o777 == 0o600
    text, image = raw["content"]
    assert "a teal square" in text["text"] and str(saved) in text["text"]
    assert image["type"] == "image" and image["mimeType"] == "image/png"
    assert image["path"] == str(saved)
    assert base64.b64decode(image["data"]) == png

    call = ToolCall("img-1", "generate_image", {"prompt": "teal square"})
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=call,
        tool_result=_validated_tool_result(raw, "img-1"),
    )
    rendered = render_event(event)
    assert isinstance(rendered, Fold)
    assert rendered.summary.plain == f"⏺ generated 12x8 png -> {saved}"
    wire = event_contract.tool_end(event, fidelity=True)["tool_result"]
    assert [block["type"] for block in wire["content_blocks"]] == ["text", "image"]
    assert wire["content_blocks"][1]["mimeType"] == "image/png"
    assert wire["structured_content"]["path"] == str(saved)


def _completed(png: bytes) -> bytes:
    return _sse(
        _image_done(status="completed", result=base64.b64encode(png).decode(), size="12x8"),
        {"type": "response.completed", "response": {"status": "completed"}},
    )


@pytest.mark.asyncio
async def test_generate_image_edits_input_image_and_renders(monkeypatch, tmp_path):
    source = _png(30, 20)
    (tmp_path / "in.png").write_bytes(source)
    edited = _png(12, 8)
    requests = _install_codex(monkeypatch, 200, _completed(edited))

    arguments = {"prompt": "add a red umbrella", "image": "in.png", "size": "auto"}
    raw, session_dir = await _run(tmp_path, arguments)

    assert raw["isError"] is False, raw
    (request,) = requests
    (message,) = request["input"]
    assert message["content"] == [
        {"type": "input_text", "text": "add a red umbrella"},
        {"type": "input_image",
         "image_url": "data:image/png;base64," + base64.b64encode(source).decode()},
    ]
    (tool,) = request["tools"]
    assert tool == {"type": "image_generation", "output_format": "png", "size": "auto",
                    "action": "edit"}
    assert "edit the attached image" in request["instructions"]
    saved = Path(raw["structuredContent"]["path"])
    assert saved.parent == session_dir / "images"
    assert saved.read_bytes() == edited
    assert (tmp_path / "in.png").read_bytes() == source
    resolved = (tmp_path / "in.png").resolve()
    assert raw["structuredContent"]["source"] == str(resolved)
    assert raw["content"][0]["text"] == f"edited 12x8 png {resolved} saved to {saved}"

    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=ToolCall("img-1", "generate_image", arguments),
        tool_result=_validated_tool_result(raw, "img-1"),
    )
    rendered = render_event(event)
    assert isinstance(rendered, Fold)
    assert rendered.summary.plain == f"⏺ edited 12x8 png {resolved} -> {saved}"
    wire = event_contract.tool_end(event, fidelity=True)["tool_result"]
    assert [block["type"] for block in wire["content_blocks"]] == ["text", "image"]
    assert wire["structured_content"]["source"] == str(resolved)


def _jpeg() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (20, 10), "navy").save(output, format="JPEG")
    return output.getvalue()


def _animated_gif() -> bytes:
    output = io.BytesIO()
    first, second = Image.new("RGB", (16, 16), "red"), Image.new("RGB", (16, 16), "blue")
    first.save(output, format="GIF", save_all=True, append_images=[second], duration=50, loop=0)
    return output.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "data", "prefix"), [
    ("in.jpg", _jpeg(), "data:image/jpeg;base64,"),
    ("in.gif", _animated_gif(), "data:image/"),
], ids=["jpeg", "animated-gif"])
async def test_generate_image_edit_sends_normalized_input(
    monkeypatch, tmp_path, name, data, prefix
):
    (tmp_path / name).write_bytes(data)
    requests = _install_codex(monkeypatch, 200, _completed(_png(12, 8)))

    raw, _ = await _run(tmp_path, {"prompt": "x", "image": name})

    assert raw["isError"] is False, raw
    url = requests[0]["input"][0]["content"][1]["image_url"]
    assert url.startswith(prefix)
    header, encoded = url.split(",", 1)
    sent = Image.open(io.BytesIO(base64.b64decode(encoded)))
    # an animated input reaches Codex as one still frame
    assert getattr(sent, "n_frames", 1) == 1
    assert header == f"data:{Image.MIME[sent.format]};base64"


@pytest.mark.asyncio
@pytest.mark.parametrize(("setup", "image", "options", "kind", "message"), [
    (None, "missing.png", {}, "error", "could not open path"),
    ("text", "notes.txt", {}, "invalid_arguments", "is not a PNG, JPEG, GIF, or WebP image"),
    ("directory", "folder", {}, "error", "is a directory"),
    ("outside", "../outside.png", {"tool_allow": ["generate_image"]},
     "sandbox_violation", "path escaped"),
    ("png", "in.png", {"size": "1536x1024"}, "invalid_arguments",
     "size cannot be set when editing; the edit keeps the input image's aspect ratio"),
], ids=["missing", "text", "directory", "restricted-outside", "size"])
async def test_generate_image_edit_input_errors_send_nothing(
    monkeypatch, tmp_path, setup, image, options, kind, message
):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    if setup == "text":
        (cwd / image).write_text("not an image")
    elif setup == "directory":
        (cwd / image).mkdir()
    elif setup == "outside":
        (tmp_path / "outside.png").write_bytes(_png(4, 4))
    elif setup == "png":
        (cwd / image).write_bytes(_png(4, 4))
    requests = _install_codex(monkeypatch, 200, _completed(_png(12, 8)))
    arguments = {"prompt": "x", "image": image}
    if "size" in options:
        arguments["size"] = options.pop("size")

    raw, session_dir = await _run(tmp_path, arguments, cwd=cwd, **options)

    assert raw["isError"] is True
    assert raw["structuredContent"]["error"]["kind"] == kind
    assert message in raw["content"][0]["text"]
    assert requests == []
    assert not (session_dir / "images").exists()


@pytest.mark.asyncio
async def test_generate_image_edit_unreadable_input_is_invalid_arguments(monkeypatch, tmp_path):
    (tmp_path / "in.png").write_bytes(_png(4, 4))
    server = "The image data you provided does not represent a valid image."
    _install_codex(monkeypatch, 400, json.dumps({"error": {
        "code": "invalid_value", "type": "invalid_request_error", "param": "input",
        "message": server,
    }}).encode())

    raw, session_dir = await _run(tmp_path, {"prompt": "x", "image": "in.png"})

    assert raw["structuredContent"]["error"]["kind"] == "invalid_arguments"
    assert raw["content"][0]["text"].endswith(f"Codex could not read the input image: {server}")
    assert not (session_dir / "images").exists()


_RESET = int((datetime.now(UTC) + timedelta(hours=3)).timestamp())


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "body", "logged_in", "kind", "message"), [
    (429, json.dumps({"error": {
        "type": "usage_limit_reached", "resets_at": _RESET, "limit_window_minutes": 300,
    }}).encode(), True, "account_limit", "all Codex accounts reached their usage limit; earliest reset"),
    (200, _sse({"type": "response.failed", "response": {
        "status": "failed", "error": {"code": "moderation_blocked"},
    }}), True, "refused", "content policy"),
    (200, _sse(_image_done(status="failed"), {"type": "response.completed"}),
     True, "refused", "refused or failed"),
    (200, _sse({"type": "response.completed", "response": {"status": "completed"}}),
     True, "unavailable", "returned no image"),
    (200, b"", False, "unavailable", "zeta login --provider codex"),
], ids=["limit", "moderation", "failed-item", "no-image", "no-account"])
async def test_generate_image_typed_errors(
    monkeypatch, tmp_path, status, body, logged_in, kind, message
):
    if logged_in:
        # usage records only reach a registered account; the token itself is never sent
        named_account_credentials(account_home(None), "codex", "default").save(
            OAuthTokens("unused", "unused", 9_999_999_999)
        )
    _install_codex(monkeypatch, status, body, logged_in=logged_in)

    raw, session_dir = await _run(tmp_path, {"prompt": "anything"})

    assert raw["isError"] is True
    assert raw["structuredContent"]["error"]["kind"] == kind
    assert message in raw["content"][0]["text"]
    assert not (session_dir / "images").exists()
    held = read_usage(AccountStore(account_home(None)), AccountId("codex", "default"))
    # a verified usage limit holds the account for selection, as a model-turn limit does
    assert held.known_exhausted() is (kind == "account_limit")


_FIRST, _SECOND = AccountId("codex", "first"), AccountId("codex", "second")
_LIMIT_BODY = json.dumps({"error": {
    "type": "usage_limit_reached", "resets_at": _RESET, "limit_window_minutes": 300,
}}).encode()
_IMAGE_BODY = _sse(
    _image_done(status="completed", result=base64.b64encode(_png(4, 4)).decode()),
    {"type": "response.completed", "response": {"status": "completed"}},
)


def _register(home: Path) -> None:
    for account in (_FIRST, _SECOND):
        named_account_credentials(home, "codex", account.name).save(
            OAuthTokens("unused", "unused", 9_999_999_999)
        )
    AccountStore(home).set_default(_FIRST)


async def _two_accounts(
    monkeypatch: pytest.MonkeyPatch, limited: set[AccountId], limit_body: bytes = _LIMIT_BODY
) -> tuple[Path, list[AccountId]]:
    """Two registered Codex accounts; ``limited`` ones answer a 429 with ``limit_body``."""
    home = account_home(None)
    await asyncio.to_thread(_register, home)
    served: list[AccountId] = []

    async def access_token(_store, _client, **_kwargs):
        return "test-token"

    def handler(request: httpx.Request) -> httpx.Response:
        account = AccountId(*request.headers["x-test-account"].split(":", 1))
        served.append(account)
        if account in limited:
            return httpx.Response(429, content=limit_body)
        return httpx.Response(200, content=_IMAGE_BODY)

    def client_factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return _REAL_ASYNC_CLIENT(*args, **kwargs)

    monkeypatch.setattr(AccountCredentials, "access_token", access_token)
    monkeypatch.setattr(
        AccountCredentials, "auth_headers",
        lambda store, _token: {"x-test-account": str(store.account)},
    )
    monkeypatch.setattr(codex.httpx, "AsyncClient", client_factory)
    return home, served


@pytest.mark.asyncio
async def test_generate_image_limit_falls_back_to_next_codex_account(monkeypatch, tmp_path):
    home, served = await _two_accounts(monkeypatch, limited={_FIRST})

    raw, _ = await _run(tmp_path, {"prompt": "teal square"})

    assert raw["isError"] is False, raw
    assert served == [_FIRST, _SECOND]
    held = await asyncio.to_thread(read_usage, AccountStore(home), _FIRST)
    assert held.known_exhausted()
    # the held account is skipped without a request until its reset
    raw, _ = await _run(tmp_path, {"prompt": "teal square"})
    assert raw["isError"] is False, raw
    assert served == [_FIRST, _SECOND, _SECOND]


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    json.dumps({"error": {"type": "rate_limit_exceeded"}}).encode(), b"",
], ids=["rate-limit", "empty"])
async def test_generate_image_unverified_429_is_unavailable(monkeypatch, tmp_path, body):
    home, served = await _two_accounts(monkeypatch, limited={_FIRST}, limit_body=body)

    raw, _ = await _run(tmp_path, {"prompt": "teal square"})

    assert raw["structuredContent"]["error"]["kind"] == "unavailable", raw
    assert "usage limit" not in raw["content"][0]["text"]
    # an unverified 429 is no usage limit: nothing is recorded and no other account is tried
    assert served == [_FIRST]
    first = await asyncio.to_thread(read_usage, AccountStore(home), _FIRST)
    assert not first.known_exhausted()
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=ToolCall("img-1", "generate_image", {"prompt": "teal square"}),
        tool_result=_validated_tool_result(raw, "img-1"),
    )
    wire = event_contract.tool_end(event, fidelity=True)["tool_result"]
    assert wire["structured_content"]["error"]["kind"] == "unavailable"


@pytest.mark.asyncio
async def test_generate_image_all_codex_accounts_limited(monkeypatch, tmp_path):
    _home, served = await _two_accounts(monkeypatch, limited={_FIRST, _SECOND})

    raw, _ = await _run(tmp_path, {"prompt": "teal square"})

    assert raw["structuredContent"]["error"]["kind"] == "account_limit"
    assert "all Codex accounts reached their usage limit; earliest reset" in raw["content"][0]["text"]
    assert served == [_FIRST, _SECOND]
    # every account is held: no request at all
    raw, _ = await _run(tmp_path, {"prompt": "teal square"})
    assert raw["structuredContent"]["error"]["kind"] == "account_limit"
    assert served == [_FIRST, _SECOND]


@pytest.mark.asyncio
async def test_generate_image_codex_session_pin_first_and_kept(monkeypatch, tmp_path):
    from zeta.accounts.session import SessionAccountContext
    from zeta.core.session import SessionManager

    home, served = await _two_accounts(monkeypatch, limited={_SECOND})
    manager = SessionManager(home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model=codex.CODEX_IMAGE_MODEL, cwd=tmp_path
    )
    try:
        await asyncio.to_thread(
            manager.record_account_selection, opened.metadata, _SECOND, boundary=0
        )
        registry = ToolRegistry(
            tmp_path, skill_catalog=SkillCatalog.empty(), session_store=opened.store
        )
        registry.account_context = await asyncio.to_thread(
            SessionAccountContext.load, home, manager, opened.metadata
        )
        try:
            raw = await registry.execute(ToolCall("img-1", "generate_image", {"prompt": "x"}))
        finally:
            await registry.close()
        assert raw["isError"] is False, raw
        # the session's own pin goes first; the fallback does not move the pin
        assert served == [_SECOND, _FIRST]
        saved = await asyncio.to_thread(manager.read_metadata, opened.metadata.session_id)
        assert saved.selected_accounts["codex"] == str(_SECOND)
    finally:
        opened.store.close()
