"""Exercise the runner contract, including reconnect framing and auth redaction."""
import asyncio
import json
import secrets
import traceback
from contextlib import aclosing
from datetime import timedelta

import httpx
import pytest

from tests.support.fake_relay import ORIGIN, FakeRelay
from tests.support.owned import await_or_fail
from zeta.relay.client import (
    RelayClient,
    RelayError,
    RelayProtocolError,
    RelayTransportError,
    exchange_enrollment,
)

SESSION = "1" * 32
OTHER_SESSION = "2" * 32
MESSAGE_ID = "3" * 32


async def _enroll(fake, *, slug="runner", token=None):
    return await exchange_enrollment(ORIGIN, slug, token or fake.issue_token(), transport=fake.transport)


@pytest.mark.asyncio
async def test_lease_replacement_expiry_leave_and_paged_addresses():
    now = 0
    fake = FakeRelay(lambda: now)
    async with RelayClient(await _enroll(fake), transport=fake.transport) as client:
        first = await client.join("project", SESSION, "first")
        second = await client.join("project", SESSION, "second")
        assert await client.healthz() == "ok"
        page = await client.addresses(first, limit=1)
        assert page.items == (first.address,) and page.next_cursor is not None
        last = await client.addresses(first, limit=1, cursor=page.next_cursor)
        assert last.items == (second.address,) and last.next_cursor is None
        with pytest.raises(RelayError, match="422.*invalid_request"):
            await client.addresses(first, limit=201)
        with pytest.raises(RelayError, match="409.*address_in_use"):
            await client.join("project", OTHER_SESSION, "first")
        replaced = await client.join("project", SESSION, "first")
        assert first.join_id != replaced.join_id and replaced.bearer not in repr(replaced)
        with pytest.raises(RelayError, match="401.*unauthorized"):
            await client.renew(first)
        now += 30
        assert await client.renew(replaced) == replaced.lease_expires_at + timedelta(seconds=30)
        await client.leave(second)
        assert (await client.addresses(replaced)).items == (replaced.address,)
        with pytest.raises(RelayError, match="401.*unauthorized"):
            await client.leave(second)
        now += 90
        with pytest.raises(RelayError, match="401.*unauthorized"):
            await client.renew(replaced)


@pytest.mark.asyncio
async def test_join_cap_counts_only_live_joins_and_permits_replacement():
    fake = FakeRelay()
    async with RelayClient(await _enroll(fake), transport=fake.transport) as client:
        for i in range(20):
            await client.join("project", SESSION, f"runner-{i}")
        with pytest.raises(RelayError, match="409.*join_limit"):
            await client.join("project", SESSION, "overflow")
        assert (await client.join("project", SESSION, "runner-0")).address == "runner/project/runner-0"


@pytest.mark.asyncio
async def test_send_idempotency_recipient_presence_and_wire_limit():
    fake = FakeRelay()
    credential = await _enroll(fake)

    async def inspect_wire(request):
        if request.url.path.endswith("/send"):
            assert b"\xf0\x9f\x90\xb1" in request.content and b"\\ud83d" not in request.content
        return await fake.handle(request)

    async with RelayClient(credential, transport=httpx.MockTransport(inspect_wire)) as client:
        sender = await client.join("project", SESSION, "sender")
        recipient = await client.join("project", OTHER_SESSION, "receiver")
        args = (sender, MESSAGE_ID, recipient.address, "info", "é" * 200, "🐱" * 16384)
        accepted = await client.send(*args)
        await client.leave(recipient)
        retry = await client.send(*args)
        assert accepted.created and not retry.created
        assert accepted.id == retry.id == MESSAGE_ID and accepted.expires_at == retry.expires_at
        with pytest.raises(RelayError, match="409.*id_conflict"):
            await client.send(*args[:-2], "different", args[-1])
        with pytest.raises(RelayError, match="409.*recipient_not_joined"):
            await client.send(sender, "4" * 32, *args[2:])


@pytest.mark.asyncio
async def test_identical_retry_after_slug_rebind_returns_original_expiry():
    fake = FakeRelay()
    original = await _enroll(fake)
    args = (MESSAGE_ID, "runner/project/sender", "info", "title", "body")
    async with RelayClient(original, transport=fake.transport) as client:
        sender = await client.join("project", SESSION, "sender")
        accepted = await client.send(sender, *args)
    fake.revoke(original.machine_id)
    rebound = await _enroll(fake)
    assert rebound.machine_id != original.machine_id
    async with RelayClient(rebound, transport=fake.transport) as client:
        sender = await client.join("project", SESSION, "sender")
        retry = await client.send(sender, *args)
    assert not retry.created and retry.id == accepted.id and retry.expires_at == accepted.expires_at


@pytest.mark.asyncio
@pytest.mark.parametrize(("changes", "status"), [
    ({"id": "g" * 32}, 422), ({"in_reply_to": "?"}, 422), ({"kind": "task"}, 422),
    ({"title": ""}, 422), ({"title": "é" * 201}, 422), ({"title": "\ud800"}, 422),
    ({"body": "🐱" * 16385}, 422), ({"body": "\x00" * 65536}, 413),
])
async def test_invalid_send_never_reaches_transport(changes, status):
    fake = FakeRelay()
    credential = await _enroll(fake)

    async def reject_send(request):
        assert not request.url.path.endswith("/send")
        return await fake.handle(request)

    async with RelayClient(credential, transport=httpx.MockTransport(reject_send)) as client:
        join = await client.join("project", SESSION, "runner")
        args = {"id": MESSAGE_ID, "to": join.address, "kind": "info", "title": "hi", "body": ""}
        with pytest.raises(RelayError) as error:
            await client.send(join, **(args | changes))
        assert error.value.status == status


@pytest.mark.asyncio
async def test_stream_heartbeat_cursor_replay_and_cumulative_ack():
    fake = FakeRelay()
    async with RelayClient(await _enroll(fake), transport=fake.transport) as client:
        sender = await client.join("project", SESSION, "sender")
        recipient = await client.join("project", OTHER_SESSION, "receiver")
        await client.send(sender, MESSAGE_ID, recipient.address, "reply", "re: test", "héllo", MESSAGE_ID)
        with pytest.raises(RelayError, match="409.*cursor_not_issued"):
            await client.ack(recipient, 1)
        async with asyncio.timeout(10), aclosing(client.stream(recipient)) as stream:
            fake.pause_streams()
            async with asyncio.TaskGroup() as tasks:
                first = tasks.create_task(anext(stream))
                await asyncio.wait_for(fake.stream_opened.wait(), 10)
                fake.heartbeat()
                fake.resume_streams()
            cursor, msg = first.result()
        assert cursor == 1
        assert (msg.id, msg.from_address, msg.from_session_id) == (MESSAGE_ID, sender.address, SESSION)
        assert (msg.to, msg.to_session_id, msg.kind, msg.body, msg.in_reply_to) == (
            recipient.address, OTHER_SESSION, "reply", "héllo", MESSAGE_ID,
        )
        async with asyncio.timeout(10), aclosing(client.stream(recipient)) as stream:
            assert await anext(stream) == (cursor, msg)
        assert await client.ack(recipient, cursor) == cursor
        assert await client.ack(recipient, 0) == cursor
        with pytest.raises(RelayError, match="422.*invalid_request"):
            await client.ack(recipient, -1)
        replacement = await client.join("project", OTHER_SESSION, "receiver")
        fake.stream_opened.clear()
        async with asyncio.timeout(10), aclosing(client.stream(replacement)) as stream:
            async with asyncio.TaskGroup() as tasks:
                replay = tasks.create_task(anext(stream, None))
                await asyncio.wait_for(fake.stream_opened.wait(), 10)
                fake.close_stream(address=recipient.address)
            assert replay.result() is None
            assert await client.ack(replacement, 0) == cursor


@pytest.mark.asyncio
async def test_stream_open_callback_requires_valid_handshake_and_precedes_frames():
    fake = FakeRelay()
    responses = iter((httpx.Response(401), httpx.Response(200, headers={"Content-Type": "text/plain"})))

    async def handle(request):
        if request.url.path.endswith("/stream") and (response := next(responses, None)) is not None:
            return response
        return await fake.handle(request)

    opened = []
    async with RelayClient(await _enroll(fake), transport=httpx.MockTransport(handle)) as client:
        join = await client.join("project", SESSION, "runner")
        await client.send(join, MESSAGE_ID, join.address, "info", "title", "body")
        for error in (RelayError, RelayProtocolError):
            async with aclosing(client.stream(join, on_open=lambda: opened.append(True))) as stream:
                with pytest.raises(error):
                    await anext(stream)
        assert not opened
        async with asyncio.timeout(10), aclosing(client.stream(join, on_open=lambda: opened.append(True))) as stream:
            assert (await anext(stream))[1].id == MESSAGE_ID
            assert opened == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize(("id_chunks", "separator"), [
    ((b"id: 1",), b"\r\n"),
    ((b"id:1",), b"\n"),
    ((b"id: 1",), b"\r"),
    ((b"id: 1\r", b"\n: standalone after id"), b"\r\n"),
    ((b"\xef", b"\xbb", b"\xbfid: 1"), b"\n"),
], ids=["crlf", "no-space-after-id-colon", "lone-cr", "split-crlf", "bom"])
async def test_stream_accepts_sse_framing_variants(id_chunks, separator):
    fake = FakeRelay()
    async with RelayClient(await _enroll(fake), transport=fake.transport) as client:
        join = await client.join("project", SESSION, "receiver")
        message = {
            "id": MESSAGE_ID, "from": join.address, "from_session_id": SESSION,
            "to": join.address, "to_session_id": SESSION, "kind": "info", "title": "notice", "body": "",
            "in_reply_to": None, "created_at": "2026-01-01T00:00:00Z", "expires_at": "2026-01-02T00:00:00Z",
        }
        frame = separator.join((
            id_chunks[-1], b": an inline comment", b"event: message", b"data: " + json.dumps(message).encode(), b"", b"",
        ))
        async with (
            asyncio.timeout(10), aclosing(client.stream(join)) as stream, asyncio.TaskGroup() as tasks,
        ):
            first = tasks.create_task(anext(stream))
            await asyncio.wait_for(fake.stream_opened.wait(), 10)
            for chunk in (*id_chunks[:-1], frame):
                fake.inject_frame(chunk)
        cursor, received = first.result()
        assert (cursor, received.id) == (1, MESSAGE_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize("frame", [
    b"id: 1\nevent: message\ndata: {\n\n",
    b"id: 1\nevent: message\ndata: {}\n\n",
    b"event: message\ndata: {}\n\n",
    b"id: 0\nevent: message\ndata: {}\n\n",
    b"id: 9223372036854775808\nevent: message\ndata: {}\n\n",
    b"id: 1\nevent: other\ndata: {}\n\n",
    b"id: 1\nevent: message\ndata: {\ndata: }\n\n",
    b"retry: 3\n\n",
])
async def test_malformed_stream_frame_requires_reconnect(frame):
    fake = FakeRelay()
    async with RelayClient(await _enroll(fake), transport=fake.transport) as client:
        join = await client.join("project", SESSION, "receiver")
        async with (
            asyncio.timeout(10), aclosing(client.stream(join)) as stream, asyncio.TaskGroup() as tasks,
        ):
            tasks.create_task(_expect_bad_frame(stream))
            await asyncio.wait_for(fake.stream_opened.wait(), 10)
            fake.inject_frame(frame)


async def _expect_bad_frame(stream):
    with pytest.raises(RelayProtocolError):
        await anext(stream)


@pytest.mark.asyncio
async def test_revoke_rejects_join_and_join_credentials():
    fake = FakeRelay()
    credential = await _enroll(fake)
    async with RelayClient(credential, transport=fake.transport) as client:
        join = await client.join("project", SESSION, "runner")
        fake.revoke(credential.machine_id)
        async with aclosing(client.stream(join)) as stream:
            with pytest.raises(RelayError, match="401.*unauthorized"):
                await anext(stream)
        for request in (
            lambda: client.send(join, MESSAGE_ID, join.address, "info", "title", ""),
            lambda: client.join("project", SESSION, "runner"),
            lambda: client.addresses(join), lambda: client.ack(join, 0),
        ):
            with pytest.raises(RelayError, match="401.*unauthorized"):
                await request()


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "code"), [(503, "busy"), (503, "capacity"), (413, "request_too_large")])
async def test_send_maps_relay_error_response(status, code):
    fake = FakeRelay()
    credential = await _enroll(fake)

    async def fail_send(request):
        if request.url.path.endswith("/send"):
            return httpx.Response(status, json={"code": code})
        return await fake.handle(request)

    async with RelayClient(credential, transport=httpx.MockTransport(fail_send)) as client:
        join = await client.join("project", SESSION, "runner")
        with pytest.raises(RelayError) as error:
            await client.send(join, MESSAGE_ID, join.address, "info", "title", "")
        assert (error.value.status, error.value.code) == (status, code)


@pytest.mark.asyncio
async def test_httpx_failures_do_not_expose_request_secrets(caplog):
    fake = FakeRelay()
    credential = await _enroll(fake)
    token = secrets.token_urlsafe(32)

    async def fail(request):
        raise httpx.ConnectError(request.headers.get("Authorization", "") + request.content.decode(), request=request)

    transport = httpx.MockTransport(fail)
    async with RelayClient(credential, transport=transport) as client:
        with pytest.raises(RelayTransportError) as join_error:
            await client.join("project", SESSION, "runner")
    with pytest.raises(RelayTransportError) as enroll_error:
        await exchange_enrollment(ORIGIN, "runner", token, transport=transport)
    for error in (join_error.value, enroll_error.value):
        assert error.__context__ is None and error.__cause__ is None
        assert all(secret not in "".join(traceback.format_exception(error)) + caplog.text for secret in (credential.bearer, token))


@pytest.mark.asyncio
async def test_authority_carrier_opaque_retry_and_legacy_replay():
    fake = FakeRelay(authority=True)
    async with RelayClient(await _enroll(fake), transport=fake.transport) as client:
        sender = await client.join("project", SESSION, "sender")
        receiver = await client.join("project", OTHER_SESSION, "receiver")
        args = (sender, MESSAGE_ID, receiver.address, "info", "title", "body")
        # The relay must not parse, canonicalize, or normalize even malformed inner JSON.
        carrier = ' {"x":1,"x":"é"}\n'
        assert (await client.send(*args, authority_envelope=carrier)).created
        async with aclosing(client.stream(receiver)) as frames:
            cursor, message = await await_or_fail(anext(frames), what="read authority carrier frame")
            assert message.authority_envelope.encode() == carrier.encode()
            assert carrier not in repr(message)
        fake.authority = False
        receiver = await client.join("project", OTHER_SESSION, "receiver")
        assert not (await client.send(*args, authority_envelope=carrier)).created
        with pytest.raises(RelayError, match="409.*id_conflict"):
            await client.send(*args, authority_envelope=carrier.strip())
        with pytest.raises(RelayError, match="409.*capability_unavailable"):
            await client.send(sender, "4" * 32, *args[2:], authority_envelope=carrier)
        async with aclosing(client.stream(receiver)) as frames:
            replay_cursor, message = await await_or_fail(anext(frames), what="read authority carrier frame")
            assert replay_cursor == cursor and message.authority_envelope is None


@pytest.mark.asyncio
async def test_authority_carrier_decoded_utf8_cap():
    fake = FakeRelay(authority=True)
    async with RelayClient(await _enroll(fake), transport=fake.transport) as client:
        sender = await client.join("project", SESSION, "sender")
        receiver = await client.join("project", OTHER_SESSION, "receiver")
        args = (sender, MESSAGE_ID, receiver.address, "info", "title", "body")
        for invalid in ("", "🐱" * 2048 + "x", "\ud800", {}):
            with pytest.raises(RelayError, match="422.*invalid_request"):
                await client.send(*args, authority_envelope=invalid)
        assert (await client.send(*args, authority_envelope="🐱" * 2048)).created
        async with aclosing(client.stream(receiver)) as frames:
            _, message = await await_or_fail(anext(frames), what="read authority carrier frame")
            assert message.authority_envelope == "🐱" * 2048
