import asyncio
import json
import logging
import stat
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.support.owned import hang_guard
from tests.support.serve_close import close_serve
from tests.test_server import _connect, _request
from tests.test_server_observers import _observer
from zeta.accounts import AccountId, AccountStore
from zeta.accounts.static import StaticCredentials
from zeta.server import ZetaServer


@pytest.mark.parametrize("negotiated", [False, True])
async def test_account_list_error_contract(tmp_path: Path, monkeypatch, negotiated: bool) -> None:
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(tmp_path))
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)

    async def request(method, params=None):
        return (await _request(reader, writer, method, method, params))[-1]

    features = ["account_list_idle_v1"] if negotiated else []
    writers = [writer]
    try:
        hello = (await request("hello", {"protocol_version": "1.2", "features": features}))["result"]
        assert ("account_list_idle_v1" in hello["capabilities"]["features"]) is negotiated
        idle = await request("account_list")
        if negotiated:
            assert idle["result"]["data"] == {"accounts": []}
            assert len(idle["result"]["revision"]) == 64
        else:
            assert idle["error"]["code"] == -32602
            missing = await request("account_list", {"session_id": "not-active"})
            assert missing["error"]["code"] == -32003

        observer, observer_writer = await _observer(server, features=["serve_observers", *features])
        writers.append(observer_writer)
        for method in ("account_list", "login_start"):
            error = (await _request(observer, observer_writer, method, method))[-1]["error"]
            data = {"code": "observer_read_only", "method": method}
            if negotiated:
                data["reason"] = "observer_read_only"
            assert error == {
                "code": -32008,
                "message": "method is unavailable to read-only observers",
                "data": data,
            }

        params = {}
        if not negotiated:
            created = await request("new_session", {"provider": "codex"})
            params["session_id"] = created["result"]["session"]["session_id"]
            loop = server.controllers.attached().runtime.loop
            with patch.object(loop, "account_context", None):
                error = (await request("account_list", params))["error"]
                assert error == {"code": -32005, "message": "accounts unavailable for this session"}
            owner = patch.object(type(loop.account_context), "list_snapshot")
        else:
            owner = patch.object(AccountStore, "catalog_snapshot")

        with owner as read:
            for failure, code, message in (
                (RuntimeError, -32000, "unexpected server or storage failure" if negotiated else "owner failure"),
                (ValueError, -32005 if negotiated else -32602,
                 "stored state is not available to read" if negotiated else "owner failure"),
                (OSError, -32005 if negotiated else -32000,
                 "stored state is not available to read" if negotiated else "owner failure"),
            ):
                read.side_effect = failure("owner failure")
                error = (await request("account_list", params))["error"]
                expected = {"code": code, "message": message}
                if code == -32005:
                    expected["data"] = {"code": "state_unavailable"}
                assert error == expected
    finally:
        await close_serve(server, *writers)


@pytest.mark.parametrize("negotiated", [False, True])
async def test_account_import_key_wire_contract(tmp_path, monkeypatch, caplog, negotiated):
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(tmp_path))
    caplog.set_level(logging.DEBUG)
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    reader, writer = await _connect(server)
    writers = [writer]
    feature, method = "openai_account_import_v1", "account_import_key"
    features = ["account_list_idle_v1", *([feature] if negotiated else [])]
    key = "fixture-import-secret"
    replacement = "fixture-replacement-secret"
    max_key = "x" * 4096
    params = {"provider": "openai", "account": "Work", "key": key}
    frames = []

    async def request(method, params=None, *, read=reader, write=writer):
        replies = await _request(read, write, method, method, params)
        frames.extend(replies)
        return replies[-1]

    try:
        capabilities = (await request("hello", {"protocol_version": "1.1", "features": features}))["result"]["capabilities"]
        assert (method in capabilities["requests"]) is negotiated
        assert (feature in capabilities["features"]) is negotiated
        if not negotiated:
            assert "error" in await request(method, params)
            assert not (tmp_path / "accounts/openai/work").exists()
            return
        observer, observer_writer = await _observer(server, features=["serve_observers", *features])
        writers.append(observer_writer)
        forbidden = await request(method, params, read=observer, write=observer_writer)
        assert forbidden["error"]["data"]["code"] == "observer_read_only"
        before = (await request("account_list"))["result"]
        for changes in (
            {"provider": "codex"}, {"provider": "x" * 33}, {"account": "x" * 33},
            {"account": "../private"}, {"account": 12}, {"account": "K"}, {"key": ""},
            {"key": max_key + "x"},
            {"key": "white space"}, {"key": False}, {"replace": 1}, {"replace": None},
            {"profile": "x" * 33}, {"profile": None}, {"extra": key},
        ):
            invalid = await request(method, {**params, **changes})
            assert invalid["error"]["data"]["code"] == "invalid_params", changes.keys()
        assert (await request("account_list"))["result"] == before
        store = AccountStore(tmp_path)
        lock = store.provider_login_lock("openai")
        await asyncio.wait_for(asyncio.to_thread(lock.__enter__), hang_guard(10))
        try:
            busy = await request(method, params)
            assert busy["error"]["data"]["code"] == "operation_busy"
        finally:
            await asyncio.wait_for(asyncio.to_thread(lock.__exit__, None, None, None), hang_guard(10))
        imported = await request(method, params)
        receipt = {"account": "openai:work", "state": "succeeded"}
        assert imported["result"] == receipt
        account = AccountId("openai", "work")
        credentials = StaticCredentials(store, account)
        assert await asyncio.wait_for(asyncio.to_thread(credentials.read), hang_guard(10)) == key
        assert stat.S_IMODE(store.credential_path(account).stat().st_mode) == 0o600
        listed = (await request("account_list"))["result"]
        assert [(row["account"], row["available"]) for row in listed["data"]["accounts"]] == [("openai:work", True)]
        assert "error" in await request(method, {**params, "key": replacement})
        assert "error" in await request(method, {**params, "key": replacement, "profile": "missing", "replace": True})
        assert await asyncio.wait_for(asyncio.to_thread(credentials.read), hang_guard(10)) == key
        assert (await request(method, {**params, "key": max_key, "replace": True}))["result"] == receipt
        assert await asyncio.wait_for(asyncio.to_thread(credentials.read), hang_guard(10)) == max_key
        assert (await request("account_list"))["result"] == listed  # replacement is not a public revision
        with patch.object(StaticCredentials, "save", side_effect=RuntimeError(replacement)):
            refused = await request(method, {**params, "key": replacement, "replace": True})
        assert "error" in refused and await asyncio.wait_for(asyncio.to_thread(credentials.read), hang_guard(10)) == max_key
    finally:
        await close_serve(server, *writers)
        assert not any(secret in json.dumps(frames) or secret in caplog.text for secret in (key, replacement, max_key))
