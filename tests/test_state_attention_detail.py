"""`state_attention_detail` through authenticated serve: text, scope, broken slots, and caps."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace

from websockets.asyncio.client import connect

from tests.support.owned import await_or_fail
from tests.support.serve_contract import ServeClient
from tests.support.sockets import short_socket_path
from tests.test_state_catalog import INVALID
from tests.test_state_projects import ATTENTION_KEYS, seed, state_stat
from zeta import attention_records
from zeta.core.session import SessionManager
from zeta.server import ZetaServer
from zeta.storage_format import WRITER_EPOCH

METHOD = "state_attention_detail"
FEATURES = ["state_read_v1", "state_attention_detail_v1"]
WHY = "Pick the cache backend before the deploy window closes."
LONG_WHY = "界" * 30_000  # 90,000 UTF-8 bytes, over the 64 KiB cap


def seed_detail(home):
    project_id, ids = seed(home)
    manager = SessionManager(home)
    try:
        own = manager.create(provider="codex", model="gpt-5.6-luna", cwd=str(home), project_id=project_id)
        other = manager.create(provider="codex", model="gpt-5.6-luna", cwd=str(home), project_id=ids["entries"])
        own.store.close()
        other.store.close()
    finally:
        manager._storage_lease.close()
    own_id, other_id = own.metadata.session_id, other.metadata.session_id
    store = attention_records.AttentionStore(home / "sessions" / own_id, writer_epoch=WRITER_EPOCH)
    decision = store.request(
        session_id=own_id, project_id=project_id, entry_id=None, entry_seq=None, title="Pick a cache",
        why=WHY, options=["redis", "memcached"], recommendation="redis",
    )
    resolved = replace(
        store.request(session_id=own_id, project_id=project_id, entry_id=None, entry_seq=None,
                      title="Done choice", why="Old question"),
        status="resolved", decision="Use redis.", resolved_at="2026-12-31T00:00:00Z",
    )
    (home / "sessions" / own_id / "attention" / f"{resolved.id}.json").write_bytes(
        attention_records.encode_record(resolved)
    )
    # New requests cap why at MAX_WHY_CHARS; a longer why exists only in a record an older writer stored.
    long = replace(store.request(session_id=own_id, project_id=project_id, entry_id=None, entry_seq=None,
                                 title="Long", why="Short until rewritten as an old-writer record."),
                   why=LONG_WHY)
    (home / "sessions" / own_id / "attention" / f"{long.id}.json").write_bytes(attention_records.encode_record(long))
    foreign = attention_records.AttentionStore(home / "sessions" / other_id, writer_epoch=WRITER_EPOCH).request(
        session_id=other_id, project_id=ids["entries"], entry_id=None, entry_seq=None,
        title="Other project", why="private to another project",
    )
    broken = "e" * 32
    (home / "sessions" / own_id / "attention" / f"{broken}.json").write_text("{not json")
    bad_recommendation = "d" * 32
    bad_payload = {**decision.to_dict(), "id": bad_recommendation, "recommendation": 123}
    (home / "sessions" / own_id / "attention" / f"{bad_recommendation}.json").write_text(json.dumps(bad_payload))
    return project_id, {"decision": decision.id, "resolved": resolved.id, "long": long.id, "foreign": foreign.id,
                        "foreign_project": ids["entries"], "broken": broken,
                        "bad_recommendation": bad_recommendation}


@asynccontextmanager
async def _connect(server, *, observer=False):
    ws = server._websocket
    token = ws.observer_token if observer else ws.controller_token
    async with connect(f"ws://127.0.0.1:{ws.port}/", subprotocols=["zeta.v1", f"zeta.bearer.{token}"]) as websocket:
        client = ServeClient(websocket=websocket)
        features = FEATURES + (["serve_observers"] if observer else [])
        hello = await client.request("hello", "hello", {
            "protocol_version": "1.2", "features": features, "role": "observer" if observer else "controller",
        })
        assert set(FEATURES) <= set(hello["result"]["capabilities"]["features"])
        assert (METHOD in hello["result"]["capabilities"]["requests"]) is not observer
        yield client


async def test_state_attention_detail(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project_id, ids = await await_or_fail(asyncio.to_thread(seed_detail, home), what="seed state")
    server = ZetaServer(home=tmp_path / "serve", socket_path=short_socket_path(home), ws_port=0,
                        ws_discovery=tmp_path / "websocket.json", provider="codex")
    await await_or_fail(server.start(), what="serve start")
    monkeypatch.setattr(server, "home", home)
    before = state_stat(home)

    async def detail(client, attention_id, project=project_id):
        return await client.request("read", METHOD, {"project_id": project, "attention_id": attention_id})

    try:
        async with _connect(server) as controller, _connect(server, observer=True) as observer:
            result = (await detail(controller, ids["decision"]))["result"]
            assert set(result) == {"attention", "why", "options", "recommendation", "decision", "truncated"}
            assert set(result["attention"]) == set(ATTENTION_KEYS.split())
            assert result["attention"]["attention_id"] == ids["decision"]
            assert result["attention"]["title"] == "Pick a cache"
            assert (result["why"], result["options"], result["recommendation"], result["decision"], result["truncated"]) == (
                WHY, ["redis", "memcached"], "redis", None, False,
            )

            done = (await detail(controller, ids["resolved"]))["result"]
            assert done["attention"]["status"] == "done" and done["decision"] == "Use redis." and done["truncated"] is False

            long = (await detail(controller, ids["long"]))["result"]
            assert long["truncated"] is True and long["options"] == [] and long["recommendation"] is None
            assert len(long["why"].encode()) <= 64 * 1024 and LONG_WHY.startswith(long["why"])

            assert (await detail(controller, "0" * 32))["error"] == INVALID, "an unknown id must be invalid_params"
            assert (await detail(controller, ids["foreign"]))["error"] == INVALID, (
                "an item of another project must look absent, not leak its text"
            )
            own = await detail(controller, ids["foreign"], ids["foreign_project"])
            assert own["result"]["why"] == "private to another project"
            assert (await detail(controller, "not-hex"))["error"] == INVALID
            assert (await controller.request("read", METHOD, {"project_id": project_id}))["error"] == INVALID

            assert (await detail(controller, ids["broken"]))["error"] == {
                "code": -32000, "message": "stored state is invalid",
                "data": {"code": "corrupt_state", "resource": "attention"},
            }
            assert (await detail(controller, ids["bad_recommendation"]))["error"] == {
                "code": -32000, "message": "stored state is invalid",
                "data": {"code": "corrupt_state", "resource": "attention"},
            }

            refused = (await detail(observer, ids["decision"]))["error"]
            assert refused["code"] == -32008 and refused["data"]["method"] == METHOD
            assert WHY not in str(refused)
        assert state_stat(home) == before, "a detail read changed a file, directory, or mtime"
    finally:
        await await_or_fail(server.close(), what="serve close")


async def test_state_attention_detail_needs_its_feature(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project_id, ids = await await_or_fail(asyncio.to_thread(seed_detail, home), what="seed state")
    server = ZetaServer(home=tmp_path / "serve", socket_path=short_socket_path(home), ws_port=0,
                        ws_discovery=tmp_path / "websocket.json", provider="codex")
    await await_or_fail(server.start(), what="serve start")
    monkeypatch.setattr(server, "home", home)
    ws = server._websocket
    try:
        async with connect(f"ws://127.0.0.1:{ws.port}/",
                           subprotocols=["zeta.v1", f"zeta.bearer.{ws.controller_token}"]) as websocket:
            client = ServeClient(websocket=websocket)
            hello = await client.request("hello", "hello", {"protocol_version": "1.2", "features": ["state_read_v1"]})
            assert METHOD not in hello["result"]["capabilities"]["requests"]
            reply = await client.request("read", METHOD, {"project_id": project_id, "attention_id": ids["decision"]})
            assert reply["error"]["code"] == -32601
            assert WHY not in str(reply)
    finally:
        await await_or_fail(server.close(), what="serve close")
