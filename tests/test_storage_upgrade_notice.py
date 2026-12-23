from __future__ import annotations

import asyncio
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from rich.text import Text

from tests.support.serve_close import close_serve
from tests.support.server_client import open_serve_tcp, request
from zeta.cli.main import build_parser
from zeta.server.server import ZetaServer
from zeta.storage_format import FEATURE_EPOCHS, WRITER_EPOCH, StorageFeature, advance
from zeta.tui.app import create_app

# Verified attention is available from epoch 23, before the relay effect.
_VERIFIED_EPOCH = FEATURE_EPOCHS[StorageFeature.VERIFIED_ATTENTION_REPLY]
_OLDER = _VERIFIED_EPOCH - 1
# the newest home without the serve-gated features named below
_SERVE_OLDER = FEATURE_EPOCHS[StorageFeature.TOOL_TIMING] - 1
_SERVE_COMMAND = f"zeta storage-format advance --expected-epoch {_SERVE_OLDER} --target-epoch {WRITER_EPOCH}"


async def _hello(home: Path, epoch: int) -> dict[str, object]:
    await asyncio.to_thread(advance, home, expected_epoch=0, target_epoch=epoch)
    server = ZetaServer(home=home, port=0, provider="codex")
    await server.start()
    reader, writer = await open_serve_tcp(server)
    try:
        frames = await request(reader, writer, 1, "hello", {
            "protocol_version": "1.2",
            "features": [
                "tool_timing_v1",
                "mesh_authority_v1",
                "session_tree_budget_v1",
                "relay_assignment_senders_v1",
                "child_run_control_v1",
                "idempotent_child_run_spawn_v1",
            ],
        })
        return frames[0]["result"]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_hello_names_the_storage_upgrade_on_an_older_home(tmp_path: Path) -> None:
    older = await _hello(tmp_path / "older", _SERVE_OLDER)
    upgrade = older.get("storage_upgrade")
    assert {key: upgrade[key] for key in ("home_epoch", "target_epoch", "command")} == {
        "home_epoch": _SERVE_OLDER,
        "target_epoch": WRITER_EPOCH,
        "command": _SERVE_COMMAND,
    }, "an older home must tell the client what is off and how to advance it"
    gated = {"mesh_authority_v1", "tool_timing_v1", "relay_assignment_senders_v1", "idempotent_child_run_spawn_v1"}
    assert gated <= set(upgrade["unavailable_features"])
    assert gated.isdisjoint(older["capabilities"]["features"])
    assert any(_SERVE_COMMAND in notice for notice in older.get("notices", []))

    current = await _hello(tmp_path / "current", WRITER_EPOCH)
    assert "storage_upgrade" not in current
    assert gated <= set(current["capabilities"]["features"])
    assert not any("storage-format advance" in notice for notice in current.get("notices", []))


def _render_startup(app: object) -> str:
    output = StringIO()
    console = Console(file=output, force_terminal=False, width=500)
    app.console = console
    app._presenter.console = console
    app._present_startup_output()
    return Text.from_ansi(output.getvalue()).plain


@pytest.mark.parametrize("epoch", [_OLDER, _VERIFIED_EPOCH, WRITER_EPOCH])
def test_tui_startup_shows_the_storage_upgrade_on_an_older_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, epoch: int,
) -> None:
    home = tmp_path / "home"
    advance(home, expected_epoch=0, target_epoch=epoch)
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    app = create_app(build_parser().parse_args(["--provider", "codex"]))
    try:
        shown = _render_startup(app)
    finally:
        asyncio.run(app.close())
    if epoch == WRITER_EPOCH:
        assert "storage-format advance" not in shown
        return
    assert f"zeta storage-format advance --expected-epoch {epoch} --target-epoch {WRITER_EPOCH}" in shown
    assert f"storage epoch {epoch}" in shown
    assert StorageFeature.RELAY_INBOX_EFFECT.value in shown
    assert (StorageFeature.VERIFIED_ATTENTION_REPLY.value in shown) == (epoch < _VERIFIED_EPOCH)
