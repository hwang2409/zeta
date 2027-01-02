from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.serve_close import close_serve
from tests.support.serve_contract import validate_frame, validate_reply
from tests.support.sockets import short_socket_path
from tests.test_server import _connect, _request
from zeta.core.commands.path_completion import PATH_COMPLETION_LIMIT
from zeta.server import ZetaServer

pytest_plugins = ("tests.support.socket_fixtures",)


def _server(tmp_path: Path, cwd: Path) -> ZetaServer:
    return ZetaServer(
        home=tmp_path / "zeta-home",
        cwd=cwd,
        provider="codex",
        socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (
            FakeBackend([]),
            model or "offline",
        ),
    )


async def _hello(reader, writer, *, role: str = "controller", features=()) -> dict:
    return (
        await _request(
            reader,
            writer,
            f"{role}-hello",
            "hello",
            {
                "protocol_version": "1.2",
                "role": role,
                "features": list(features),
            },
        )
    )[-1]


@pytest.mark.asyncio
async def test_folder_complete_table_over_real_serve_transport(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_home = (tmp_path / "user-home").resolve()
    user_home.mkdir()
    outside = (tmp_path / "outside").resolve()
    outside.mkdir()
    (outside / "secret").mkdir()

    # Directories, files, hidden dirs, nested dirs, and symlinks under user_home.
    (user_home / "alpha").mkdir()
    (user_home / "beta").mkdir()
    (user_home / "beta" / "gamma").mkdir()
    (user_home / "beta" / "garden").mkdir()
    (user_home / "beta" / "gas.txt").touch()
    (user_home / ".config").mkdir()
    (user_home / ".secret.txt").touch()
    (user_home / "readme.md").touch()
    (user_home / "inside_link").symlink_to(user_home / "alpha")
    (user_home / "escape_link").symlink_to(outside)

    many = user_home / "many"
    many.mkdir()
    for index in range(PATH_COMPLETION_LIMIT + 1):
        (many / f"dir-{index:02d}").mkdir()

    monkeypatch.setenv("HOME", str(user_home))

    server = _server(tmp_path, user_home)
    reader, writer = await _connect(server)
    try:
        hello = await _hello(reader, writer, features=["folder_complete_v1"])
        assert "folder_complete_v1" in hello["result"]["capabilities"]["features"]
        assert "folder_complete" in hello["result"]["capabilities"]["requests"]

        # Sessionless: no new_session or resume was called.
        cases = [
            (
                "tilde-root",
                "~/",
                [
                    {"text": f"{user_home / 'alpha'}/", "display": "alpha"},
                    {"text": f"{user_home / 'beta'}/", "display": "beta"},
                    {"text": f"{user_home / 'inside_link'}/", "display": "inside_link"},
                    {"text": f"{user_home / 'many'}/", "display": "many"},
                ],
                False,
            ),
            (
                "tilde-bare",
                "~",
                [
                    {"text": f"{user_home / 'alpha'}/", "display": "alpha"},
                    {"text": f"{user_home / 'beta'}/", "display": "beta"},
                    {"text": f"{user_home / 'inside_link'}/", "display": "inside_link"},
                    {"text": f"{user_home / 'many'}/", "display": "many"},
                ],
                False,
            ),
            (
                "nested-prefix",
                "~/beta/ga",
                [
                    {"text": f"{user_home / 'beta' / 'gamma'}/", "display": "gamma"},
                    {"text": f"{user_home / 'beta' / 'garden'}/", "display": "garden"},
                ],
                False,
            ),
            (
                "absolute-under-home",
                f"{user_home}/beta/gam",
                [
                    {"text": f"{user_home / 'beta' / 'gamma'}/", "display": "gamma"},
                ],
                False,
            ),
            (
                "hidden-dir-rule",
                "~/.",
                [
                    {"text": f"{user_home / '.config'}/", "display": ".config"},
                ],
                False,
            ),
            (
                "files-excluded",
                "~/readme",
                [],
                False,
            ),
            (
                "escaping-symlink-excluded",
                "~/escape",
                [],
                False,
            ),
        ]

        for case_id, text, expected_entries, expected_truncated in cases:
            params = {"text": text}
            response = (
                await _request(reader, writer, case_id, "folder_complete", params)
            )[-1]
            assert "result" in response, (case_id, response)
            validate_reply("folder_complete", params, response)
            assert response["result"] == {
                "entries": expected_entries,
                "truncated": expected_truncated,
            }, case_id

        # Truncated flag at PATH_COMPLETION_LIMIT (50).
        capped_params = {"text": "~/many/"}
        capped = (
            await _request(reader, writer, "capped", "folder_complete", capped_params)
        )[-1]
        assert "result" in capped, capped
        validate_reply("folder_complete", capped_params, capped)
        assert capped["result"]["truncated"] is True
        assert len(capped["result"]["entries"]) == PATH_COMPLETION_LIMIT
        assert capped["result"]["entries"][0] == {
            "text": f"{many / 'dir-00'}/",
            "display": "dir-00",
        }

        # Invalid inputs refused with -32602.
        refused_cases = [
            ("empty", ""),
            ("relative", "beta/"),
            ("dot-relative", "./beta/"),
            ("other-user-tilde", "~other/"),
            ("nul-byte", "~/alpha\x00/"),
            ("too-long", "~/" + ("a" * 4096)),
            ("outside-home-abs", f"{outside}/"),
            ("outside-home-parent", "~/../outside/"),
            ("outside-home-symlink-descent", "~/escape_link/"),
        ]
        for case_id, text in refused_cases:
            response = (
                await _request(reader, writer, case_id, "folder_complete", {"text": text})
            )[-1]
            validate_frame(response)
            assert response["error"]["code"] == -32602, (case_id, response)

        # Observer connection refused with standard observer access error (-32008).
        obs_r, obs_w = await asyncio.open_unix_connection(str(server.socket_path))
        try:
            obs_hello = await _hello(
                obs_r, obs_w, role="observer", features=["serve_observers", "folder_complete_v1"]
            )
            assert "folder_complete" not in obs_hello["result"]["capabilities"]["requests"]
            obs_resp = (
                await _request(obs_r, obs_w, "obs", "folder_complete", {"text": "~/"})
            )[-1]
            validate_frame(obs_resp)
            assert obs_resp["error"]["code"] == -32008
            assert obs_resp["error"]["data"] == {
                "code": "observer_read_only",
                "method": "folder_complete",
                "reason": "observer_read_only",
            }
        finally:
            obs_w.close()
            await obs_w.wait_closed()

        # Release the controller slot, then verify missing feature returns -32601.
        writer.close()
        await writer.wait_closed()
        no_feat_r, no_feat_w = await asyncio.open_unix_connection(str(server.socket_path))
        try:
            await _hello(no_feat_r, no_feat_w, features=[])
            denied = (
                await _request(no_feat_r, no_feat_w, "no-feat", "folder_complete", {"text": "~/"})
            )[-1]
            validate_frame(denied)
            assert denied["error"]["code"] == -32601
        finally:
            no_feat_w.close()
            await no_feat_w.wait_closed()
    finally:
        await close_serve(server, writer)
