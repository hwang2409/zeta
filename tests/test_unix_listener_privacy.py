from __future__ import annotations

import ctypes
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from textwrap import dedent

import pytest

from tests.support.processes import SPAWN_DEADLINE_SECONDS
from zeta._unix_permissions import prepare_socket_directory


def _add_inherited_acl(directory: Path) -> None:
    # Same ACL as `chmod +a 'everyone allow search,write,file_inherit,only_inherit'`, set in-process:
    # an exec of /bin/chmod stalled past 10 s on a loaded macOS runner (ZETA-155).
    libc = ctypes.CDLL(None, use_errno=True)
    libc.acl_from_text.argtypes = (ctypes.c_char_p,)
    libc.acl_from_text.restype = ctypes.c_void_p
    libc.acl_set_file.argtypes = (ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p)
    libc.acl_free.argtypes = (ctypes.c_void_p,)
    acl = libc.acl_from_text(
        b"!#acl 1\ngroup:ABCDEFAB-CDEF-ABCD-EFAB-CDEF0000000C:everyone:12:allow,file_inherit,only_inherit:write,execute\n"
    )
    assert acl, os.strerror(ctypes.get_errno())
    try:
        assert libc.acl_set_file(os.fsencode(directory), 0x100, acl) == 0, os.strerror(ctypes.get_errno())  # ACL_TYPE_EXTENDED
    finally:
        libc.acl_free(acl)


@pytest.mark.parametrize(
    ("mode", "acl", "ancestor_mode", "private", "default_path"),
    [
        pytest.param(None, False, 0o755, True, False, id="new-restrictive-umask"),
        pytest.param(0o700, False, 0o755, True, False, id="private"),
        pytest.param(0o755, False, 0o755, False, False, id="owned-public"),
        pytest.param(0o777, False, 0o755, False, False, id="shared"),
        pytest.param(0o700, False, 0o777, False, False, id="shared-ancestor"),
        pytest.param(0o755, False, 0o700, True, True, id="public-run-private-home"),
        pytest.param(0o755, False, 0o755, False, False, id="public-run-public-home"),
        # ancestor_mode None: zeta creates the missing home itself, under a group-write umask.
        pytest.param(None, False, None, True, True, id="new-home-group-umask"),
        pytest.param(
            0o700, True, 0o700, False, False, id="inheritable-acl",
            marks=pytest.mark.skipif(sys.platform != "darwin", reason="requires macOS ACLs"),
        ),
    ],
)
def test_unix_socket_privacy(
    mode: int | None, acl: bool, ancestor_mode: int | None, private: bool, default_path: bool
) -> None:
    script = dedent("""\
        import asyncio
        import os
        import stat
        import sys
        from pathlib import Path
        from unittest.mock import AsyncMock, patch
        from zeta.server.server import ZetaServer
        from zeta.server.transport import _UnixSocketListener

        async def accept(reader, writer):
            writer.close()
            await writer.wait_closed()

        async def main():
            parent_existed = path.parent.exists()
            ready = asyncio.start_unix_server
            if server is not None:
                assert server.socket_path == path

            async def check_listen(*args, **kwargs):
                assert private, 'unsafe socket directory reached listen'
                assert stat.S_IMODE(path.stat().st_mode) == 0o600, 'socket not private before listen'
                return await ready(*args, **kwargs)

            with (
                patch.object(asyncio, 'start_unix_server', AsyncMock(side_effect=check_listen)) as listen,
                patch.object(os, 'chmod', wraps=os.chmod) as chmod,
            ):
                try:
                    if server is not None:
                        await server.start()
                    else:
                        listener = await _UnixSocketListener.start(path, accept)
                except ValueError as exc:
                    assert not private, str(exc)
                    assert str(path.parent) in str(exc)
                    assert 'private owner-only directory' in str(exc)
                    listen.assert_not_awaited()
                    assert not path.with_suffix('.sock.lock').exists()
                else:
                    try:
                        listen.assert_awaited_once()
                        _, writer = await asyncio.open_unix_connection(path)
                        writer.close()
                        await writer.wait_closed()
                    finally:
                        if server is None:
                            await listener.close()
                finally:
                    if server is not None:
                        await server.close()
                assert not path.exists()
                changed = {Path(call.args[0]) for call in chmod.call_args_list}
                assert path.parent.parent not in changed
                if parent_existed:
                    assert path.parent not in changed

        path = Path(sys.argv[1])
        private = sys.argv[2] == 'True'
        server = ZetaServer(home=path.parent.parent, provider='codex') if sys.argv[3] == 'True' else None
        asyncio.run(main())
    """)
    # Restrict the umask in the child, not in the threaded pytest process.
    with tempfile.TemporaryDirectory(prefix="zeta-", dir="/tmp") as root:
        ancestor = Path(root).resolve()
        if ancestor_mode is None:
            ancestor /= "home"
        else:
            ancestor.chmod(ancestor_mode)
        parent = ancestor / "run"
        if mode is not None:
            parent.mkdir()
            parent.chmod(mode)
        if acl:
            _add_inherited_acl(parent)
        metadata = parent.stat() if mode is not None else None
        environment = os.environ.copy()
        environment.pop("ZETA_ACCOUNT_HOME", None)
        if default_path and private:
            environment["ZETA_ACCOUNT_HOME"] = str(ancestor / "account-home")
        result = subprocess.run(
            [sys.executable, "-c", script, str(parent / "serve.sock"), str(private), str(default_path)],
            env=environment,
            umask=0o002 if ancestor_mode is None else 0o277 if mode is None else 0o022,
            timeout=SPAWN_DEADLINE_SECONDS,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert stat.S_IMODE(ancestor.stat().st_mode) == (ancestor_mode or 0o700)
        assert stat.S_IMODE(parent.stat().st_mode) == (0o700 if mode is None else mode)
        if metadata is not None and not private:
            assert parent.stat().st_ctime_ns == metadata.st_ctime_ns


def test_socket_directory_dotdot_cannot_borrow_a_private_ancestor() -> None:
    with tempfile.TemporaryDirectory(prefix="zeta-", dir="/tmp") as root:
        base = Path(root).resolve()
        base.chmod(0o755)
        (base / "private").mkdir(mode=0o700)
        public = base / "public"
        public.mkdir()
        public.chmod(0o755)

        with pytest.raises(ValueError, match="private owner-only directory"):
            prepare_socket_directory(public)
        with pytest.raises(ValueError, match="private owner-only directory"):
            prepare_socket_directory(base / "private" / ".." / "public")
