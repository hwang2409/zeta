from __future__ import annotations

import argparse
import os
import pty
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

import zeta.cli.main as cli_main
from tests.support.owned import hang_guard
from tests.support.processes import read_pty_until, reap_process, wait_path
from tests.support.sockets import short_socket_path
from zeta.cli.main import build_parser, main
from zeta.core.commands.completion import completion_script
from zeta.project_registry import ProjectRegistry


@contextmanager
def _running_zeta(tmp_path: Path, **env: str) -> Iterator[int]:
    socket_path = short_socket_path(tmp_path)
    with subprocess.Popen(
        [
            str(Path(sys.executable).with_name("zeta")),
            "serve", "--provider", "ollama", "--model", "test", "--socket", str(socket_path),
        ],
        env={**os.environ, "ZETA_HOME": str(tmp_path / "home"), "TMPDIR": str(tmp_path), **env},
    ) as process:
        try:
            wait_path(socket_path, what="zeta serve startup")
            yield process.pid
        finally:
            process.terminate()
            reap_process(process, timeout=10)


def _darwin_process_name(pid: int) -> str:
    return subprocess.check_output(
        ["ps", "-o", "ucomm=", "-p", str(pid)], text=True, timeout=hang_guard(10),
    ).strip()


@pytest.mark.platform
@pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="tmux process lookup")
def test_cli_has_zeta_foreground_command(tmp_path: Path) -> None:
    if sys.platform == "darwin":
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        marker = Path(sys.base_prefix) / "lib" / version / "EXTERNALLY-MANAGED"
        if not marker.is_file() or b"managed by uv" not in marker.read_bytes():
            pytest.skip("macOS process naming requires uv-managed CPython")

    with _running_zeta(tmp_path) as pid:
        # Observe the same process fields tmux reads in the foreground lookup.
        if sys.platform == "darwin":
            command = _darwin_process_name(pid)
        else:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0", 1)[0].decode()
        assert Path(command).name == "zeta"
        # Startup reached the CLI again after exec without a loop or a leftover alias.
        assert not list(tmp_path.glob(f"zeta-exec-{pid}-*"))


@pytest.mark.platform
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS interpreter eligibility")
def test_cli_keeps_original_name_for_unmanaged_darwin_python(tmp_path: Path) -> None:
    # Override the base path before the installed entry point runs, without
    # requiring a second Python installation or changing the actual runtime.
    (tmp_path / "sitecustomize.py").write_text(
        f"import sys\nsys.base_prefix = {str(tmp_path)!r}\n", encoding="utf-8",
    )
    with _running_zeta(tmp_path, PYTHONPATH=str(tmp_path)) as pid:
        assert _darwin_process_name(pid) == _darwin_process_name(os.getpid())
        assert not list(tmp_path.glob(f"zeta-exec-{pid}-*"))


def test_cli_import_does_not_import_command_only_modules() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import zeta.cli.main; "
                "assert not any(name in sys.modules for name in ("
                "'httpx', 'prompt_toolkit.patch_stdout', 'zeta.accounts.login', "
                "'zeta.providers.factory', 'zeta.tui.errors'))"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout == ""


@pytest.mark.parametrize("argv", [["completion", "zsh"], ["--help"]])
def test_cli_dispatch_keeps_heavy_modules_out_of_light_commands(
    argv: list[str],
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import zeta.cli.main as cli; "
                f"argv = {argv!r}\n"
                "try:\n    cli.main(argv)\n"
                "except SystemExit as exc:\n    assert exc.code == 0\n"
                "assert not any(name in sys.modules for name in "
                "('httpx', 'zeta.accounts', 'zeta.oauth'))"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stderr == ""


@pytest.mark.parametrize(("argv", "exit_code"), [(["--help"], 0), (["--bad-option"], 2)])
def test_cli_usage_hides_remote_bridge(
    argv: list[str], exit_code: int, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(argv)

    assert exc.value.code == exit_code
    captured = capsys.readouterr()
    output = captured.out if exit_code == 0 else captured.err
    assert output.startswith("usage:")
    assert "__remote_bridge" not in output
    assert "==SUPPRESS==" not in output


def test_cli_dispatches_remote_bridge(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["__remote_bridge", "attach"]) == 2
    assert capsys.readouterr().err == "zeta remote bridge: attach requires a session id\n"


def test_cli_account_error_exit_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from zeta.accounts import AccountError

    def raise_account_error(_: list[str] | None) -> int:
        raise AccountError("account failed")

    # test-contract: seam patch the console entry point to verify AccountError identity.
    monkeypatch.setattr(cli_main, "_main", raise_account_error)

    assert cli_main.main([]) == 2
    assert capsys.readouterr().err == "zeta: account failed\n"


def test_cli_import_does_not_import_tui_app() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from zeta.cli.main import build_parser; build_parser().parse_args(['-p', 'hello']); build_parser().parse_args(['serve', '--port', '0']); print('zeta.tui.app' in sys.modules)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "False"


def test_mcp_add_requires_a_name_after_empty_inline_option(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--model=", "mcp", "add", "--", "echo", "x"])

    assert exc.value.code == 2
    assert "the following arguments are required: name" in capsys.readouterr().err


def test_mcp_add_preserves_command_tail_after_separate_model_value() -> None:
    args = build_parser().parse_args(
        ["--model", "m", "mcp", "add", "local", "--", "echo", "x"]
    )

    assert args.model == "m"
    assert args.server_command == ["echo", "x"]


def test_removed_fake_provider_has_clear_cli_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit, match="2"):
        build_parser().parse_args(["--provider", "fake"])

    assert (
        "the fake provider was removed; choose claude, codex or ollama"
        in capsys.readouterr().err
    )


class _TTYInput:
    def __init__(self, value: str) -> None:
        self.value = value

    def isatty(self) -> bool:
        return True

    def readline(self) -> str:
        return self.value


class _TTYOutput:
    def __init__(self) -> None:
        self.value = ""

    def isatty(self) -> bool:
        return True

    def write(self, value: str) -> int:
        self.value += value
        return len(value)

    def flush(self) -> None:
        pass


def _seed_cli_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[ProjectRegistry, str, Path]:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("demo", "scope", repo)
    registry.initialize_memory(project.project_id)
    snapshot = registry.memory_snapshot(project.project_id)
    registry.compare_and_swap_memory(
        project.project_id,
        expected_digest=snapshot.digest,
        updates={"state.md": "# State\nautomatic\n"},
        provenance={"session_id": "s", "seq_start": 1, "seq_end": 1},
    )
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(repo)
    return registry, project.project_id, repo


def test_cli_memory_accept_refuses_non_interactive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    registry, project_id, _ = _seed_cli_memory(tmp_path, monkeypatch)
    assert main(["project", "memory", "accept", "state.md"]) != 0
    error = capsys.readouterr().err
    assert "interactive terminal" in error
    assert registry.memory_log(project_id)[-1]["provenance"] != {"accepted_by": "user"}


def test_cli_memory_accept_refuses_inside_tool_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry, project_id, _ = _seed_cli_memory(tmp_path, monkeypatch)
    monkeypatch.setenv("ZETA_TOOL_SUBPROCESS", "1")
    stdin = _TTYInput("accept\n")
    stdout = _TTYOutput()
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.setattr("sys.stdout", stdout)
    assert main(["project", "memory", "accept", "state.md"]) != 0
    assert registry.memory_log(project_id)[-1]["provenance"] != {"accepted_by": "user"}


def test_cli_memory_accept_interactive_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry, project_id, _ = _seed_cli_memory(tmp_path, monkeypatch)
    stdin = _TTYInput("state.md\n")
    stdout = _TTYOutput()
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.setattr("sys.stdout", stdout)
    assert main(["project", "memory", "accept", "state.md"]) == 0
    assert registry.memory_log(project_id)[-1]["provenance"] == {"accepted_by": "user"}

    registry, project_id, _ = _seed_cli_memory(tmp_path / "wrong", monkeypatch)
    monkeypatch.setattr("sys.stdin", _TTYInput("nope\n"))
    monkeypatch.setattr("sys.stdout", _TTYOutput())
    assert main(["project", "memory", "accept", "state.md"]) != 0
    assert registry.memory_log(project_id)[-1]["provenance"] != {"accepted_by": "user"}


def test_completion_parser_accepts_both_shells() -> None:
    parser = build_parser()

    assert parser.parse_args(["completion", "zsh"]).shell == "zsh"
    assert parser.parse_args(["completion", "bash"]).shell == "bash"


def test_completion_scripts_are_deterministic_and_cover_cli_surface() -> None:
    parser = build_parser()
    required = _parser_surface(parser)
    root_flags = _parser_options(parser)
    subparsers = next(
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    serve_flags = _parser_options(subparsers.choices["serve"])
    serve_only_flags = serve_flags - root_flags

    for shell in ("zsh", "bash"):
        script = completion_script(shell)
        assert script == completion_script(shell)
        assert all(value in script for value in required)
        assert all(value in script for value in serve_flags)
        if shell == "bash":
            top_flags = script.split('local top_flags="', 1)[1].split('"', 1)[0]
            assert all(value in top_flags for value in root_flags)
            assert not any(value in top_flags for value in serve_only_flags)
        else:
            root_arguments = script.split("'1:command", 1)[0]
            assert all(value in root_arguments for value in root_flags)
            assert not any(value in root_arguments for value in serve_only_flags)


def _parser_surface(parser: argparse.ArgumentParser) -> set[str]:
    surface: set[str] = set()

    def visit(current: argparse.ArgumentParser) -> None:
        for action in current._actions:
            if action.help != argparse.SUPPRESS:
                surface.update(action.option_strings)
            if isinstance(action, argparse._SubParsersAction):
                for name, subparser in action.choices.items():
                    if subparser._defaults.get("_hidden", False):
                        continue
                    surface.add(name)
                    visit(subparser)

    visit(parser)
    return surface


def _parser_options(parser: argparse.ArgumentParser) -> set[str]:
    return {
        option
        for action in parser._actions
        if action.help != argparse.SUPPRESS
        for option in action.option_strings
    }


def _run_zsh_completion(
    script: str, line: bytes, tmp_path: Path, *, cwd: Path | None = None
) -> bytes:
    tmp_path.mkdir()
    zshrc = tmp_path / ".zshrc"
    # Emit the completed buffer and a marker after the real ZLE widget returns.
    zshrc.write_text(
        "PS1='ZETA_READY> '\n"
        "autoload -Uz compinit\n"
        f"compinit -d {tmp_path / '.zcompdump'}\n"
        f"source {script}\n"
        "_zeta_test_complete() {\n"
        "  zle expand-or-complete\n"
        "  zle -R\n"
        "  print -rn -- \"$BUFFER\"$'\\x1eZETA_COMPLETE\\x1f'\n"
        "}\n"
        "zle -N _zeta_test_complete\n"
        "bindkey '^I' _zeta_test_complete\n",
        encoding="utf-8",
    )
    master, slave = pty.openpty()
    process = None
    try:
        process = subprocess.Popen(
            ["zsh", "-i"],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env={**os.environ, "HOME": str(tmp_path), "ZDOTDIR": str(tmp_path)},
            cwd=cwd,
        )
        os.close(slave)
        slave = -1
        output = bytearray()
        read_pty_until(master, b"ZETA_READY> ", process=process, output=output)
        start = len(output)
        os.write(master, line + b"\t")
        read_pty_until(
            master,
            b"\x1eZETA_COMPLETE\x1f",
            process=process,
            output=output,
            start=start,
        )
        reap_process(process, timeout=0)
        return bytes(output[start:])
    finally:
        if process is not None and process.poll() is None:
            reap_process(process, timeout=0)
        if slave >= 0:
            os.close(slave)
        os.close(master)


def _run_bash_completion(script: Path, line: bytes, tmp_path: Path) -> bytes:
    tmp_path.mkdir()
    master, slave = pty.openpty()
    process = None
    ready_marker = b"\x1eZETA_BASH_READY\x1f"
    sourced_marker = b"\x1eZETA_BASH_SOURCED\x1f"
    complete_marker = b"\x1eZETA_BASH_COMPLETE\x1f"
    try:
        process = subprocess.Popen(
            ["bash", "--noprofile", "--norc", "-i"],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env={
                **os.environ,
                "HOME": str(tmp_path),
                "PS1": ready_marker.decode(),
            },
            cwd=tmp_path,
        )
        os.close(slave)
        slave = -1
        output = bytearray()
        read_pty_until(master, ready_marker, process=process, output=output)
        start = len(output)
        os.write(
            master,
            (
                f"source {script}; "
                # test-contract: seam wrap real completion to emit candidates and done.
                "_zeta_definition=$(declare -f _zeta_completions); "
                'eval "${_zeta_definition/_zeta_completions/'
                '_zeta_test_completions}"; '
                "_zeta_completions() { _zeta_test_completions; "
                "printf '\\n%s\\n\\036ZETA_BASH_COMPLETE\\037' "
                '"${COMPREPLY[*]}"; }; '
                "printf '\\036ZETA_BASH_SOURCED\\037'\n"
            ).encode(),
        )
        read_pty_until(
            master, sourced_marker, process=process, output=output, start=start
        )
        start = len(output)
        os.write(master, line + b"\t")
        read_pty_until(
            master, complete_marker, process=process, output=output, start=start
        )
        return bytes(output[start:])
    finally:
        if process is not None and process.poll() is None:
            reap_process(process, timeout=0)
        if slave >= 0:
            os.close(slave)
        os.close(master)


def test_zsh_completion_runs_live_for_global_options(tmp_path) -> None:
    if shutil.which("zsh") is None:
        pytest.skip("zsh is not installed")
    script = tmp_path / "_zeta"
    script.write_text(completion_script("zsh"), encoding="utf-8")

    top_level = _run_zsh_completion(script, b"zeta ", tmp_path / "top")
    session = _run_zsh_completion(
        script, b"zeta --verbose session ", tmp_path / "session"
    )
    provider = _run_zsh_completion(
        script, b"zeta --provider claude ", tmp_path / "provider"
    )
    mcp = _run_zsh_completion(script, b"zeta mcp ", tmp_path / "mcp")
    mcp_add = _run_zsh_completion(script, b"zeta mcp add --", tmp_path / "mcp-add")
    mcp_show = _run_zsh_completion(script, b"zeta mcp show --", tmp_path / "mcp-show")
    resident = _run_zsh_completion(script, b"zeta resident ", tmp_path / "resident")
    resident_run = _run_zsh_completion(script, b"zeta resident run --", tmp_path / "resident-run")
    resident_health = _run_zsh_completion(
        script, b"zeta resident health --", tmp_path / "resident-health"
    )

    assert b"bad substitution" not in (
        top_level
        + session
        + provider
        + mcp
        + mcp_add
        + mcp_show
        + resident
        + resident_run
        + resident_health
    )
    assert b"login" in top_level and b"completion" in top_level and b"resident" in top_level
    assert b"list" in session and b"rename" in session
    assert b"login" in provider and b"session" in provider
    assert b"add" in mcp and b"login" in mcp and b"logout" in mcp
    assert b"--scope" in mcp_add and b"--url" in mcp_add and b"--oauth" in mcp_add
    assert b"--scope" in mcp_show and b"--json" in mcp_show
    assert b"run" in resident and b"health" in resident
    assert b"--session" in resident_run and b"--project" in resident_run
    assert b"--session" in resident_health and b"--project" not in resident_health


def test_bash_completion_runs_live_for_global_options(tmp_path) -> None:
    if shutil.which("bash") is None:
        pytest.skip("bash is not installed")
    script = tmp_path / "zeta"
    script.write_text(completion_script("bash"), encoding="utf-8")
    probe = """
source "$1"
probe() {
    COMP_WORDS=($@)
    COMP_CWORD=$(($# - 1))
    _zeta_completions
    printf '<%s>\n' "${COMPREPLY[*]}"
}
probe zeta ''
probe zeta --verbose session ''
probe zeta --provider claude ''
probe zeta mcp ''
probe zeta mcp add --
probe zeta mcp show --
probe zeta resident ''
probe zeta resident run --
probe zeta resident health --
"""
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", probe, "bash", str(script)],
        check=True,
        capture_output=True,
        text=True,
    )

    lines = result.stdout.splitlines()
    assert "login" in lines[0] and "completion" in lines[0] and "resident" in lines[0]
    assert "list" in lines[1] and "rename" in lines[1]
    assert "login" in lines[2] and "session" in lines[2]
    assert "add" in lines[3] and "login" in lines[3] and "logout" in lines[3]
    assert "--scope" in lines[4] and "--url" in lines[4] and "--oauth" in lines[4]
    assert "--scope" in lines[5] and "--json" in lines[5]
    assert "run" in lines[6] and "health" in lines[6]
    assert "--session" in lines[7] and "--project" in lines[7]
    assert "--session" in lines[8] and "--project" not in lines[8]


def test_bash_completion_routes_split_equals_options_in_a_live_shell(tmp_path) -> None:
    if shutil.which("bash") is None:
        pytest.skip("bash is not installed")
    script = tmp_path / "zeta"
    script.write_text(completion_script("bash"), encoding="utf-8")

    output = _run_bash_completion(
        script, b"zeta --provider=claude session ", tmp_path / "probe"
    )

    assert b"list" in output and b"rename" in output
    assert b"--socket" not in output
    assert b"--port" not in output
    assert b"--cwd" not in output


def test_completion_command_prints_without_reading_runtime_state(capsys) -> None:
    assert main(["completion", "bash"]) == 0
    output = capsys.readouterr().out

    assert output.startswith("# install: zeta completion bash")
    assert "complete -F _zeta_completions zeta" in output


def test_resident_help_surface_is_exact(capsys: pytest.CaptureFixture[str]) -> None:
    for argv, expected in (
        (
            ["resident", "--help"],
            ("resident [-h] {run,health}", "run", "health"),
        ),
        (
            ["resident", "run", "--help"],
            (
                "resident run [-h] --session SESSION_ID --project PROJECT_ID",
                "--session SESSION_ID",
                "--project PROJECT_ID",
                "exact 32-hex existing top-level project session ID",
                "exact registered project ID owning the session",
            ),
        ),
        (
            ["resident", "health", "--help"],
            (
                "resident health [-h] --session SESSION_ID",
                "--session SESSION_ID",
                "exact 32-hex resident session ID",
            ),
        ),
    ):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        normalized = " ".join(captured.out.split())
        for snippet in expected:
            assert snippet in normalized


def test_global_max_turns_reaches_served_sessions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import zeta.server

    seen: dict[str, object] = {}

    class FakeServer:
        def __init__(self, **kwargs: object) -> None:
            seen.update(kwargs)

    async def fake_run_server(server: object) -> None:
        seen["ran"] = isinstance(server, FakeServer)

    monkeypatch.setattr(zeta.server, "ZetaServer", FakeServer)
    monkeypatch.setattr(zeta.server, "run_server", fake_run_server)

    assert main(["--max-turns", "7", "serve", "--cwd", str(tmp_path)]) == 0
    assert seen["max_turns"] == 7
    assert seen["ran"] is True
