"""Production-path voice tests: real processes, real files, real ffmpeg when installed."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.support.owned import await_or_fail
from zeta.core.process.child_exit import observe_child_exit
from zeta.voice import _capture_supervisor, audio, whisper_cpp
from zeta.voice.audio import (
    MAX_PCM_BYTES,
    MicrophoneSource,
    WavWriter,
    sweep_stale,
    validate_wav,
)
from zeta.voice.process import KILL_SECONDS, TERMINATE_SECONDS, OwnedProcess


def _reaped(pid: int) -> bool:
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return True
    return False


def _private_dir(root: Path, name: str) -> Path:
    directory = root / name
    directory.mkdir(mode=0o700, parents=True)
    (directory / audio.LOCK_NAME).touch(mode=0o600)
    return directory


def _start_time(pid: int) -> str:
    result = subprocess.run(
        ["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, check=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    return result.stdout.strip()


def _fake_ffmpeg(tmp_path: Path, script: str, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = tmp_path / "ffmpeg"
    fake.write_text(f"#!{sys.executable}\n" + script)
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.asyncio
@pytest.mark.parametrize("quit_command, code", [(True, 23), (False, 128 + signal.SIGKILL)], ids=["quit", "eof"])
async def test_capture_supervisor_reaps_ffmpeg_after_quit_or_control_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quit_command: bool, code: int
) -> None:
    probe = tmp_path / "child"
    _fake_ffmpeg(tmp_path, (
        "import os, signal\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"open({str(probe)!r}, 'w').write(f'{{os.getppid()}} {{os.getpid()}}')\n"
        "os.write(1, bytes(3200))\n"
        "assert os.read(0, 1) == b'q'\n"
        "os._exit(23)\n"
    ), monkeypatch)
    source = MicrophoneSource()
    try:
        await await_or_fail(source.start(tmp_path / audio.CAPTURE_NAME), what="first PCM from supervised child")
        supervisor = source._process
        assert supervisor is not None
        parent, child = map(int, probe.read_text().split())
        assert parent == supervisor.pid
        control = supervisor._popen.stdin
        assert control is not None
        if quit_command:
            # Keep control open so EOF cannot start the TERM grace period before the child exits.
            control.write(b"q")
            control.flush()
        else:
            # Simulate zeta dying. The child ignores TERM, so the supervisor must escalate and reap.
            control.close()
        assert await await_or_fail(supervisor.wait(), what="supervisor's ffmpeg exit result") == code
        assert _reaped(parent)
        assert await asyncio.to_thread(_process_state, child) == "", "supervisor left ffmpeg running or unreaped"
    finally:
        await await_or_fail(source.close(), what="close supervised capture")


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(os, "waitid"), reason="requires os.waitid to inject an intermediate status")
@pytest.mark.parametrize("owner", ["transcription", "capture"])
async def test_voice_owner_can_cancel_after_intermediate_child_status(
    owner: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = await asyncio.to_thread(
        subprocess.Popen, [sys.executable, "-c", "import os; os.read(0, 1)"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
    )
    real_waitid, real_waitpid, real_killpg = os.waitid, os.waitpid, os.killpg
    advanced, control_eof = threading.Event(), threading.Event()
    stopped = False
    exited = False
    reaps = []
    signals = []

    def waitid(kind: int, pid: int, options: int) -> os.waitid_result | SimpleNamespace | None:
        nonlocal stopped, exited
        if pid != child.pid:
            return real_waitid(kind, pid, options)
        if not options & os.WEXITED:
            return None
        if not stopped:
            stopped = True
            return SimpleNamespace(si_code=os.CLD_STOPPED)
        advanced.set()
        status = real_waitid(kind, pid, options)
        exited = status is not None
        return status

    def waitpid(pid: int, options: int) -> tuple[int, int]:
        if pid == child.pid:
            reaps.append(exited)
            advanced.set()
        return real_waitpid(pid, options)

    def killpg(pgid: int, sig: int) -> None:
        if pgid == child.pid:
            signals.append(sig)
        real_killpg(pgid, sig)

    with child, monkeypatch.context() as patch:
        # Inject the status at the OS boundary, keeping real exit, signal and reap.
        patch.setattr(os, "waitid", waitid)
        patch.setattr(os, "waitpid", waitpid)
        patch.setattr(os, "killpg", killpg)
        patch.setattr(subprocess, "Popen", lambda *args, **kwargs: child)
        process = supervisor = None
        try:
            if owner == "transcription":
                process = await OwnedProcess.spawn(["unused"])
            else:
                patch.setattr(_capture_supervisor, "os", Mock(wraps=os, P_PID=os.P_PID, read=Mock(return_value=b"")))
                patch.setattr(_capture_supervisor, "select", SimpleNamespace(
                    select=lambda readable, _w, _x, timeout: (readable if control_eof.wait(timeout) else [], [], []),
                ))
                supervisor = asyncio.create_task(asyncio.to_thread(_capture_supervisor._supervise, ["unused"], 1.0))
            assert await await_or_fail(asyncio.to_thread(advanced.wait, 5), what="owner handles intermediate status")
            assert not reaps, "voice owner began its final reap before the child had exited"
            if process is not None:
                await await_or_fail(process.kill(), what="cancel transcription after intermediate status")
                assert await await_or_fail(process.wait(), what="transcription exit") == -signal.SIGTERM
            else:
                assert supervisor is not None
                control_eof.set()
                assert await await_or_fail(asyncio.shield(supervisor), what="cancel capture") == 128 + signal.SIGTERM
            assert signals == [signal.SIGTERM]
            assert reaps == [True]
        finally:
            # Also release the real child if the assertion catches a premature blocking waitpid.
            if child.returncode is None and child.stdin is not None:
                child.stdin.close()
            if process is not None:
                await await_or_fail(process.wait(), what="settle transcription owner")
            if supervisor is not None:
                await await_or_fail(supervisor, what="settle capture supervisor")


def _process_state(pid: int) -> str:
    result = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=5, check=False,
    )
    return result.stdout.strip()


@pytest.mark.asyncio
async def test_normal_stop_forwards_q_and_drains_last_pcm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_ffmpeg(tmp_path, (
        "import os\n"
        "os.write(1, bytes(3200))\n"
        "assert os.read(0, 1) == b'q'\n"
        "os.write(1, bytes(6400))\n"
    ), monkeypatch)
    capture = tmp_path / audio.CAPTURE_NAME
    source = MicrophoneSource()
    try:
        await await_or_fail(source.start(capture), what="first PCM while ffmpeg waits for q")
        await await_or_fail(source.stop(), what="normal capture stop")
        validate_wav(capture)
        assert capture.stat().st_size == 44 + 3200 + 6400
    finally:
        await await_or_fail(source.close(), what="close fake capture")


@pytest.mark.asyncio
async def test_owned_process_waits_after_eperm_while_child_is_not_waitable(monkeypatch: pytest.MonkeyPatch) -> None:
    process = await OwnedProcess.spawn([sys.executable, "-c", "import sys; sys.stdin.buffer.read(1)"])
    child = process._popen
    stdin = child.stdin
    assert stdin is not None
    signals = []

    def deny_signal(pgid: int, sig: int) -> None:
        assert pgid == child.pid
        signals.append(sig)
        stdin.write(b"x")
        stdin.flush()
        raise PermissionError(errno.EPERM, os.strerror(errno.EPERM))

    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "killpg", deny_signal)
            await await_or_fail(process.kill(), what="wait for exit after EPERM")
        assert signals == [signal.SIGTERM]
        assert stdin.closed and child.returncode == 0 and _reaped(child.pid)
    finally:
        await await_or_fail(process.kill(), what="settle voice process")


@pytest.mark.asyncio
async def test_owned_process_reports_child_alive_after_sigkill_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, float]] = []
    stdin = io.BytesIO()
    child = Mock(spec=subprocess.Popen, pid=123, stdin=stdin)
    process = OwnedProcess(child, capture=False)

    def deny_signal(pgid: int, sig: int) -> None:
        assert pgid == child.pid
        events.append(("signal", sig))
        raise PermissionError(errno.EPERM, os.strerror(errno.EPERM))

    def time_out(timeout: float) -> bool:
        events.append(("wait", timeout))
        return False

    monkeypatch.setattr(os, "killpg", deny_signal)
    monkeypatch.setattr(process._exited, "wait", time_out)
    with pytest.raises(RuntimeError, match="voice child pid 123 did not exit by the SIGKILL deadline"):
        await await_or_fail(process.kill(), what="stop deadline")

    assert events == [
        ("signal", signal.SIGTERM),
        ("wait", TERMINATE_SECONDS),
        ("signal", signal.SIGKILL),
        ("wait", KILL_SECONDS),
    ]
    assert stdin.closed


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
@pytest.mark.asyncio
async def test_microphone_source_captures_fixture_into_private_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = tmp_path / "fixture.wav"
    with wave.open(str(fixture), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(bytes(16_000 * 2 * 5))  # 5 s of silence; stop ends it early
    monkeypatch.setenv("ZETA_VOICE_INPUT_FILE", str(fixture))
    directory = tmp_path / "run"
    directory.mkdir(mode=0o700)
    capture = directory / audio.CAPTURE_NAME
    source = MicrophoneSource()
    try:
        await await_or_fail(source.start(capture), what="ffmpeg first frame")
        supervisor = source._process
        assert supervisor is not None
        await await_or_fail(source.stop(), what="ffmpeg stop")
    finally:
        await await_or_fail(source.close(), what="close capture")
    assert _reaped(supervisor.pid)
    assert list(directory.iterdir()) == [capture]
    assert capture.stat().st_mode & 0o777 == 0o600
    validate_wav(capture)
    assert capture.stat().st_size < 44 + 16_000 * 2 * 5  # stopped before the fixture ended


def test_wav_writer_stops_storing_at_the_cap(tmp_path: Path) -> None:
    writer = WavWriter(tmp_path / "capture.wav", lambda: None)
    try:
        for _ in range(MAX_PCM_BYTES // 640_000 + 2):
            writer.write(bytes(640_000))
    finally:
        writer.close()
    assert writer.path.stat().st_size == 44 + MAX_PCM_BYTES
    validate_wav(writer.path)


def test_stale_sweep_removes_only_known_files_in_unlocked_directories(tmp_path: Path) -> None:
    stale = _private_dir(tmp_path, "stale")
    (stale / audio.CAPTURE_NAME).touch()
    locked = _private_dir(tmp_path, "locked")
    capture = locked / audio.CAPTURE_NAME
    capture.touch()
    with (locked / audio.LOCK_NAME).open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sweep_stale(tmp_path)
        assert not stale.exists()
        assert capture.exists()


def _serve(tmp_path: Path, body: bytes, monkeypatch: pytest.MonkeyPatch, *, digest: str | None = None) -> str:
    source = tmp_path / "remote.bin"
    source.write_bytes(body)
    monkeypatch.setattr(whisper_cpp, "MODEL_SHA256", digest or hashlib.sha256(body).hexdigest())
    return source.as_uri()


def test_model_download_publishes_only_a_verified_private_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    url = _serve(tmp_path, b"model weights", monkeypatch)
    target = tmp_path / "cache" / "ggml-small.en.bin"
    whisper_cpp.download_model(target, threading.Event(), url)
    assert target.read_bytes() == b"model weights"
    assert target.stat().st_mode & 0o777 == 0o600
    assert sorted(path.name for path in target.parent.iterdir()) == [target.name]


@pytest.mark.parametrize("fault", ["digest", "size", "connection"])
def test_model_download_rejects_bad_payload_and_removes_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    url = _serve(tmp_path, b"model weights", monkeypatch, digest="0" * 64 if fault == "digest" else None)
    if fault == "size":
        monkeypatch.setattr(whisper_cpp, "MAX_MODEL_BYTES", 4)
    if fault == "connection":
        opened: list[int] = []
        real_open = whisper_cpp.os.open

        def capture_open(*args: object, **kwargs: object) -> int:
            fd = real_open(*args, **kwargs)
            opened.append(fd)
            return fd

        monkeypatch.setattr(whisper_cpp.os, "open", capture_open)
        monkeypatch.setattr(
            whisper_cpp.urllib.request,
            "urlopen",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError("connection failed")),
        )
    target = tmp_path / "cache" / "ggml-small.en.bin"
    with pytest.raises((RuntimeError, OSError), match="sha256|exceeds|connection"):
        whisper_cpp.download_model(target, threading.Event(), url)
    assert list(target.parent.iterdir()) == []
    if fault == "connection":
        assert opened
        with pytest.raises(OSError):
            os.fstat(opened[0])


@pytest.mark.parametrize("cached", [b"model weights", b"tampered"], ids=["verified", "tampered"])
@pytest.mark.asyncio
async def test_prepare_reuses_cached_model_only_after_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cached: bytes
) -> None:
    monkeypatch.setattr(whisper_cpp, "MODEL_SHA256", hashlib.sha256(b"model weights").hexdigest())
    downloads: list[Path] = []
    monkeypatch.setattr(whisper_cpp, "download_model", lambda path, _stop: downloads.append(path))
    transcriber = whisper_cpp.WhisperCpp(zeta_home=tmp_path)
    model = tmp_path / "cache" / "voice" / "whisper.cpp" / "ggml-small.en.bin"
    model.parent.mkdir(parents=True)
    model.write_bytes(cached)
    await await_or_fail(transcriber.prepare(), what="prepare")
    assert downloads == ([] if cached == b"model weights" else [model])


@pytest.mark.asyncio
async def test_spawned_cancel_never_signals_after_wait_worker_reaps(monkeypatch: pytest.MonkeyPatch) -> None:
    waiting = threading.Event()
    reaped = threading.Event()
    signals_after_reap = []
    real_waitpid = os.waitpid
    real_killpg = os.killpg
    real_poll = subprocess.Popen.poll
    release_r, release_w = os.pipe()
    try:
        # The child exits only once the stop path releases it.
        gated_child = await asyncio.to_thread(
            subprocess.Popen,
            [sys.executable, "-c", "import os, sys; os.read(int(sys.argv[1]), 1); print('drained')", str(release_r)],
            pass_fds=(release_r,), stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
        )
        with gated_child as child:
            def waitpid(pid: int, options: int) -> tuple[int, int]:
                if pid == child.pid and not options:
                    waiting.set()
                result = real_waitpid(pid, options)
                if result[0] == child.pid:
                    reaped.set()
                return result

            def observe(pid: int) -> None:
                if pid == child.pid:
                    waiting.set()
                observe_child_exit(pid)

            def poll(popen: subprocess.Popen[bytes]) -> int | None:
                status = real_poll(popen)
                if popen is child and status is None:
                    os.write(release_w, b"x")
                    assert reaped.wait(10), "old wait worker did not reap between poll and signal"
                return status

            def killpg(pid: int, sig: int) -> None:
                if pid != child.pid:
                    real_killpg(pid, sig)
                    return
                if reaped.is_set():
                    signals_after_reap.append(sig)
                else:
                    os.write(release_w, b"x")
                    observe_child_exit(pid)
                    assert not reaped.is_set(), "owner reaped before its group signal finished"

            with monkeypatch.context() as patch:
                patch.setattr(os, "waitpid", waitpid)
                patch.setattr("zeta.voice.process.observe_child_exit", observe)
                patch.setattr(os, "killpg", killpg)
                # Keep the real spawn and pipe readers; supply the gated leader at Popen.
                patch.setattr(subprocess, "Popen", lambda *args, **kwargs: child)
                patch.setattr(child, "poll", lambda: poll(child))
                process = await OwnedProcess.spawn(["unused"])
                waiter = asyncio.create_task(asyncio.wait_for(process.wait(), 10))
                try:
                    assert await asyncio.to_thread(waiting.wait, 10)
                    waiter.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await await_or_fail(waiter, what="cancel voice wait")
                    await await_or_fail(process.kill(), what="stop voice child")
                    assert signals_after_reap == [], "cancel signaled the group after the wait worker reaped its leader"
                    assert await await_or_fail(process.wait(), what="final voice result") == 0
                    assert bytes(process.stdout) == b"drained\n"
                    assert reaped.is_set()
                    await await_or_fail(process.kill(), what="stop already reaped voice child")
                    assert signals_after_reap == []
                finally:
                    os.close(release_w)
                    release_w = -1
                    if not waiter.done():
                        waiter.cancel()
                    await await_or_fail(process.wait(), what="settle voice child")
    finally:
        if release_w != -1:
            os.close(release_w)
        os.close(release_r)


def test_stale_sweep_never_signals_after_identity_check_and_reap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = _private_dir(tmp_path, "stale")
    capture = directory / audio.CAPTURE_NAME
    capture.write_bytes(b"leftover audio")
    signals = []
    with subprocess.Popen(["/bin/sh", "-c", "read line"], stdin=subprocess.PIPE, start_new_session=True) as child:
        start = _start_time(child.pid)
        with (directory / audio.LOCK_NAME).open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            (directory / "ffmpeg.json").write_text(json.dumps({"pid": child.pid, "start": start}))
        identity_check = getattr(audio, "is_recorded_process", None)

        def exit_and_reap() -> None:
            assert child.stdin is not None
            child.stdin.close()
            child.wait(timeout=10)
            assert _reaped(child.pid)

        def check_then_reap(pid: int, recorded_start: str) -> bool:
            assert identity_check is not None and identity_check(pid, recorded_start), "record must match a real leader"
            exit_and_reap()
            return True

        if identity_check is None:
            exit_and_reap()
        else:
            monkeypatch.setattr(audio, "is_recorded_process", check_then_reap)

        def record_signal(pid: int, sig: int) -> None:
            signals.append((pid, sig))
            raise ProcessLookupError

        monkeypatch.setattr(os, "killpg", record_signal)
        sweep_stale(tmp_path)
        assert signals == [], "stale sweep signaled a recovered group after its leader was reaped"
        assert not capture.exists()
