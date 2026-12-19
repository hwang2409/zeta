import io
import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.credentials import named_account_credentials
from tests.support.owned import hang_guard
from tests.support.processes import SPAWN_DEADLINE_SECONDS, wait_readable
from zeta import decisions
from zeta.accounts import AccountId
from zeta.cli import main as cli
from zeta.codex import CodexHTTPError
from zeta.oauth import OAuthTokens

_INPUT = "private input: café\n"
_INPUT_LIMIT = 10_485_760
_INVALID_REQUEST = "zeta decisions: invalid input or questions; see zeta decisions --help\n"
_SECRET = "fake-bearer-canary"
_QUESTIONS = [
    {"type": "predicate", "instructions": "Is this true?"},
    {
        "type": "choice", "instructions": "Pick one.",
        "choices": [{"value": True}, {"value": "true"}],
    },
    {
        "type": "score", "instructions": "Rate this.",
        "levels": [{"label": "low"}, {"label": "high"}],
    },
]


@pytest.fixture
def fake_client(monkeypatch):
    fake = SimpleNamespace(requests=[], accounts=[], error=None, response=None)

    async def decide(request, *, account=None):
        fake.requests.append(request)
        fake.accounts.append(account)
        if fake.error is not None:
            raise fake.error
        return fake.response

    monkeypatch.setattr(decisions, "decide", decide)
    return fake


@pytest.mark.parametrize("from_file", [True, False], ids=["files", "stdin-and-flags"])
def test_decisions_prints_typed_answers(from_file, tmp_path, monkeypatch, capsys, fake_client):
    answers = [
        {"type": "predicate", "name": None, "probability": 0.8},
        {
            "type": "choice", "name": None, "choice": True, "confidence": 0.9,
            "probabilities": [{"value": True, "probability": 0.9}, {"value": "true", "probability": 0.1}],
        },
        {
            "type": "score", "name": None, "score": 0.75, "confidence": 0.75,
            "probabilities": [
                {"value": 0, "label": "low", "probability": 0.25},
                {"value": 1, "label": "high", "probability": 0.75},
            ],
        },
    ]
    fake_client.response = {"answers": answers, "model": "gpt-6-luna", "usage": {}}
    if from_file:
        input_path = tmp_path / "note.txt"
        input_path.write_text(_INPUT, encoding="utf-8")
        questions_path = tmp_path / "questions.json"
        questions_path.write_text(json.dumps(_QUESTIONS), encoding="utf-8")
        args = ["--input", str(input_path), "--questions", str(questions_path)]
    else:
        monkeypatch.setattr(sys, "stdin", io.StringIO(_INPUT))
        args = [arg for question in _QUESTIONS for arg in ("--question", json.dumps(question))]

    assert cli.main(["decisions", *args]) == 0

    assert fake_client.requests == [{"input": _INPUT, "questions": _QUESTIONS}]
    out = capsys.readouterr()
    decoded = json.loads(out.out)
    assert decoded == answers
    assert decoded[1]["choice"] is True
    assert out.err == ""


def test_decisions_account_flag_selects_named_codex_account(tmp_path, monkeypatch, capsys, fake_client):
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.delenv("ZETA_ACCOUNT_HOME", raising=False)
    named_account_credentials(home, "codex", "work").save(OAuthTokens("access", "refresh", 9_999_999_999.0))
    fake_client.response = {"answers": []}
    question = ["--question", json.dumps(_QUESTIONS[0])]

    def run(*args):
        monkeypatch.setattr(sys, "stdin", io.StringIO(_INPUT))
        try:
            return cli.main(["decisions", *args, *question])
        except SystemExit as exc:  # argparse rejects an unknown flag by exiting
            return exc.code

    assert run("--account", "work") == 0, capsys.readouterr().err
    assert fake_client.accounts == [AccountId("codex", "work")]
    assert capsys.readouterr() == ("[]\n", "")

    assert run() == 0
    assert fake_client.accounts[-1] is None, "without --account the library default must stay in effect"
    capsys.readouterr()

    assert run("--account", "missing") == 1
    assert capsys.readouterr() == ("", "zeta decisions: account codex:missing does not exist\n")
    assert len(fake_client.requests) == 2, "an unknown account must fail before any request"


@pytest.mark.parametrize("from_file", [True, False], ids=["file", "stdin"])
@pytest.mark.parametrize("extra", [0, 1], ids=["exact-limit", "limit-plus-one"])
def test_decisions_counts_decoded_characters(from_file, extra, tmp_path, monkeypatch, capsys, fake_client):
    text = "a" + "é" * (_INPUT_LIMIT + extra - 1)
    args = ["decisions", "--question", json.dumps(_QUESTIONS[0])]
    if from_file:
        path = tmp_path / "note.txt"
        path.write_text(text, encoding="utf-8")
        args += ["--input", str(path)]
    else:
        stdin = io.TextIOWrapper(io.BytesIO(text.encode()), encoding="utf-8")
        monkeypatch.setattr(sys, "stdin", stdin)
    fake_client.response = {"answers": []}

    status = cli.main(args)

    if extra:
        assert status == 2, "oversized input reached decide instead of failing during intake"
        assert fake_client.requests == []
        assert capsys.readouterr() == ("", _INVALID_REQUEST)
    else:
        assert status == 0
        assert fake_client.requests == [{"input": text, "questions": [_QUESTIONS[0]]}]
        assert capsys.readouterr() == ("[]\n", "")


@pytest.mark.parametrize("from_file", [True, False], ids=["file", "stdin"])
def test_decisions_reports_decode_error_and_cleans_up(from_file, tmp_path, monkeypatch, capsys, fake_client):
    path = tmp_path / "note.txt"
    raw = _INPUT.encode() + b"\xc3"  # Truncated UTF-8 at EOF after a valid prefix.
    args = ["decisions", "--question", json.dumps(_QUESTIONS[0])]
    if from_file:
        path.write_bytes(raw)
        args += ["--input", str(path)]
        opened = []
        open_file = Path.open

        def track_open(self, *args, **kwargs):
            stream = open_file(self, *args, **kwargs)
            if self == path:
                opened.append(stream)
            return stream

        monkeypatch.setattr(Path, "open", track_open)
    else:
        stdin = io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8", errors="strict")
        monkeypatch.setattr(sys, "stdin", stdin)

    assert cli.main(args) == 2
    assert fake_client.requests == []
    assert capsys.readouterr() == ("", "zeta decisions: could not read input text\n")
    if from_file:
        assert len(opened) == 1 and opened[0].closed
    else:
        assert not stdin.closed


@pytest.mark.parametrize("from_file", [True, False], ids=["file", "flag"])
def test_decisions_rejects_invalid_json_without_echoing_it(
    from_file, tmp_path, monkeypatch, capsys, fake_client
):
    monkeypatch.setattr(sys, "stdin", io.StringIO(_INPUT))
    malformed = '{"instructions": ' + _INPUT
    if from_file:
        path = tmp_path / "questions.json"
        path.write_text(malformed, encoding="utf-8")
        args = ["--questions", str(path)]
    else:
        args = ["--question", malformed]

    assert cli.main(["decisions", *args]) == 2
    assert fake_client.requests == []
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err == "zeta decisions: could not parse questions as UTF-8 JSON\n"


def test_decisions_does_not_echo_a_stray_argument(capsys, fake_client):
    with pytest.raises(SystemExit) as caught:
        cli.main(["decisions", "--question", json.dumps(_QUESTIONS[0]), _INPUT])

    assert caught.value.code == 2
    assert fake_client.requests == []
    assert "unexpected arguments for decisions" in (err := capsys.readouterr().err)
    assert _INPUT.strip() not in err


@pytest.mark.parametrize(
    ("error", "status", "message"),
    [
        (ValueError(_INPUT), 2, "invalid input or questions"),
        (
            CodexHTTPError("Decisions request failed (HTTP 503).", response_body=_SECRET.encode()),
            1,
            "Decisions request failed (HTTP 503)",
        ),
        (
            decisions.DecisionsOAuthClosedError("The Decisions OAuth path is closed for this Codex account."),
            1,
            "OAuth path is closed",
        ),
    ],
)
def test_decisions_reports_safe_client_errors(error, status, message, monkeypatch, capsys, caplog, fake_client):
    monkeypatch.setattr(sys, "stdin", io.StringIO(_INPUT))
    fake_client.error = error

    assert cli.main(["decisions", "--question", json.dumps(_QUESTIONS[0])]) == status

    assert len(fake_client.requests) == 1
    out = capsys.readouterr()
    assert out.out == ""
    assert message in out.err
    assert _INPUT.strip() not in out.err + caplog.text
    assert _SECRET not in out.err + caplog.text


@pytest.mark.parametrize("input_path", ["-", "/dev/stdin"], ids=["stdin", "file"])
def test_decisions_rejects_oversized_stream_before_eof(input_path):
    program = """
from zeta import decisions
from zeta.cli.main import main

async def no_request(request):
    raise AssertionError('decide must not run for oversized input')

decisions.decide = no_request
raise SystemExit(main())
"""
    with subprocess.Popen(
        [sys.executable, "-c", program, "decisions", "--input", input_path,
         "--question", json.dumps(_QUESTIONS[0])],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as child:
        try:
            fd = child.stdin.fileno()
            os.set_blocking(fd, False)
            remaining = memoryview(b"x" * (_INPUT_LIMIT + 1))
            while remaining:
                assert select.select([], [fd], [], SPAWN_DEADLINE_SECONDS)[1], "child stopped reading input"
                remaining = remaining[os.write(fd, remaining):]
            # Keep the producer open: an oversized stream must be rejected without EOF.
            try:
                status = child.wait(timeout=hang_guard())
            except subprocess.TimeoutExpired:
                pytest.fail("oversized input did not fail until EOF")
            stdout, stderr = child.communicate()
        finally:
            if child.poll() is None:
                child.kill()

    assert status == 2, stderr
    assert stdout == b""
    assert stderr.decode() == _INVALID_REQUEST


def test_decisions_ctrl_c_during_stdin_wait():
    program = """
import sys
from zeta import decisions
from zeta.cli.main import main

async def no_request(request):
    raise AssertionError('decide must not run when stdin is interrupted')

decisions.decide = no_request
read = sys.stdin.read

def signal_ready_then_read(size=-1):
    print('reading stdin', flush=True)
    return read(size)

sys.stdin.read = signal_ready_then_read
raise SystemExit(main())
"""
    with subprocess.Popen(
        [sys.executable, "-c", program, "decisions", "--question", json.dumps(_QUESTIONS[0])],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as child:
        try:
            assert child.stdout is not None
            wait_readable(child.stdout, what="child reaching stdin read")
            assert child.stdout.readline() == "reading stdin\n"
            # CPython's _Py_read checks signals only after read(2) fails with EINTR: a SIGINT that lands
            # after the print but before read(2) starts stays pending until input arrives. Signal only
            # once the single-threaded child sleeps in read(2), the one blocking call after the print.
            deadline = time.monotonic() + 10
            while (state := subprocess.run(
                ["ps", "-o", "state=", "-p", str(child.pid)], capture_output=True, text=True, check=False,
            ).stdout.strip())[:1] not in ("S", "I"):
                if not state or time.monotonic() > deadline:
                    pytest.fail(f"child did not block in stdin read: {state!r}")
            child.send_signal(signal.SIGINT)
            # Keep stdin open and empty until the child exits, so EOF cannot unblock it.
            status = child.wait(timeout=hang_guard())
            stdout, stderr = child.communicate()
        finally:
            if child.poll() is None:
                child.kill()

    assert status == 130, stderr
    assert stdout == stderr == ""


def test_decisions_requires_explicit_invocation(monkeypatch, capsys, fake_client):
    # test-contract: seam exercise default CLI dispatch without opening a terminal.
    monkeypatch.setattr(cli, "_run_tui_command", lambda *args: 0)
    assert cli.main([]) == 0
    with pytest.raises(SystemExit) as caught:
        cli.main(["decisions", "--help"])
    assert caught.value.code == 0
    assert "one JSON question object" in capsys.readouterr().out
    assert fake_client.requests == []
