import io
import json
import select
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from zeta import decisions
from zeta.cli import main as cli
from zeta.codex import CodexHTTPError

_INPUT = "private input: café\n"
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
    fake = SimpleNamespace(requests=[], error=None, response=None)

    async def decide(request):
        fake.requests.append(request)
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


def test_decisions_ctrl_c_during_stdin_wait():
    program = """
import sys
from zeta import decisions
from zeta.cli.main import main

async def no_request(request):
    raise AssertionError('decide must not run when stdin is interrupted')

decisions.decide = no_request
read = sys.stdin.read

def signal_ready_then_read():
    print('reading stdin', flush=True)
    return read()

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
            assert select.select([child.stdout], [], [], 10)[0], "child did not reach stdin read"
            assert child.stdout.readline() == "reading stdin\n"
            child.send_signal(signal.SIGINT)
            # Keep stdin open and empty until the child exits, so EOF cannot unblock it.
            status = child.wait(timeout=10)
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
