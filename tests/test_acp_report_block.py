"""The closing zeta-report block an external child ends its run with."""

from __future__ import annotations

import pytest

from zeta.acp._child import final_report


def _block(*lines: str, before: str = "work done\n\n", after: str = "\n") -> str:
    return before + "\n".join(("```zeta-report", *lines, "```")) + after


def test_full_block_is_the_finish_report():
    text = _block("status: blocked", "head_sha: abc1234", "verdict: inconclusive", "summary: first line", "second line", after="\n  \n")
    assert final_report(text) == {
        "status": "blocked", "summary": "first line\nsecond line", "head_sha": "abc1234", "verdict": "inconclusive",
    }


def test_crlf_block_has_no_carriage_returns():
    text = _block("status: done", "summary: first", "second", after="\n").replace("\n", "\r\n")
    assert final_report(text) == {"status": "done", "summary": "first\nsecond"}


def test_minimal_block_alone_is_a_report():
    assert final_report(_block("status: done", "summary: ok", before="")) == {"status": "done", "summary": "ok"}


@pytest.mark.parametrize("text", [
    "plain reply",
    _block("status: done", "summary: ok", after="\ntrailing prose\n"),
    _block("status: done", "summary: ok") + "\n```python\nprint()\n```\n",
    "```zeta-report\nstatus: done\nsummary: ok\n",
    "```report\nstatus: done\nsummary: ok\n```",
])
def test_reply_without_a_closing_report_block_is_plain_text(text):
    assert final_report(text) is None


@pytest.mark.parametrize(("lines", "reason"), [
    (("status: finished", "summary: ok"), "status must be done, blocked, or failed"),
    (("summary: ok",), "status must be done, blocked, or failed"),
    (("status: done",), "summary must be a nonempty string"),
    (("status: done", "summary:   "), "summary must be a nonempty string"),
    (("status: done", "head_sha: ABC1234", "summary: ok"), "head_sha must be 7 to 64 lowercase hexadecimal characters"),
    (("status: done", "head_sha: abc12", "summary: ok"), "head_sha must be 7 to 64 lowercase hexadecimal characters"),
    (("status: done", "verdict: maybe", "summary: ok"), "verdict must be pass, fail, or inconclusive"),
    (("status: done", "owner: me", "summary: ok"), "unknown key 'owner'"),
    (("status: done", "status: failed", "summary: ok"), "duplicate key 'status'"),
    (("status: done", "free text", "summary: ok"), "each line before summary must be key: value"),
])
def test_malformed_block_names_why(lines, reason):
    assert final_report(_block(*lines)) == reason


@pytest.mark.parametrize("length", [8_000, 8_001])
def test_report_summary_keeps_the_8000_character_bound(length):
    raw = "é" * length
    report = final_report(_block("status: done", f"summary: {raw}"))
    assert isinstance(report, dict), report
    if length == 8_000:
        assert report["summary"] == raw
    else:
        summary = report["summary"]
        assert len(summary) == 8_000
        assert summary.startswith("[summary truncated]\n\n")
        assert raw.startswith(summary.split("\n\n", 1)[1])
