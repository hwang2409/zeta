"""Tests for capping batch edit diff card generation at MAX_CARD_LINES."""

from __future__ import annotations

import io
import random
from typing import Any

from rich.console import Console

from zeta.protocol.types import StreamEvent, StreamEventType, ToolCall, ToolResult
from zeta.tui.cards import tool as tool_cards
from zeta.tui.cards.approval_card import render_approval_card
from zeta.tui.cards.base import Fold, strip_terminal_controls
from zeta.tui.cards.shared import MAX_CARD_COLUMNS, MAX_CARD_LINES
from zeta.tui.cards.tool import (
    bounded_unified_diff,
    cap_diff_lines,
    diff_preview,
    edit_argument_diff,
    render_diff,
    unnumbered_hunks,
    write_edit_tool_card,
)


def _main_edit_argument_diff(arguments: dict[str, Any]) -> tuple[list[str], str, int] | None:
    """Verbatim copy of main's edit_argument_diff before the cap optimization."""

    if isinstance(files := arguments.get("files"), list):
        lines: list[str] = []
        omitted = 0
        for file in files[:16]:
            if not isinstance(file, dict) or not isinstance(file.get("path"), str):
                continue
            diff = _main_edit_argument_diff({"edits": file.get("edits")})
            if diff is not None and diff[0]:
                path = strip_terminal_controls(file["path"])[:MAX_CARD_COLUMNS]
                lines.extend((f"--- {path}", f"+++ {path}", *diff[0]))
                omitted += diff[2]
        visible, hidden = cap_diff_lines(lines)
        return visible, f"{len(files)} files", omitted + hidden
    old = arguments.get("old_string")
    new = arguments.get("new_string")
    if isinstance(old, str) and isinstance(new, str):
        visible, omitted = bounded_unified_diff(old, new)
        return unnumbered_hunks(visible), "", omitted
    edits = arguments.get("edits")
    if isinstance(edits, list):
        lines: list[str] = []
        omitted = 0
        for index, edit in enumerate(edits, start=1):
            if not isinstance(edit, dict):
                continue
            old = edit.get("old_string")
            new = edit.get("new_string")
            if not isinstance(old, str) or not isinstance(new, str):
                continue
            snippet, skipped = bounded_unified_diff(old, new)
            if snippet:
                body = unnumbered_hunks(snippet)
                if body[:1] == ["@@"]:
                    body = body[1:]
                lines.extend((f"@@ replacement {index} @@", *body))
                omitted += skipped
        visible, hidden = cap_diff_lines(lines)
        return visible, f"{len(edits)} replacements", omitted + hidden
    return None


def _render_plain(renderable: Any) -> str:
    buf = io.StringIO()
    Console(file=buf, width=120, color_system=None).print(renderable)
    return buf.getvalue()


def _edit_event(arguments: dict[str, Any]) -> StreamEvent:
    return StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=ToolCall("c1", "edit", arguments),
        tool_result=ToolResult(
            "c1",
            "ok",
            structured_content={
                "path": arguments.get("path", "/x/a.py"),
                "bytes_before": 10,
                "bytes_after": 10,
                "sha256_after": "abc",
                "start_line": 10,
            },
        ),
    )


def _block(lines: int, tag: str = "") -> str:
    return "".join(f"    v_{i} = {i}  # pad{tag}\n" for i in range(lines))


def test_under_cap_cards_and_approval_parity_with_main(monkeypatch: Any) -> None:
    cases: list[dict[str, Any]] = [
        {"path": "/x/a.py", "old_string": "alpha = 1\n", "new_string": "alpha = 2\n"},
        {
            "path": "/x/a.py",
            "old_string": _block(40),
            "new_string": _block(40, "X"),
        },
        {
            "path": "/x/a.py",
            "edits": [
                {"old_string": "a = 1", "new_string": "a = 2"},
                {"old_string": "b = 1", "new_string": "b = 2"},
            ],
        },
        {
            "files": [
                {
                    "path": "/x/f0.py",
                    "edits": [{"old_string": "a = 1", "new_string": "a = 2"}],
                },
                {
                    "path": "/x/f1.py",
                    "edits": [{"old_string": "b = 1", "new_string": "b = 2"}],
                },
            ]
        },
        {
            "files": [
                {"path": f"/x/empty{i}.py", "edits": [{"old_string": "same", "new_string": "same"}]}
                for i in range(18)
            ]
            + [{"path": "/x/changed.py", "edits": [{"old_string": "x", "new_string": "y"}]}]
        },
    ]

    for args in cases:
        main_res = _main_edit_argument_diff(args)
        head_res = edit_argument_diff(args)
        assert main_res is not None and head_res is not None
        assert head_res == (*main_res, 0)

        head_card = write_edit_tool_card(_edit_event(args), False)
        head_approval = render_approval_card("edit", dict(args), execution_display=(None, None))

        # test-contract: seam substitute main's edit_argument_diff to assert byte-identical card rendering.
        monkeypatch.setattr(tool_cards, "edit_argument_diff", lambda a: (*_main_edit_argument_diff(a), 0))  # type: ignore[misc]
        monkeypatch.setattr(
            "zeta.tui.cards.approval_card.edit_argument_diff",
            lambda a: (*_main_edit_argument_diff(a), 0),  # type: ignore[misc]
        )
        main_card = write_edit_tool_card(_edit_event(args), False)
        main_approval = render_approval_card("edit", dict(args), execution_display=(None, None))
        monkeypatch.undo()

        if isinstance(head_card, Fold):
            assert isinstance(main_card, Fold)
            assert _render_plain(head_card.summary) == _render_plain(main_card.summary)
            assert _render_plain(head_card.full) == _render_plain(main_card.full)
        else:
            assert _render_plain(head_card) == _render_plain(main_card)
        assert _render_plain(head_approval) == _render_plain(main_approval)


def test_over_cap_batch_preserves_visible_rows_and_reports_exact_unrendered_edits() -> None:
    batch_args = {
        "files": [
            {
                "path": f"/x/f{j}.py",
                "edits": [
                    {"old_string": _block(40) + str(i), "new_string": _block(40, "X") + str(i)}
                    for i in range(50)
                ],
            }
            for j in range(16)
        ]
    }
    main_res = _main_edit_argument_diff(batch_args)
    head_res = edit_argument_diff(batch_args)
    assert main_res is not None and head_res is not None
    main_visible, main_note, _ = main_res
    head_visible, head_note, head_omitted, head_omitted_edits = head_res
    assert head_visible == main_visible
    assert head_note == main_note
    assert head_omitted == 19
    assert head_omitted_edits == 799

    card = write_edit_tool_card(_edit_event(batch_args), False)
    assert isinstance(card, Fold)
    full_text = _render_plain(card.full)
    short_text = _render_plain(card.summary)
    approval_text = _render_plain(
        render_approval_card("edit", dict(batch_args), execution_display=(None, None))
    )
    assert "… +19 diff lines and 799 more edits" in full_text
    assert "… +23 lines and 799 more edits" in short_text
    assert "… +23 lines and 799 more edits" in approval_text

    # Singular k == 1 uses "1 more edit" across expanded, folded, and approval views.
    singular_args = {
        "path": "/x/a.py",
        "edits": [
            {"old_string": _block(40), "new_string": _block(40, "X")},
            {"old_string": "tail = 1", "new_string": "tail = 2"},
        ],
    }
    singular_res = edit_argument_diff(singular_args)
    assert singular_res is not None
    assert singular_res[3] == 1
    singular_card = write_edit_tool_card(_edit_event(singular_args), False)
    assert isinstance(singular_card, Fold)
    assert "and 1 more edit" in _render_plain(singular_card.full)
    assert "and 1 more edits" not in _render_plain(singular_card.full)
    assert "and 1 more edit" in _render_plain(singular_card.summary)
    assert "and 1 more edit" in _render_plain(
        render_approval_card("edit", dict(singular_args), execution_display=(None, None))
    )

    # Exact cap fill (omitted == 0) with 1 un-diffed edit renders "… +1 more edit".
    exact_cap_args = {
        "path": "/x/a.py",
        "edits": [
            {"old_string": _block(7), "new_string": _block(7, "X")},
            {"old_string": "extra = 1", "new_string": "extra = 2"},
        ],
    }
    exact_res = edit_argument_diff(exact_cap_args)
    assert exact_res is not None
    lines, note, omitted, omitted_edits = exact_res
    assert len(lines) == MAX_CARD_LINES
    assert omitted == 0
    assert omitted_edits == 1
    assert "… +1 more edit" in render_diff(lines, note, omitted, omitted_edits).plain
    assert "and 1 more edit" in diff_preview(lines, note, omitted, omitted_edits)[0].plain


def test_randomized_corpus_parity_with_main() -> None:
    rng = random.Random(20261231)

    def rand_pair() -> tuple[str, str]:
        kind = rng.choice(["same", "del", "add", "rep", "multi", "empty"])
        n = rng.randint(1, 20)
        if kind == "same":
            s = "\n".join(f"l{i}" for i in range(n))
            return s, s
        if kind == "del":
            return "\n".join(f"l{i}" for i in range(n)), ""
        if kind == "add":
            return "", "\n".join(f"l{i}" for i in range(n))
        if kind == "rep":
            m = rng.randint(1, 20)
            return "\n".join(f"a{i}" for i in range(n)), "\n".join(f"b{i}" for i in range(m))
        if kind == "multi":
            old = [f"x{i}" for i in range(n)]
            new = list(old)
            for _ in range(rng.randint(1, 3)):
                idx = rng.randrange(n)
                new[idx] = f"y{idx}"
            return "\n".join(old), "\n".join(new)
        return "", ""

    for _ in range(500):
        mode = rng.choice(["single", "edits", "files"])
        if mode == "single":
            old, new = rand_pair()
            args: dict[str, Any] = {"old_string": old, "new_string": new}
        elif mode == "edits":
            args = {
                "edits": [
                    {"old_string": o, "new_string": n}
                    for o, n in (rand_pair() for _ in range(rng.randint(0, 12)))
                ]
            }
        else:
            args = {
                "files": [
                    {
                        "path": f"f{j}.py",
                        "edits": [
                            {"old_string": o, "new_string": n}
                            for o, n in (rand_pair() for _ in range(rng.randint(0, 6)))
                        ],
                    }
                    for j in range(rng.randint(0, 20))
                ]
            }
        main_res = _main_edit_argument_diff(args)
        head_res = edit_argument_diff(args)
        if main_res is None:
            assert head_res is None
            continue
        assert head_res is not None
        assert head_res[0] == main_res[0]
        assert head_res[1] == main_res[1]
        if head_res[3] == 0:
            assert head_res[2] == main_res[2]


def test_batch_diff_card_stops_diffing_at_shown_rows(monkeypatch: Any) -> None:
    calls = 0

    def counted_diff(old: str, new: str) -> tuple[list[str], int]:
        nonlocal calls
        calls += 1
        return bounded_unified_diff(old, new)

    # test-contract: seam count bounded_unified_diff calls to verify batch cards stop at MAX_CARD_LINES.
    monkeypatch.setattr(tool_cards, "bounded_unified_diff", counted_diff)

    large_batch = {
        "files": [
            {
                "path": f"/x/f{j}.py",
                "edits": [
                    {"old_string": _block(40) + str(i), "new_string": _block(40, "X") + str(i)}
                    for i in range(50)
                ],
            }
            for j in range(16)
        ]
    }
    write_edit_tool_card(_edit_event(large_batch), False)
    assert calls <= MAX_CARD_LINES
    assert calls == 1

    calls = 0
    render_approval_card("edit", dict(large_batch), execution_display=(None, None))
    assert calls <= MAX_CARD_LINES
    assert calls == 1

    calls = 0
    small_edits_batch = {
        "files": [
            {
                "path": f"/x/f{j}.py",
                "edits": [{"old_string": f"a{i} = 1", "new_string": f"a{i} = 2"} for i in range(10)],
            }
            for j in range(16)
        ]
    }
    write_edit_tool_card(_edit_event(small_edits_batch), False)
    assert calls <= MAX_CARD_LINES
