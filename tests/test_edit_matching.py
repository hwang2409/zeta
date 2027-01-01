from __future__ import annotations

import random
from itertools import pairwise
from typing import TYPE_CHECKING, Self

import pytest

from zeta.tools.edit import _match_replacements, _near_current

if TYPE_CHECKING:
    from zeta.protocol.types import StructuredToolResult


def _reference_match(
    content: str,
    replacements: list[tuple[str, str]],
    raw_path: str,
    *,
    batch: bool,
) -> list[tuple[int, int, str, int]] | str:
    """The matcher before ZETA-108: a full overlapping count per old_string."""

    def count(old_string: str) -> int:
        total = 0
        start = 0
        while (match := content.find(old_string, start)) != -1:
            total += 1
            start = match + 1
        return total

    matches: list[tuple[int, int, str, int]] = []
    for index, (old_string, new_string) in enumerate(replacements):
        label = f"edits {index + 1}: " if batch else ""
        match_count = count(old_string)
        if match_count == 0:
            return f"{label}old_string not found in {raw_path}"
        if match_count > 1:
            return (
                f"{label}old_string found {match_count} times in "
                f"{raw_path}; must be unique"
            )
        start = content.find(old_string)
        matches.append((start, start + len(old_string), new_string, index))
    matches.sort(key=lambda match: match[0])
    for previous, current in pairwise(matches):
        if current[0] < previous[1]:
            return f"edits {previous[3] + 1} and {current[3] + 1} overlap in {raw_path}"
    return matches


def _assert_match_result(
    actual: list[tuple[int, int, str, int]] | StructuredToolResult,
    expected: list[tuple[int, int, str, int]] | str,
    content: str,
    *,
    case: object = None,
) -> None:
    if isinstance(expected, list):
        assert actual == expected, case
        return
    assert isinstance(actual, dict), case
    assert actual["isError"] is True, case
    structured = actual["structuredContent"]
    assert isinstance(structured, dict), case
    assert structured["error"]["message"] == expected, case
    blocks = actual["content"]
    assert blocks and blocks[0]["text"] == expected, case
    if expected.endswith("old_string not found in f"):
        assert "current_excerpt" in structured, case
        excerpt = structured["current_excerpt"]
        assert isinstance(excerpt["start_line"], int), case
        assert 1 <= excerpt["start_line"] <= content.count("\n") + 1, case
        assert isinstance(excerpt["text"], str), case
        assert len(excerpt["text"]) <= 800, case
        assert excerpt["text"] in content, case
        assert len(blocks) == 2, case
        assert blocks[1]["text"] == (
            f"current excerpt (from line {excerpt['start_line']}):\n{excerpt['text']}"
        ), case
    else:
        assert "current_excerpt" not in structured, case
        assert len(blocks) == 1, case


@pytest.mark.parametrize(
    ("content", "replacements", "batch", "expected"),
    [
        ("aaaa", [("aa", "b")], False, "old_string found 3 times in f; must be unique"),
        ("abc", [("", "x")], False, "old_string found 4 times in f; must be unique"),
        ("", [("", "x")], False, [(0, 0, "x", 0)]),
        ("abc", [("zz", "x")], False, "old_string not found in f"),
        ("abc", [("zz", "x")], True, "edits 1: old_string not found in f"),
        ("abcabc", [("a", "x"), ("abc", "y")], True, "edits 1: old_string found 2 times in f; must be unique"),
        ("abcd", [("cd", "x"), ("bc", "y")], True, "edits 2 and 1 overlap in f"),
        ("abcd", [("bc", "x"), ("bc", "y")], True, "edits 1 and 2 overlap in f"),
        ("abcd", [("cd", "x"), ("ab", "y")], True, [(0, 2, "y", 1), (2, 4, "x", 0)]),
        ("é😀e\u0301", [("😀", "x"), ("e\u0301", "y")], True, [(1, 2, "x", 0), (2, 4, "y", 1)]),
        ("é😀e\u0301", [("e", "x")], False, [(2, 3, "x", 0)]),
    ],
)
def test_match_replacements_semantics(
    content: str,
    replacements: list[tuple[str, str]],
    batch: bool,
    expected: list[tuple[int, int, str, int]] | str,
) -> None:
    _assert_match_result(_match_replacements(content, replacements, "f", batch=batch), expected, content)
    assert _reference_match(content, replacements, "f", batch=batch) == expected


def test_match_replacements_equals_old_implementation_on_random_corpus() -> None:
    rng = random.Random(108)
    for _ in range(3000):
        # the small alphabet reaches ambiguity, the large one unique and overlapping matches
        alphabet = rng.choice(["ab\né😀", "abcdefghijklmnopqrstuvwxyz é😀\n"])
        content = "".join(rng.choices(alphabet, k=rng.randrange(0, 200)))
        replacements = []
        for _ in range(rng.randrange(1, rng.choice([6, 51]))):
            if content and rng.random() < 0.7:
                start = rng.randrange(len(content))
                old_string = content[start : start + rng.randrange(1, 8)]
            else:
                old_string = "".join(rng.choices(alphabet, k=rng.randrange(0, 4)))
            replacements.append((old_string, rng.choice(["", "x", "😀"])))
        batch = len(replacements) > 1 or rng.random() < 0.5
        expected = _reference_match(content, replacements, "f", batch=batch)
        _assert_match_result(
            _match_replacements(content, replacements, "f", batch=batch),
            expected,
            content,
            case=(content, replacements),
        )


def _reference_near_current(content: str, old: str) -> dict[str, int | str]:
    """Verbatim copy of main's _near_current before prefix-skip and memoization."""
    anchors = [line.strip()[:120] for line in old.split("\n", 24)[:24] if line.strip()]
    position = -1
    for anchor in sorted(anchors, key=len, reverse=True):
        for key in (anchor, anchor[:24], anchor[:12]):
            if len(key) >= 4 and (position := content.find(key)) >= 0:
                break
        if position >= 0:
            break
    start = max(0, position - 240)
    if position > start:
        prefix = content[start:position].rsplit("\n", 6)
        if len(prefix) > 6:
            start += len(prefix[0]) + 1
    end = min(len(content), start + 800)
    line = content.count("\n", 0, start) + 1
    return {"start_line": line, "text": content[start:end]}


class _CountingStr(str):
    find_calls: int

    def __new__(cls, value: str) -> Self:
        obj = super().__new__(cls, value)
        obj.find_calls = 0
        return obj

    def find(self, sub: str, *args: object) -> int:
        self.find_calls += 1
        return super().find(sub, *args)


@pytest.mark.parametrize(
    ("content", "old"),
    [
        ("", "missing line\n"),
        ("alpha\nbeta\n", ""),
        ("alpha\nbeta\n", "   \n\t\n  \r\n"),
        ("alpha\nbeta\n", "a\nab\nabc\n"),
        ("line0\r\nshared_prefix_1234567890_end\r\n", "shared_prefix_1234567890_diff\r\n"),
        ("é😀e\u0301_prefix_alpha_beta_gamma\n", "é😀e\u0301_prefix_alpha_DIFF\n"),
        ("prefix_12345_only\n", "prefix_12345_miss_24_chars_long_anchor\n"),
        ("x" * 300 + "\n" + "a" * 150 + "\n", "a" * 150 + "\n" + "b" * 150 + "\n"),
    ],
)
def test_near_current_edge_cases_match_reference(content: str, old: str) -> None:
    assert _near_current(content, old) == _reference_near_current(content, old)


def test_near_current_matches_reference_on_random_corpus() -> None:
    rng = random.Random(625)
    prefixes = [
        "    value_",
        "    shared_prefix_123456_",
        "    é😀_kommentär_prefix_",
        "    zz_missing_prefix_00_",
        "def fn_",
        "",
    ]
    tokens = [
        "alpha",
        "beta",
        "gamma_long_identifier_name",
        "12345",
        "é😀e\u0301",
        "日本語_テスト",
        "x",
        "yy",
        "zzz",
    ]
    for case_index in range(2500):
        nl = rng.choice(["\n", "\r\n"])
        n_lines = rng.choice([0, 1, 5, 20, 40])
        base_lines: list[str] = []
        for i in range(n_lines):
            if rng.random() < 0.15:
                base_lines.append(rng.choice(["", "   ", "\t"]))
            elif base_lines and rng.random() < 0.25:
                base_lines.append(rng.choice(base_lines))
            else:
                line = (
                    rng.choice(prefixes)
                    + "_".join(rng.choices(tokens, k=rng.randint(1, 5)))
                    + f"_{i}"
                )
                if rng.random() < 0.1:
                    line += "_" + ("w" * 130)
                base_lines.append(line)
        content = nl.join(base_lines) + (nl if base_lines and rng.random() < 0.5 else "")

        old_nl = rng.choice(["\n", "\r\n"])
        k_old = rng.choice([0, 1, 3, 10, 24, 32])
        old_lines: list[str] = []
        for _ in range(k_old):
            mode = rng.randrange(6)
            if mode == 0:
                old_lines.append(rng.choice(["", "  ", "\t"]))
            elif mode == 1 and base_lines:
                old_lines.append(rng.choice(base_lines))
            elif mode == 2 and base_lines:
                # Preserve 12-char or 24-char prefix, mutate tail
                src = rng.choice(base_lines)
                cut = rng.choice([4, 12, 24])
                old_lines.append(src[:cut] + "_MUTATED_" + rng.choice(tokens))
            elif mode == 3 and old_lines:
                # Repeated line
                old_lines.append(rng.choice(old_lines))
            elif mode == 4:
                # Short anchor (< 4 or 4..12 chars)
                old_lines.append(" " * rng.randrange(3) + "".join(rng.choices("abé😀", k=rng.randint(1, 12))))
            else:
                # Missing line with shared or distinct prefix
                old_lines.append(
                    rng.choice(prefixes)
                    + "MISS_"
                    + "_".join(rng.choices(tokens, k=rng.randint(1, 4)))
                )
        old = old_nl.join(old_lines)
        actual = _near_current(content, old)
        expected = _reference_near_current(content, old)
        assert actual == expected, (case_index, content[:120], old[:120])


def test_near_current_miss_find_count_bounded() -> None:
    body = "".join(
        f"    value_{i} = compute(alpha={i}, beta='string literal {i}')  # comment\n"
        for i in range(1500)
    )
    shared_miss = "".join(
        f"    zz_missing_line_number_{i} = nothing_here({i}, 'qqqq')\n"
        for i in range(30)
    )
    distinct_miss = "".join(
        f"    q{i:02d}{'abcdefghijklmnop'[i % 16]}_missing = nothing_here({i})\n"
        for i in range(30)
    )

    shared_content = _CountingStr(body)
    shared_result = _near_current(shared_content, shared_miss)
    assert shared_result == _reference_near_current(body, shared_miss)
    assert shared_content.find_calls <= 1

    distinct_content = _CountingStr(body)
    distinct_result = _near_current(distinct_content, distinct_miss)
    assert distinct_result == _reference_near_current(body, distinct_miss)
    assert distinct_content.find_calls <= 24
