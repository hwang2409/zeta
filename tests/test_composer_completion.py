from __future__ import annotations

import random
import re
from pathlib import Path
from types import SimpleNamespace

from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document

from zeta.core.commands import path_completion
from zeta.skills import invocation
from zeta.tui.composer import ComposerCompleter, PathCompleter


def _complete(completer, text: str):
    return list(
        completer.get_completions(
            Document(text, len(text)), CompleteEvent(completion_requested=True)
        )
    )


def test_path_completion_supports_relative_parent_and_home_prefixes(
    tmp_path: Path, monkeypatch
) -> None:
    cwd = tmp_path / "project"
    cwd.mkdir()
    (cwd / "src").mkdir()
    (cwd / "src" / "main.py").touch()
    (tmp_path / "sibling.txt").touch()
    home = tmp_path / "home"
    home.mkdir()
    (home / "notes.txt").touch()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    completer = PathCompleter(cwd)

    relative = _complete(completer, "@src/ma")
    parent = _complete(completer, "@../sib")
    home_matches = _complete(completer, "@~/not")
    absolute = _complete(completer, f"@{cwd / 'src' / 'ma'}")

    assert [item.text for item in relative] == ["src/main.py"]
    assert [item.text for item in parent] == ["../sibling.txt"]
    assert [item.text for item in home_matches] == ["~/notes.txt"]
    assert [item.text for item in absolute] == [str(cwd / "src" / "main.py")]


def test_directory_completion_adds_slash_and_drills_down(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").touch()
    completer = PathCompleter(tmp_path)

    directory = _complete(completer, "@do")
    nested = _complete(completer, "@docs/gu")

    assert [item.text for item in directory] == ["docs/"]
    assert [item.text for item in nested] == ["docs/guide.md"]


def test_spaced_paths_complete_in_quoted_form(tmp_path: Path) -> None:
    (tmp_path / "a b.txt").touch()
    completer = PathCompleter(tmp_path)

    unquoted = _complete(completer, "@a")
    quoted = _complete(completer, '@"a b')

    assert [item.text for item in unquoted] == ['"a b.txt"']
    assert [item.text for item in quoted] == ['a b.txt"']


def test_hidden_entries_require_a_dot_prefix(tmp_path: Path) -> None:
    (tmp_path / ".env").touch()
    (tmp_path / "visible").touch()
    completer = PathCompleter(tmp_path)

    assert [item.text for item in _complete(completer, "@e")] == []
    assert [item.text for item in _complete(completer, "@.")] == [".env"]


def test_path_completion_caps_matches_and_sorts_directories_first(
    tmp_path: Path,
) -> None:
    for index in range(60):
        (tmp_path / f"match-{index:02}.txt").touch()
    (tmp_path / "match-directory").mkdir()
    completer = PathCompleter(tmp_path)

    matches = _complete(completer, "@match-")

    assert len(matches) == 50
    assert matches[0].text == "match-directory/"
    assert [item.text for item in matches[1:]] == [
        f"match-{index:02}.txt" for index in range(49)
    ]


def test_bare_unknown_mention_stays_text(tmp_path: Path) -> None:
    assert _complete(PathCompleter(tmp_path), "@word") == []


def test_composer_completer_routes_slash_and_at_tokens(tmp_path: Path) -> None:
    (tmp_path / "file.txt").touch()
    registry = SimpleNamespace(
        completion_entries=(("status", "show status", ""),)
    )
    completer = ComposerCompleter(registry, tmp_path)

    slash = _complete(completer, "/sta")
    path = _complete(completer, "say @fi")

    assert [item.text for item in slash] == ["status"]
    assert [item.text for item in path] == ["file.txt"]


class _RecordingRegex:
    def __init__(self, pattern: re.Pattern[str]) -> None:
        self._pattern = pattern
        self.calls: list[tuple[int, int]] = []

    def search(self, string: str, pos: int = 0, *args, **kwargs):
        self.calls.append((len(string), pos))
        return self._pattern.search(string, pos, *args, **kwargs)


def test_composer_completer_bounds_regex_search_to_cursor_line(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "file.txt").touch()
    registry = SimpleNamespace(
        completion_entries=(),
        skill_entries=(
            SimpleNamespace(name="review", description="review code", source="project"),
        ),
    )
    completer = ComposerCompleter(registry, tmp_path)
    path_spy = _RecordingRegex(path_completion._PATH_TOKEN_RE)
    dollar_spy = _RecordingRegex(invocation._COMPLETION_TOKEN_RE)
    # test-contract: complexity bounded per-key scan of the cursor line; no public interface exposes the scan start
    monkeypatch.setattr(path_completion, "_PATH_TOKEN_RE", path_spy)
    # test-contract: complexity bounded per-key scan of the cursor line; no public interface exposes the scan start
    monkeypatch.setattr(invocation, "_COMPLETION_TOKEN_RE", dollar_spy)

    prefix = ("x" * 80 + "\n") * 500
    cases = [
        (prefix + "see @fi", len(prefix), ["file.txt"]),
        (prefix + "use $re", len(prefix), ["review "]),
        (prefix + "see @fi\n", len(prefix), ["file.txt"]),
        (prefix + "plain text", len(prefix), []),
    ]

    for draft, expected_start, expected_texts in cases:
        path_spy.calls.clear()
        dollar_spy.calls.clear()
        completions = _complete(completer, draft)
        assert [item.text for item in completions] == expected_texts
        assert path_spy.calls == [(len(draft), expected_start)]
        assert dollar_spy.calls == [(len(draft), expected_start)]
        scanned_path = path_spy.calls[0][0] - path_spy.calls[0][1]
        scanned_dollar = dollar_spy.calls[0][0] - dollar_spy.calls[0][1]
        assert scanned_path == len(draft) - expected_start
        assert scanned_dollar == len(draft) - expected_start


def _match_signature(
    match: re.Match[str] | None,
) -> tuple[tuple[int, int], tuple[str | None, ...], dict[str, str | None]] | None:
    if match is None:
        return None
    return (match.span(), match.groups(), match.groupdict())


def test_cursor_line_regex_search_matches_full_search_differentially() -> None:
    edge_cases = [
        "",
        "\n",
        "\n\n",
        "@",
        "$",
        "@\n",
        "$\n",
        "@\n\n",
        "$\n\n",
        "foo\n@bar",
        "foo\n@bar\n",
        "foo\n$bar",
        "foo\n$bar\n",
        "foo @bar\n",
        "foo $bar\n",
        'foo\n@"a b',
        'foo\n@"a b\n',
        'foo\n@"a b"\n',
        "x@bar",
        "x$bar",
        "\t@bar\n",
        "\t$bar\n",
        "\r\n@bar\n",
        "\r\n$bar\n",
    ]
    rng = random.Random(10_625)
    pieces = [
        "a",
        "Z",
        "0",
        "_",
        "-",
        " ",
        "\t",
        "\r",
        "\n",
        "@",
        "$",
        '"',
        "`",
        "x/",
        "é",
        "@a",
        "$a",
        '@"a ',
    ]
    generated = [
        "".join(rng.choices(pieces, k=rng.randint(0, 30)))
        for _ in range(25_000)
    ]

    for sample in edge_cases + generated:
        assert _match_signature(
            path_completion._search_path_token(sample)
        ) == _match_signature(path_completion._PATH_TOKEN_RE.search(sample)), repr(sample)
        assert _match_signature(
            invocation._search_completion_token(sample)
        ) == _match_signature(invocation._COMPLETION_TOKEN_RE.search(sample)), repr(sample)
