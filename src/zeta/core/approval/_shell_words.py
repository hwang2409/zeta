"""Split a Bash command into simple commands and find the `>` characters that are data.

Quote- and heredoc-aware: it reads argv words, write-redirect targets, the
commands inside substitutions, and the offset of every `>` that Bash reads as
text (inside quotes, a heredoc body, a comment, or `$((...))`), not as a
redirect. Input it cannot read reliably (unbalanced quotes, an unterminated
heredoc or substitution) and constructs it does not model (`case`, `[[`,
`((`, `select`, `coproc`, function definitions, a heredoc delimiter with an
expansion) raise `ValueError`, and the caller fails closed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping

type SimpleCommand = tuple[list[str], tuple[str, ...]]
type Lexed = tuple[list[SimpleCommand], frozenset[int]]

_BLANKS = " \t"
_SEPARATORS = ";&|\n()"
_WORD_END = _BLANKS + _SEPARATORS + "<>"
# Reserved words after which the next word is still a command name.
_COMMAND_PREFIXES = frozenset({"if", "then", "else", "elif", "do", "while", "until", "!", "{", "time"})
# Constructs whose own grammar (case patterns end in `)`, `[[ =~ ]]` regexes,
# `#` inside `((`, bodies defined now and run later) this reader does not model.
_UNMODELED = frozenset({"case", "[[", "select", "coproc", "function"})
# Inside `${...}` and `$((...))`, quotes, nesting, and substitutions run or hide text.
_UNSCANNED_PARAMETER = re.compile(r"[$`'\"\\{<>]")
_UNSCANNED_ARITHMETIC = re.compile(r"[$`'\"\\{]")
_LITERAL_SUBSTITUTION = re.compile(r"\$[({]|`")
_ANSI_C_ESCAPE = re.compile(
    r"\\(x[0-9A-Fa-f]{1,2}|u[0-9A-Fa-f]{1,4}|U[0-9A-Fa-f]{1,8}|[0-7]{1,3}|c.|.)", re.DOTALL
)
_ANSI_C_SIMPLE = {
    "a": "\a", "b": "\b", "e": "\x1b", "E": "\x1b", "f": "\f", "n": "\n", "r": "\r",
    "t": "\t", "v": "\v", "\\": "\\", "'": "'", '"': '"', "?": "?",
}


def _ansi_c_char(match: re.Match[str]) -> str:
    escape = match.group(1)
    if escape[0] in "xuU" and len(escape) > 1:
        return chr(int(escape[1:], 16))
    if escape[0] in "01234567":
        return chr(int(escape, 8))
    if escape[0] == "c" and len(escape) == 2:
        return chr(ord(escape[1].upper()) ^ 0x40)
    return _ANSI_C_SIMPLE.get(escape, "\\" + escape)


def simple_commands(
    command: str,
    variables: Mapping[str, str],
    reads_script: Callable[[list[str]], bool],
) -> Lexed:
    """Return `(argv, write targets)` per simple command, and the offsets of data `>`.

    `variables` are the only expanded names; other expansions stay literal.
    A heredoc body is data unless a command on its line `reads_script`
    (`bash <<E`, `cat <<E | sh`); then it is scanned as commands too.
    """
    if "\\\n" in command:
        # Bash joins `\<newline>` before it reads words and heredoc delimiters.
        raise ValueError("line continuation this reader does not model")
    commands: list[SimpleCommand] = []
    data: set[int] = set()
    _Lexer(command, 0, variables, reads_script, commands, data).commands_until(None)
    return commands, frozenset(data)


def _at_command(argv: list[str]) -> bool:
    return all(word in _COMMAND_PREFIXES for word in argv)


class _Lexer:
    def __init__(
        self,
        text: str,
        offset: int,
        variables: Mapping[str, str],
        reads_script: Callable[[list[str]], bool],
        commands: list[SimpleCommand],
        data: set[int],
    ) -> None:
        self.text = text
        self.offset = offset  # where `text` starts in the whole command
        self.pos = 0
        self.data = data
        self.variables = variables
        self.reads_script = reads_script
        self.commands = commands
        # (delimiter, strip leading tabs, body expands) in the order the line names them.
        self.heredocs: list[tuple[str, bool, bool]] = []

    def child(self, start: int, end: int) -> _Lexer:
        """Return a lexer for `text[start:end]` that shares this one's results."""
        return _Lexer(
            self.text[start:end], self.offset + start, self.variables, self.reads_script,
            self.commands, self.data,
        )

    def mark_data(self, start: int, end: int) -> None:
        """Record each `>` in `text[start:end]` as text Bash does not redirect with.

        Literal text that holds a substitution (`declare 'a[$(cmd)]'`) may run
        later, so its `>` stay redirects.
        """
        if not _LITERAL_SUBSTITUTION.search(self.text, start, end):
            self.data.update(
                self.offset + index for index in range(start, end) if self.text[index] == ">"
            )

    def peek(self, offset: int = 0) -> str:
        index = self.pos + offset
        return self.text[index] if index < len(self.text) else ""

    def commands_until(self, close: str | None) -> None:
        """Read commands up to `close` (`)` of a substitution) or the end of text."""
        if close is not None and self.heredocs:
            raise ValueError("substitution on a line with a queued heredoc")
        argv: list[str] = []
        targets: list[str] = []
        line_start = len(self.commands)
        depth = 0

        def end_command() -> None:
            nonlocal argv, targets
            if argv or targets:
                self.commands.append((argv, tuple(targets)))
            argv, targets = [], []

        while True:
            char = self.peek()
            if not char:
                if close is not None or self.heredocs or depth:
                    raise ValueError("unterminated substitution or heredoc")
                end_command()
                return
            if char in _BLANKS:
                self.pos += 1
            elif char == "\n":
                self.pos += 1
                end_command()
                self.read_heredoc_bodies(line_start)
                line_start = len(self.commands)
            elif char == "&" and self.peek(1) == ">":
                self.pos += 1  # `&>` and `&>>` write the same file as `>` and `>>`
                self.redirect(targets)
            elif char == "#":
                # Bash (the tool runs `eval` in `bash -c`) comments to the end of the line.
                end = self.text.find("\n", self.pos)
                end = len(self.text) if end < 0 else end
                self.mark_data(self.pos, end)
                self.pos = end
            elif char in ";&|":
                self.pos += 1
                end_command()
            elif char == "(":
                # `!(...)` with extglob is a pattern word, not `!` and a subshell.
                attached = self.pos > 0 and self.text[self.pos - 1] not in _BLANKS + _SEPARATORS
                if self.peek(1) == "(" or attached or not _at_command(argv):
                    raise ValueError("`((` or a function definition this reader does not model")
                self.pos += 1
                depth += 1
                end_command()
            elif char == ")":
                self.pos += 1
                end_command()
                if depth == 0 and close == ")":
                    return
                depth = max(depth - 1, 0)
            elif char in "<>":
                self.redirect(targets)
            else:
                start = self.pos
                word = self.word()
                raw = self.text[start:self.pos]
                if self.peek() in ("<", ">") and (raw.isdigit() or raw[:1] + raw[-1:] == "{}"):
                    continue  # `2>`, `{fd}>`: a descriptor, not an argument
                # Any position: `time -p case ...` still starts a `case`.
                if raw in _UNMODELED:
                    raise ValueError(f"`{raw}` this reader does not model")
                argv.append(word)

    def redirect(self, targets: list[str]) -> None:
        """Read one operator at `<` or `>` and its word; keep the files it writes."""
        text, pos = self.text, self.pos
        if text.startswith(("<(", ">("), pos):
            self.pos += 2
            self.commands_until(")")
            if self.peek() and self.peek() not in _WORD_END:
                raise ValueError("process substitution attached to word text")
            return
        if text.startswith("<<<", pos):
            self.pos += 3
            self.required_word()
            return
        if text.startswith("<<", pos):
            self.pos += 2
            strip = self.peek() == "-"
            self.pos += strip
            start = self.skip_blanks()
            delimiter = self.required_word()
            if any(char in self.text[start:self.pos] for char in "$`"):
                raise ValueError("Bash reads an expanding heredoc delimiter literally")
            quoted = any(quote in self.text[start:self.pos] for quote in "'\"\\")
            self.heredocs.append((delimiter, strip, not quoted))
            return
        for operator, writes, dup in (
            ("<>", True, False), ("<&", False, True), ("<", False, False),
            (">>", True, False), (">|", True, False), (">&", True, True), (">", True, False),
        ):
            if text.startswith(operator, pos):
                break
        self.pos += len(operator)
        word = self.required_word()
        # `>&2` and `>&-` duplicate or close a descriptor; `>&file` writes the file.
        if writes and not (dup and (word.rstrip("-").isdigit() or word == "-")):
            targets.append(word)

    def skip_blanks(self) -> int:
        while self.peek() and self.peek() in _BLANKS:
            self.pos += 1
        return self.pos

    def required_word(self) -> str:
        start = self.skip_blanks()
        word = self.word()
        if self.pos == start:
            raise ValueError("redirect without a word")
        return word

    def word(self) -> str:
        parts: list[str] = []
        while (char := self.peek()) and char not in _WORD_END:
            if char == "'":
                end = self.text.find("'", self.pos + 1)
                if end < 0:
                    raise ValueError("unterminated single quote")
                parts.append(self.text[self.pos + 1:end])
                self.mark_data(self.pos + 1, end)
                self.pos = end + 1
            elif char == '"':
                self.pos += 1
                parts.append(self.expanding('"'))
            elif char == "\\":
                parts.append(self.peek(1) if self.peek(1) != "\n" else "")
                self.pos += 2
            elif char == "$" and self.peek(1) == "'":
                parts.append(self.ansi_c())
            elif char == "$" and self.peek(1) == '"':
                self.pos += 2  # `$"..."` is a translated double-quoted string
                parts.append(self.expanding('"'))
            else:
                parts.append(self.expansion() if char in "$`" else char)
                self.pos += char not in "$`"
        return "".join(parts)

    def expanding(self, close: str | None) -> str:
        """Read double-quoted text (or an unquoted heredoc body) up to `close`."""
        parts: list[str] = []
        literal: list[int] = []  # offsets of `>` read as text
        while True:
            char = self.peek()
            if not char:
                if close is not None:
                    raise ValueError("unterminated double quote")
                break
            if char == close:
                self.pos += 1
                break
            if char == "\\":
                following = self.peek(1)
                parts.append(following if following in '$`"\\' else "\\" + following)
                self.pos += 2
            elif char in "$`":
                parts.append(self.expansion())
            else:
                parts.append(char)
                literal.append(self.pos)
                self.pos += 1
        text = "".join(parts)
        # `"a[\$(cmd)]"` reads as text holding a substitution that may run later.
        if not _LITERAL_SUBSTITUTION.search(text.replace("$()", "")):
            self.data.update(self.offset + index for index in literal if self.text[index] == ">")
        return text

    def ansi_c(self) -> str:
        """Read `$'...'` at the cursor and decode its escapes as Bash does."""
        end = self.pos + 2
        while end < len(self.text) and self.text[end] != "'":
            end += 2 if self.text[end] == "\\" else 1
        if end >= len(self.text):
            raise ValueError("unterminated $'...' string")
        body = self.text[self.pos + 2:end]
        self.mark_data(self.pos + 2, end)
        self.pos = end + 1
        return _ANSI_C_ESCAPE.sub(_ansi_c_char, body)

    def expansion(self) -> str:
        """Read one `$...` or backquote at the cursor; scan command substitutions.

        Text whose commands this reader cannot find for certain raises: a
        backslash inside backquotes (nested substitutions), and any quote,
        nesting, or substitution inside `${...}` or `$((...))`.
        """
        if self.peek() == "`":
            end = self.text.find("`", self.pos + 1)
            if end < 0 or "\\" in self.text[self.pos + 1:end]:
                raise ValueError("backquote this reader cannot scan")
            self.child(self.pos + 1, end).commands_until(None)
            self.pos = end + 1
            return "$()"
        self.pos += 1
        if self.text.startswith("((", self.pos):
            self.pos += 2
            start = self.pos
            self.arithmetic()
            self.mark_data(start, self.pos)
            return "0"
        if self.peek() == "(":
            self.pos += 1
            self.commands_until(")")
            return "$()"
        if self.peek() == "{":
            end = self.text.find("}", self.pos)
            if end < 0:
                raise ValueError("unterminated parameter expansion")
            name = self.text[self.pos + 1:end]
            if _UNSCANNED_PARAMETER.search(name):
                raise ValueError("parameter expansion this reader cannot scan")
            self.pos = end + 1
            return self.variables.get(name, "${" + name + "}")
        start = self.pos
        while self.peek() and (self.peek().isalnum() or self.peek() == "_"):
            self.pos += 1
        name = self.text[start:self.pos]
        return self.variables.get(name, "$" + name)

    def arithmetic(self) -> None:
        """Skip `$((...))` after its opening parentheses; only plain arithmetic reads."""
        depth = 0
        while char := self.peek():
            if _UNSCANNED_ARITHMETIC.match(char):
                raise ValueError("arithmetic this reader cannot scan")
            self.pos += 1
            if char == "(":
                depth += 1
            elif char == ")" and depth:
                depth -= 1
            elif char == ")":
                if self.peek() != ")":
                    raise ValueError("not an arithmetic expansion")
                self.pos += 1
                return
        raise ValueError("unterminated arithmetic expansion")

    def read_heredoc_bodies(self, line_start: int) -> None:
        """Skip the bodies queued on the line that just ended, in order."""
        heredocs, self.heredocs = self.heredocs, []
        script = any(self.reads_script(argv) for argv, _ in self.commands[line_start:])
        for delimiter, strip, expands in heredocs:
            start = self.pos
            while True:
                if self.pos >= len(self.text):
                    raise ValueError(f"heredoc {delimiter!r} is not terminated")
                end = self.text.find("\n", self.pos)
                end = len(self.text) if end < 0 else end
                line = self.text[self.pos:end]
                if (line.lstrip("\t") if strip else line) == delimiter:
                    body_end = self.pos
                    self.pos = min(end + 1, len(self.text))
                    break
                self.pos = end + 1
            if script:
                self.child(start, body_end).commands_until(None)
            elif expands:
                self.child(start, body_end).expanding(None)
            else:
                self.mark_data(start, body_end)
