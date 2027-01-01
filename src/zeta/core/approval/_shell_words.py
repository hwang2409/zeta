"""Split a Bash command into simple commands and the files its redirects write.

Quote- and heredoc-aware, so a `>` inside quotes or a heredoc body is data. It
reads only what the sessions guard needs: argv words, write-redirect targets,
and the commands inside substitutions. Input it cannot read reliably
(unbalanced quotes, an unterminated heredoc or substitution) raises
`ValueError`, and the caller fails closed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

type SimpleCommand = tuple[list[str], tuple[str, ...]]

_BLANKS = " \t"
_SEPARATORS = ";&|\n()"
_WORD_END = _BLANKS + _SEPARATORS + "<>"


def simple_commands(
    command: str,
    variables: Mapping[str, str],
    reads_script: Callable[[list[str]], bool],
) -> list[SimpleCommand]:
    """Return `(argv, write targets)` per simple command, substitutions included.

    `variables` are the only expanded names; other expansions stay literal.
    A heredoc body is data unless a command on its line `reads_script`
    (`bash <<E`, `cat <<E | sh`); then it is scanned as commands too.
    """
    commands: list[SimpleCommand] = []
    _Lexer(command, variables, reads_script, commands).commands_until(None)
    return commands


class _Lexer:
    def __init__(
        self,
        text: str,
        variables: Mapping[str, str],
        reads_script: Callable[[list[str]], bool],
        commands: list[SimpleCommand],
    ) -> None:
        self.text = text
        self.pos = 0
        self.variables = variables
        self.reads_script = reads_script
        self.commands = commands
        # (delimiter, strip leading tabs, body expands) in the order the line names them.
        self.heredocs: list[tuple[str, bool, bool]] = []

    def child(self, text: str) -> _Lexer:
        return _Lexer(text, self.variables, self.reads_script, self.commands)

    def peek(self, offset: int = 0) -> str:
        index = self.pos + offset
        return self.text[index] if index < len(self.text) else ""

    def commands_until(self, close: str | None) -> None:
        """Read commands up to `close` (`)` of a substitution) or the end of text."""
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
                if close is not None or self.heredocs:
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
                self.pos = len(self.text) if end < 0 else end
            elif char in ";&|":
                self.pos += 1
                end_command()
            elif char == "(":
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
                argv.append(word)

    def redirect(self, targets: list[str]) -> None:
        """Read one operator at `<` or `>` and its word; keep the files it writes."""
        text, pos = self.text, self.pos
        if text.startswith(("<(", ">("), pos):
            self.pos += 2
            self.commands_until(")")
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
                self.pos = end + 1
            elif char == '"':
                self.pos += 1
                parts.append(self.expanding('"'))
            elif char == "\\":
                parts.append(self.peek(1) if self.peek(1) != "\n" else "")
                self.pos += 2
            else:
                parts.append(self.expansion() if char in "$`" else char)
                self.pos += char not in "$`"
        return "".join(parts)

    def expanding(self, close: str | None) -> str:
        """Read double-quoted text (or an unquoted heredoc body) up to `close`."""
        parts: list[str] = []
        while True:
            char = self.peek()
            if not char:
                if close is not None:
                    raise ValueError("unterminated double quote")
                return "".join(parts)
            if char == close:
                self.pos += 1
                return "".join(parts)
            if char == "\\":
                following = self.peek(1)
                parts.append(following if following in '$`"\\' else "\\" + following)
                self.pos += 2
            elif char in "$`":
                parts.append(self.expansion())
            else:
                parts.append(char)
                self.pos += 1

    def expansion(self) -> str:
        """Read one `$...` or backquote at the cursor; scan command substitutions."""
        if self.peek() == "`":
            end = self.pos + 1
            while end < len(self.text) and self.text[end] != "`":
                end += 2 if self.text[end] == "\\" else 1
            if end >= len(self.text):
                raise ValueError("unterminated backquote")
            self.child(self.text[self.pos + 1:end]).commands_until(None)
            self.pos = end + 1
            return "$()"
        self.pos += 1
        if self.peek() == "(":
            self.pos += 1
            self.commands_until(")")
            return "$()"
        if self.peek() == "{":
            end = self.text.find("}", self.pos)
            if end < 0:
                raise ValueError("unterminated parameter expansion")
            name = self.text[self.pos + 1:end]
            self.pos = end + 1
            return self.variables.get(name, "${" + name + "}")
        start = self.pos
        while self.peek() and (self.peek().isalnum() or self.peek() == "_"):
            self.pos += 1
        name = self.text[start:self.pos]
        return self.variables.get(name, "$" + name)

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
                    body = self.text[start:self.pos]
                    self.pos = min(end + 1, len(self.text))
                    break
                self.pos = end + 1
            if script:
                self.child(body).commands_until(None)
            elif expands:
                self.child(body).expanding(None)
