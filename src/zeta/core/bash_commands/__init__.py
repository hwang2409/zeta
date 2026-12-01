"""Bash command parsing and approval subjects."""

import re
import shlex

# Bound the synchronous shlex work before scanning or tokenizing.
_BASH_PARSE_LIMIT = 8192  # characters
# Slice 1a's shell syntax check, including ASCII controls other than tab.
_BASH_SCOPED_ALLOW_BLOCKERS = re.compile(r"[;&|`$<>()\\\x00-\x08\x0a-\x1f\x7f]")
_BASH_COMMAND_SEPARATORS = re.compile(r"[;&|\n`()]+")
_BASH_PUNCTUATION = ";&|<>()\n"
_BASH_SEPARATORS = {";", "&&", "||", "|", "\n"}
_BASH_UNSUPPORTED_CHARS = re.compile(r"[\\$`#\x00-\x08\x0b-\x1f\x7f]")
_BASH_DYNAMIC_EXECUTABLE = re.compile(r"[?*\[~{}]|^[a-zA-Z_][a-zA-Z0-9_]*\+?=")
# Bash 5.2 `compgen -b` and `compgen -k`.
_BASH_BUILTINS_AND_KEYWORDS = frozenset({
    ".", ":", "[", "alias", "bg", "bind", "break", "builtin", "caller", "cd", "command",
    "compgen", "complete", "compopt", "continue", "declare", "dirs", "disown", "echo",
    "enable", "eval", "exec", "exit", "export", "false", "fc", "fg", "getopts", "hash",
    "help", "history", "jobs", "kill", "let", "local", "logout", "mapfile", "popd", "printf",
    "pushd", "pwd", "read", "readarray", "readonly", "return", "set", "shift", "shopt",
    "source", "suspend", "test", "times", "trap", "true", "type", "typeset", "ulimit", "umask",
    "unalias", "unset", "wait",
    "if", "then", "else", "elif", "fi", "case", "esac", "for", "select", "while", "until",
    "do", "done", "in", "function", "time", "{", "}", "!", "[[", "]]", "coproc",
})
_BASH_PURE_BUILTINS = frozenset({":", "true", "false", "echo", "pwd"})
_BASH_EXTERNAL_WRAPPERS = {"sudo", "env", "nohup", "xargs", "find"}
_SHELL_NAMES = {
    "ash", "bash", "busybox", "csh", "dash", "fish", "ksh", "ksh93", "mksh", "nu",
    "powershell", "pwsh", "rbash", "rksh", "sh", "tcsh", "yash", "zsh",
}


def _bash_quotes_supported(command: str) -> bool:
    if _BASH_UNSUPPORTED_CHARS.search(command):
        return False
    quote = ""
    for char in command:
        if quote:
            if char in _BASH_PUNCTUATION:
                return False  # shlex cannot distinguish a quoted operator after lexing
            if char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
    return not quote


def _bash_argv_supports_allow(argv: list[str]) -> bool:
    executable = argv[0]
    if _BASH_DYNAMIC_EXECUTABLE.search(executable):
        return False
    name = executable.rsplit("/", 1)[-1]
    if name in _BASH_EXTERNAL_WRAPPERS or (
        name in _BASH_BUILTINS_AND_KEYWORDS and name not in _BASH_PURE_BUILTINS
    ):
        return False
    return name not in _SHELL_NAMES or not any(
        arg.startswith("--command=") or arg == "--command"
        or (arg.startswith("-") and not arg.startswith("--") and "c" in arg)
        for arg in argv[1:]
    )


def _parse_bash_commands(command: str) -> list[list[str]] | None:
    # shortcut: accept a small shell subset; use a Bash AST if richer syntax needs scoped allows.
    if len(command) > _BASH_PARSE_LIMIT or not _bash_quotes_supported(command):
        return None
    lexer = shlex.shlex(command.strip(" \t\n"), posix=True, punctuation_chars=_BASH_PUNCTUATION)
    lexer.whitespace = " \t"
    lexer.whitespace_split = True
    lexer.commenters = ""
    commands: list[list[str]] = []
    argv: list[str] = []
    try:
        for token in lexer:
            if token and token[0] in _BASH_PUNCTUATION:
                if token not in _BASH_SEPARATORS or not argv or not argv[0]:
                    return None
                commands.append(argv)
                argv = []
            else:
                argv.append(token)
    except ValueError:
        return None
    if not argv or not argv[0]:
        return None
    commands.append(argv)
    return commands


def _bash_subjects(command: str, *, restrictive: bool) -> tuple[set[str], list[str]]:
    """Return veto subjects and the subset eligible for scoped allow coverage."""
    vetoes: set[str] = set()
    if restrictive:
        vetoes.add(command)
        # Keep the 1a quote-blind vetoes, including on unsupported shell syntax.
        for part in _BASH_COMMAND_SEPARATORS.split(command):
            segment = part.strip(" \t")
            if not segment:
                continue
            vetoes.add(segment)
            argv0 = re.split(r"[ \t]", segment, maxsplit=1)[0]
            _, slash, name = argv0.rpartition("/")
            if slash and name:
                vetoes.add(name + segment[len(argv0):])
    if len(command) > _BASH_PARSE_LIMIT:
        return vetoes, []

    trimmed = command.strip(" \t\n")
    shell_syntax = bool(_BASH_SCOPED_ALLOW_BLOCKERS.search(trimmed))
    argvs = _parse_bash_commands(command) if shell_syntax or restrictive else None
    parsed: list[str] = []
    for argv in argvs or ():
        _, slash, name = argv[0].rpartition("/")
        spellings = (argv, [name, *argv[1:]]) if restrictive and slash else (argv,)
        for i, words in enumerate(spellings):
            subject = " ".join(
                word if word and not re.search(r"[\s'\"\\]", word) else shlex.quote(word)
                for word in words
            )
            if i == 0:
                parsed.append(subject)
            if restrictive:
                vetoes.update((subject, shlex.join(words)))

    allows = [trimmed] if trimmed and not shell_syntax else []
    if shell_syntax and argvs and all(_bash_argv_supports_allow(argv) for argv in argvs):
        allows = parsed
    if restrictive:
        vetoes.update(allows)
    return vetoes, allows
