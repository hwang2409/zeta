"""Load and render user-defined prompt and execution commands."""

from __future__ import annotations

import math
import re
import shlex
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from ...model_input import ModelInputEnvelope
from ...protocol.types import MessageOrigin

COMMAND_FILE_SIZE_LIMIT = 64 * 1024
INLINE_SHELL_RE = re.compile(r"!`([^`\n]+)`")

@dataclass(frozen=True, slots=True)
class InlineShellResult:
    """Result of preprocessing inline shell spans."""

    outputs: tuple[str, ...]
    canceled: bool = False


InlineShellRunner = Callable[
    [tuple[str, ...]], Awaitable[tuple[str, ...] | InlineShellResult]
]


ARGUMENT_RE = re.compile(r"\$(ARGUMENTS|[1-9])(?!\d)")


def _substitute(text: str, arguments: str) -> str:
    values = arguments.split()

    def replace(match: re.Match[str]) -> str:
        token = match.group(1)
        if token == "ARGUMENTS":
            value = arguments
        else:
            index = int(token)
            value = values[index - 1] if index <= len(values) else ""
        return value

    return ARGUMENT_RE.sub(replace, text)


@dataclass(frozen=True, slots=True)
class CustomCommand:
    """One prompt or exec command loaded from a markdown file."""

    name: str
    description: str
    body: str
    path: Path
    source: str
    kind: str = "prompt"
    timeout: float = 300.0
    background: bool = False

    def render(self, arguments: str) -> str:
        """Substitute the raw argument tail and positional arguments."""

        return _substitute(self.body, arguments)

    def inline_shell_commands(self, arguments: str) -> tuple[str, ...]:
        """Return the body's inline shell spans; arguments stay outside the script."""

        return tuple(
            replace(self, body=span).render_exec(arguments)
            if ARGUMENT_RE.search(span)
            else span
            for span in INLINE_SHELL_RE.findall(self.body)
        )

    def render_with_inline_shell(
        self, arguments: str, outputs: tuple[str, ...]
    ) -> str:
        """Substitute arguments around the body's spans and splice in outputs."""

        # Split before substitution so argument text never forms a span.
        parts = INLINE_SHELL_RE.split(self.body)
        if len(outputs) != len(parts) // 2:
            raise ValueError("inline shell resolver returned the wrong result count")
        rendered = [_substitute(part, arguments) for part in parts[::2]]
        return "".join(
            text + output for text, output in zip(rendered, (*outputs, ""), strict=True)
        )

    def render_exec(self, arguments: str) -> str:
        """Build a shell invocation with arguments kept outside the script."""

        argv = arguments.split()
        return " ".join(
            (
                f"ARGUMENTS={shlex.quote(arguments)}",
                "sh -c",
                shlex.quote(self.body),
                "zeta-macro",
                *(shlex.quote(value) for value in argv),
            )
        )


@dataclass(frozen=True, slots=True)
class CommandLoadResult:
    """Commands and non-fatal notices found during one load."""

    commands: tuple[CustomCommand, ...]
    notices: tuple[str, ...]


def render_custom_input(
    value: str, commands: Mapping[str, CustomCommand]
) -> ModelInputEnvelope:
    """Resolve typed text without losing its display text or authorship."""

    if value.startswith("//"):
        return ModelInputEnvelope(value[1:], value, MessageOrigin.USER)
    invocation = _prompt_invocation(value, commands)
    if invocation is None:
        return ModelInputEnvelope(value, value, MessageOrigin.USER)
    command, arguments = invocation
    return ModelInputEnvelope(
        command.render(arguments), value, MessageOrigin.SLASH_EXPANSION
    )


def _prompt_invocation(
    value: str, commands: Mapping[str, CustomCommand]
) -> tuple[CustomCommand, str] | None:
    """Return the prompt command named on the first line and its full tail."""

    first_line = value.split("\n", 1)[0]
    if not first_line.startswith("/") or first_line.startswith("//"):
        return None
    parts = first_line[1:].split(maxsplit=1)
    command = commands.get(parts[0]) if parts else None
    if command is None or command.kind != "prompt":
        return None
    tail = value[1:].split(maxsplit=1)
    return command, tail[1] if len(tail) == 2 else ""


def needs_inline_shell_resolution(
    value: str, commands: Mapping[str, CustomCommand]
) -> bool:
    """Return whether model resolution can wait for shell approval."""

    invocation = _prompt_invocation(value, commands)
    return invocation is not None and bool(INLINE_SHELL_RE.search(invocation[0].body))


async def resolve_custom_input(
    value: str,
    commands: Mapping[str, CustomCommand],
    inline_shell: InlineShellRunner,
) -> ModelInputEnvelope | None:
    """Expand a prompt command and resolve its inline shell spans."""

    envelope = render_custom_input(value, commands)
    invocation = _prompt_invocation(value, commands)
    if invocation is None:
        return envelope
    command, arguments = invocation
    spans = command.inline_shell_commands(arguments)
    if not spans:
        return envelope
    resolution = await inline_shell(spans)
    if isinstance(resolution, InlineShellResult):
        if resolution.canceled:
            return None
        replacements = resolution.outputs
    else:
        replacements = resolution
    return replace(
        envelope, text=command.render_with_inline_shell(arguments, replacements)
    )


def load_custom_commands(
    *,
    home: str | Path | None,
    project_dir: str | Path | None,
    watch: Callable[[Path], None] | None = None,
) -> CommandLoadResult:
    """Load project commands over home commands without touching other homes."""

    commands: list[CustomCommand] = []
    notices: list[str] = []
    directories: list[tuple[str, Path]] = []
    if home is not None:
        directories.append(("home", Path(home).resolve() / "commands"))
    if project_dir is not None:
        directories.append(("project", Path(project_dir).resolve() / ".zeta" / "commands"))
    for source, directory in directories:
        if watch is not None:
            watch(directory)
        for path in _markdown_files(directory, notices):
            if watch is not None:
                watch(path)
            command, notice = _read_command(path, source)
            if notice is not None:
                notices.append(notice)
            if command is not None:
                commands.append(command)
    return CommandLoadResult(tuple(commands), tuple(notices))


def _markdown_files(directory: Path, notices: list[str]) -> list[Path]:
    try:
        if not directory.is_dir():
            return []
        return sorted(directory.glob("*.md"))
    except OSError as exc:
        notices.append(f"could not scan custom command directory {directory}: {exc}")
        return []


def _read_command(path: Path, source: str) -> tuple[CustomCommand | None, str | None]:
    try:
        if path.stat().st_size > COMMAND_FILE_SIZE_LIMIT:
            raise ValueError(f"file exceeds {COMMAND_FILE_SIZE_LIMIT} byte limit")
        text = path.read_text(encoding="utf-8")
        metadata, body = _split_document(text, path)
        name = path.stem
        if not name or any(character.isspace() for character in name):
            raise ValueError("filename stem must be one nonempty word")
        description = metadata.get("description", "")
        if type(description) is not str:
            raise ValueError("description must be a string")
        kind = metadata.get("kind", "prompt")
        if type(kind) is not str or kind not in {"prompt", "exec"}:
            raise ValueError(f"unknown command kind: {kind!r}")
        timeout_value = 300.0
        background = False
        if kind == "exec":
            timeout = metadata.get("timeout", 300.0)
            try:
                timeout_value = float(timeout)
            except (TypeError, ValueError, OverflowError):
                timeout_value = 0.0
            if (
                isinstance(timeout, bool)
                or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout_value)
                or timeout_value <= 0
            ):
                raise ValueError("timeout must be a positive finite number")
            background_value = metadata.get("background", False)
            if type(background_value) is not bool:
                raise ValueError("background must be a boolean")
            background = background_value
        if not body:
            raise ValueError("prompt body is empty")
    except (
        OSError,
        UnicodeError,
        ValueError,
        RecursionError,
        yaml.YAMLError,
    ) as exc:
        return None, f"ignored custom command {path}: {exc}"
    return CustomCommand(
        name,
        description.strip(),
        body,
        path.resolve(),
        source,
        kind,
        timeout_value,
        background,
    ), None


def _split_document(text: str, path: Path) -> tuple[dict[str, object], str]:
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        try:
            end = next(
                index
                for index, line in enumerate(lines[1:], 1)
                if line.strip() == "---"
            )
        except StopIteration as exc:
            raise ValueError("frontmatter is unterminated") from exc
        metadata = yaml.safe_load("\n".join(lines[1:end]))
        if not isinstance(metadata, dict):
            raise ValueError(f"frontmatter in {path} must be a mapping")
        body = "\n".join(lines[end + 1 :]).strip()
        return metadata, body
    return {}, text.strip()
