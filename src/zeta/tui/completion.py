"""Prompt-toolkit completion for slash commands and filesystem paths."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document

from ..core.commands.path_completion import complete_paths
from .models import match_models

if TYPE_CHECKING:
    from ..core.slash import SlashCommandRegistry

_WHITESPACE_RE = re.compile(r"\s")


class SlashCompleter(Completer):
    """Complete slash commands, and model names after ``/model``."""

    def __init__(
        self,
        registry: SlashCommandRegistry,
        *,
        model_choices: Callable[[], Sequence[str]] | None = None,
        current_model: Callable[[], str] | None = None,
    ) -> None:
        self.registry = registry
        self._model_choices = model_choices
        self._current_model = current_model

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterator[Completion]:
        del complete_event
        before_cursor = document.text_before_cursor
        if not before_cursor.startswith("/"):
            return
        if _WHITESPACE_RE.search(before_cursor) is not None:
            yield from self._model_completions(before_cursor)
            return
        prefix = before_cursor[1:]
        start_pos = -len(prefix)
        for name, description, source in self.registry.completion_entries:
            if not name.startswith(prefix):
                continue
            meta = f"[{source}] {description}".strip() if source else description
            yield Completion(
                name,
                start_position=start_pos,
                display=f"/{name}",
                display_meta=meta,
            )

    def _model_completions(self, before_cursor: str) -> Iterator[Completion]:
        """Offer provider models while the argument to ``/model`` is being typed."""

        if self._model_choices is None or "\n" in before_cursor:
            return
        parts = before_cursor[1:].split(maxsplit=1)
        argument = parts[1] if len(parts) == 2 else ""
        if parts[0] != "model" or _WHITESPACE_RE.search(argument) is not None:
            return
        current = self._current_model() if self._current_model is not None else None
        start_pos = -len(argument)
        for name in match_models(argument, self._model_choices()):
            yield Completion(
                name,
                start_position=start_pos,
                display=name,
                display_meta="current" if name == current else "",
            )


class DollarSkillCompleter(Completer):
    """Complete only registered skills for an active ``$`` token."""

    def __init__(self, registry: SlashCommandRegistry) -> None:
        self.registry = registry

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterator[Completion]:
        del complete_event
        before_cursor = document.text_before_cursor
        if "$" not in before_cursor:
            return
        from ..skills.invocation import dollar_completion_prefix

        prefix = dollar_completion_prefix(before_cursor)
        if prefix is None:
            return
        start_pos = -len(prefix)
        for skill in self.registry.skill_entries:
            if not skill.name.startswith(prefix):
                continue
            meta = (
                f"[{skill.source}] {skill.description}".strip()
                if skill.source
                else skill.description
            )
            yield Completion(
                f"{skill.name} ",
                start_position=start_pos,
                display=f"${skill.name}",
                display_meta=meta,
            )


class PathCompleter(Completer):
    """Complete one filesystem directory level for an ``@`` token."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self.base_dir = Path(base_dir or Path.cwd()).expanduser().resolve()

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterator[Completion]:
        del complete_event
        before_cursor = document.text_before_cursor
        if "@" not in before_cursor:
            return
        rows, _truncated = complete_paths(before_cursor, self.base_dir)
        for row in rows:
            yield Completion(
                row.text,
                start_position=row.start_position,
                display=row.display,
                display_meta=row.kind,
            )


class ComposerCompleter(Completer):
    """Route slash commands and ``@`` paths to their focused completer."""

    def __init__(
        self,
        registry: SlashCommandRegistry,
        base_dir: str | Path | None = None,
        *,
        model_choices: Callable[[], Sequence[str]] | None = None,
        current_model: Callable[[], str] | None = None,
    ) -> None:
        self.slash = SlashCompleter(
            registry, model_choices=model_choices, current_model=current_model
        )
        self.dollar_skill = DollarSkillCompleter(registry)
        self.path = PathCompleter(base_dir)

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterator[Completion]:
        before_cursor = document.text_before_cursor
        if before_cursor.startswith("/"):
            yield from self.slash.get_completions(document, complete_event)
        if "$" in before_cursor:
            yield from self.dollar_skill.get_completions(document, complete_event)
        if "@" in before_cursor:
            yield from self.path.get_completions(document, complete_event)


__all__ = [
    "ComposerCompleter",
    "DollarSkillCompleter",
    "PathCompleter",
    "SlashCompleter",
]
