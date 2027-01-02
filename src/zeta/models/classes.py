"""Model classes: resolve a class name to an ordered list of model IDs across providers."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING

from ..protocol.types import StreamEvent
from .catalog import DEFAULT_MODELS, provider_for_model, refused_everywhere

if TYPE_CHECKING:
    from ..accounts.model_admission import SuccessorSource

logger = logging.getLogger(__name__)

DEFAULT_MODEL_CLASS = "default"
PACKAGED_MODEL_CLASSES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        DEFAULT_MODEL_CLASS: (
            DEFAULT_MODELS["claude"],
            DEFAULT_MODELS["codex"],
        ),
    }
)


def is_valid_model_class_name(value: object) -> bool:
    """Return whether ``value`` is a single non-empty class name token."""
    return (
        type(value) is str
        and bool(value)
        and value == value.strip()
        and "/" not in value
        and not any(ch.isspace() for ch in value)
    )


def _emit_notice(message: str, notices: list[str] | None) -> None:
    logger.warning(message)
    if notices is not None:
        notices.append(message)


def resolve_model_class(
    name: str,
    configured: Mapping[str, Sequence[str]] | None = None,
    *,
    notices: list[str] | None = None,
    on_successor: Callable[[StreamEvent], None] | None = None,
) -> tuple[str, ...]:
    """Resolve ``name`` to an ordered tuple of usable model IDs across providers.

    Each entry passes through the ZETA-617 successor rule (``configured_model``)
    and listing refusal (``refused_everywhere``). Unknown or refused entries are
    dropped with one discovery notice each.
    """
    from ..accounts.model_admission import configured_model

    if configured is not None and name in configured:
        entries = configured[name]
        source: SuccessorSource = "settings"
    elif name in PACKAGED_MODEL_CLASSES:
        entries = PACKAGED_MODEL_CLASSES[name]
        source = "default"
    else:
        _emit_notice(f"model_classes · unknown model class {name!r}", notices)
        return ()

    resolved_models: list[str] = []
    for entry in entries:
        try:
            provider_for_model(entry)
        except ValueError:
            _emit_notice(
                f"model_classes · dropped unknown model {entry!r} from class {name!r}",
                notices,
            )
            continue
        resolved, event = configured_model(entry, source)
        try:
            provider = provider_for_model(resolved)
        except ValueError:
            _emit_notice(
                f"model_classes · dropped unknown model {entry!r} from class {name!r}",
                notices,
            )
            continue
        if refused_everywhere(provider, resolved):
            _emit_notice(
                f"model_classes · dropped unavailable model {entry!r} from class {name!r}",
                notices,
            )
            continue
        if event is not None and on_successor is not None:
            on_successor(event)
        if resolved not in resolved_models:
            resolved_models.append(resolved)
    return tuple(resolved_models)


def model_class_rows(
    configured: Mapping[str, Sequence[str]] | None,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Every configured class and the packaged default, each with its resolved models; off the event loop."""
    names = dict.fromkeys((*(configured or {}), DEFAULT_MODEL_CLASS))
    return tuple((name, resolve_model_class(name, configured)) for name in names)


__all__ = [
    "DEFAULT_MODEL_CLASS",
    "PACKAGED_MODEL_CLASSES",
    "is_valid_model_class_name",
    "model_class_rows",
    "resolve_model_class",
]
