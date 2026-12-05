"""The model selection mode recorded at child launch."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from ..protocol.types import bounded_child_harness

NEON_MODELS = (
    "gemini-4-neon-low",
    "gemini-4-neon-medium",
    "gemini-4-neon-high",
    "gemini-4-neon-xhigh",
)


@dataclass(frozen=True, slots=True)
class RecordedChildModel:
    harness: str | None
    model: str | None
    source: Literal["recorded", "harness_default"]


def valid_child_model(value: object) -> bool:
    return type(value) is str and 0 < len(value) <= 256 and value == value.strip() and value.isprintable()


def resolve_recorded_child_model(record: Mapping[str, object]) -> RecordedChildModel:
    harness = bounded_child_harness(record.get("harness"))
    if harness is None and "harness" in record:
        raise ValueError("invalid recorded child harness")
    if "model" not in record:
        return RecordedChildModel(harness, None, "harness_default")
    model = record["model"]
    if not isinstance(model, str) or not valid_child_model(model) or (model in NEON_MODELS) != (harness == "agy"):
        raise ValueError("invalid recorded child model")
    return RecordedChildModel(harness, model, "recorded")
