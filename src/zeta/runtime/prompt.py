"""Structured ownership for mutable spans in one runtime prompt."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace

from ..protocol.types import Message, TextContent

# Child-only ownership; never serialized into session metadata.
CHILD_PROFILE_BODY = "child_profile_body"


@dataclass(frozen=True, slots=True)
class OwnedSpan:
    """The location and digest of one owned prompt slice."""

    offset: int
    length: int
    digest: str


@dataclass(frozen=True, slots=True)
class PromptFragment:
    """Replacement text and spans owned inside that text."""

    text: str
    spans: Mapping[str, OwnedSpan]


@dataclass(frozen=True, slots=True)
class RuntimePrompt:
    """One live prompt and the metadata that locates its owned spans."""

    system_prompt: str | Message
    prompt_components: dict[str, dict[str, int | str]]


def child_profile_contribution(body: str) -> str:
    return f"\n\n{body}" if body else ""


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def owned_span(text: str, offset: int = 0, length: int | None = None) -> OwnedSpan:
    """Describe one exact slice of text."""

    span_length = len(text) - offset if length is None else length
    value = text[offset : offset + span_length]
    return OwnedSpan(offset, span_length, _sha256_hex(value))


def _span(value: Mapping[str, int | str]) -> OwnedSpan:
    return OwnedSpan(
        offset=int(value["offset"]),
        length=int(value["length"]),
        digest=str(value["digest"]),
    )


def _serialized(span: OwnedSpan) -> dict[str, int | str]:
    return {"offset": span.offset, "length": span.length, "digest": span.digest}


def _validate_span(text: str, key: str, span: OwnedSpan) -> None:
    offset = span.offset
    length = span.length
    end = offset + length
    if offset < 0 or length < 0 or end > len(text):
        raise ValueError(f"owned prompt span {key!r} is out of bounds")
    if _sha256_hex(text[offset:end]) != span.digest:
        raise ValueError(f"owned prompt span {key!r} digest does not match")


def _strictly_contains(outer: OwnedSpan, inner: OwnedSpan) -> bool:
    return (
        outer.offset <= inner.offset
        and inner.offset + inner.length <= outer.offset + outer.length
        and (outer.offset, outer.length) != (inner.offset, inner.length)
    )


def _validate_relationships(spans: Mapping[str, OwnedSpan]) -> None:
    if len(spans) < 2:
        return
    bounds = [
        (key, span.offset, span.offset + span.length)
        for key, span in spans.items()
    ]
    count = len(bounds)
    for index in range(count - 1):
        left_key, left_start, left_end = bounds[index]
        for other in range(index + 1, count):
            right_key, right_start, right_end = bounds[other]
            if left_end <= right_start or right_end <= left_start:
                continue
            if (left_start != right_start or left_end != right_end) and (
                (left_start <= right_start and right_end <= left_end)
                or (right_start <= left_start and left_end <= right_end)
            ):
                continue
            raise ValueError(
                f"owned prompt spans {left_key!r} and {right_key!r} partially overlap"
            )


def _prompt_text(prompt: str | Message) -> str:
    if isinstance(prompt, str):
        return prompt
    content = prompt.content
    if len(content) == 1:
        block = content[0]
        if type(block) is TextContent or isinstance(block, TextContent):
            return block.text
        raise ValueError("owned runtime prompts must contain only text")
    parts: list[str] = []
    for block in content:
        if type(block) is not TextContent and not isinstance(block, TextContent):
            raise ValueError("owned runtime prompts must contain only text")
        parts.append(block.text)
    return "".join(parts)


def _with_prompt_text(prompt: str | Message, text: str) -> str | Message:
    if isinstance(prompt, str):
        return text
    return replace(prompt, content=[TextContent(text)])


def replace_runtime_prompt(
    base: RuntimePrompt,
    text: str,
    components: Mapping[str, Mapping[str, int | str]],
) -> RuntimePrompt:
    """Prepare a whole prompt replacement while preserving its wire shape."""

    return RuntimePrompt(
        _with_prompt_text(base.system_prompt, text),
        {key: dict(component) for key, component in components.items()},
    )


def _validated_prompt_spans(
    prompt: RuntimePrompt,
) -> tuple[str, dict[str, OwnedSpan]]:
    text = _prompt_text(prompt.system_prompt)
    spans = {name: _span(value) for name, value in prompt.prompt_components.items()}
    for name, span in spans.items():
        _validate_span(text, name, span)
    _validate_relationships(spans)
    return text, spans


def owned_fragment(prompt: RuntimePrompt, key: str) -> PromptFragment:
    """Extract one validated owned span for reuse through the ownership seam."""

    text, spans = _validated_prompt_spans(prompt)
    target = spans[key]
    descendants = {
        name: OwnedSpan(
            span.offset - target.offset,
            span.length,
            span.digest,
        )
        for name, span in spans.items()
        if _strictly_contains(target, span)
    }
    return PromptFragment(
        text[target.offset : target.offset + target.length], descendants
    )


def replace_owned_fragment(
    prompt: RuntimePrompt, key: str, fragment: PromptFragment
) -> RuntimePrompt:
    """Replace one validated owned span and preserve all nested ownership."""

    text, spans = _validated_prompt_spans(prompt)
    if key not in spans:
        raise KeyError(key)

    fragment_spans = fragment.spans
    if key in fragment_spans:
        raise ValueError(f"replacement fragment cannot redefine target {key!r}")
    if fragment_spans:
        for name, span in fragment_spans.items():
            _validate_span(fragment.text, name, span)
        _validate_relationships(fragment_spans)

    target = spans[key]
    target_offset = target.offset
    target_end = target_offset + target.length
    replacement = fragment.text
    updated_text = text[:target_offset] + replacement + text[target_end:]
    delta = len(replacement) - target.length
    updated: dict[str, OwnedSpan] = {}
    for name, span in spans.items():
        if name == key or _strictly_contains(target, span):
            continue
        if _strictly_contains(span, target):
            updated[name] = owned_span(updated_text, span.offset, span.length + delta)
        elif span.offset >= target_end:
            updated[name] = OwnedSpan(span.offset + delta, span.length, span.digest)
        else:
            updated[name] = span

    updated[key] = OwnedSpan(target_offset, len(replacement), _sha256_hex(replacement))
    if fragment_spans:
        for name, span in fragment_spans.items():
            updated[name] = OwnedSpan(
                target_offset + span.offset, span.length, span.digest
            )
    _validate_relationships(updated)
    return RuntimePrompt(
        _with_prompt_text(prompt.system_prompt, updated_text),
        {name: _serialized(span) for name, span in updated.items()},
    )


__all__ = [
    "OwnedSpan",
    "PromptFragment",
    "RuntimePrompt",
    "owned_fragment",
    "owned_span",
    "replace_owned_fragment",
]
