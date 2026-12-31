"""Provider-neutral types for the zeta agent loop."""

from __future__ import annotations

import base64
import binascii
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    NotRequired,
    Protocol,
    TypedDict,
    TypeGuard,
    runtime_checkable,
)

from ..core.http_privacy import UpstreamResponse

if TYPE_CHECKING:
    from ..providers.completion import CompletionControl, CompletionRun
    from ..runtime._async_close import CloseFailureReporter, CloseOutcome

from ..media.images import (
    IMAGE_DEGRADATION_WARNING,
    SUPPORTED_IMAGE_MEDIA_TYPES,
    image_description,
    image_signature_matches,
    image_validation_status,
    signature_proven,
)
from ..storage_format import reject_unknown_keys, require_closed_variant


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    APPROVAL = "approval"
    COMPACTION = "compaction"


MESSAGE_ORIGIN_METADATA = "zeta.origin"
# Codex Responses output items, replayed instead of the message content.
CODEX_OUTPUT_ITEMS_METADATA = "codex_output_items"


class MessageOrigin(StrEnum):
    """Durable authorship source, independent of provider-facing message role."""

    USER = "user"
    SKILL_EXPANSION = "skill_expansion"
    SLASH_EXPANSION = "slash_expansion"
    AGENT_PROMPT = "agent_prompt"
    AGENT_SEND = "agent_send"
    HARNESS_NUDGE = "harness_nudge"
    # Persisted origins remain valid after the automation runtime was retired.
    AUTOMATION_PROMPT = "automation_prompt"
    AUTOMATION_RECEIPT = "automation_receipt"
    NOTIFICATION = "notification"
    UNKNOWN = "unknown"


FAILED_TURN_MARKER = "turn_failed"
FAILED_TURN_ERROR = "turn_error"
ASSISTANT_RESPONSE_STATE = "response_state"
ASSISTANT_RESPONSE_COMPLETED = "completed"
ASSISTANT_RESPONSE_FAILED = "failed"
ASSISTANT_RESPONSE_ABORTED = "aborted"
# Synthetic assistant records do not represent a model response and must not
# advance the context-consumption boundary.
ASSISTANT_RESPONSE_SYNTHETIC = "synthetic"


class ContentType(StrEnum):
    TEXT = "text"
    IMAGE = "image"
    THINKING = "thinking"
    REDACTED_THINKING = "redacted_thinking"
    TOOL_USE = "tool_use"


@dataclass(frozen=True, slots=True)
class TextContent:
    text: str
    path: str | None = None
    size: int | None = None

    @property
    def type(self) -> ContentType:
        return ContentType.TEXT

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"type": self.type.value, "text": self.text}
        if self.path is not None:
            result["path"] = self.path
        if self.size is not None:
            result["size"] = self.size
        return result


@dataclass(frozen=True, slots=True)
class ImageContent:
    data: str
    mime_type: str
    path: str | None = None
    size: int | None = None

    @property
    def type(self) -> ContentType:
        return ContentType.IMAGE

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "type": self.type.value,
            "data": self.data,
            "mimeType": self.mime_type,
        }
        if self.path is not None:
            result["path"] = self.path
        if self.size is not None:
            result["size"] = self.size
        return result


@dataclass(frozen=True, slots=True)
class ThinkingContent:
    text: str
    signature: str | None = None

    @property
    def type(self) -> ContentType:
        return ContentType.THINKING

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"type": self.type.value, "text": self.text}
        if self.text:
            result["body"] = self.text
        if self.signature is not None:
            result["signature"] = self.signature
        return result


@dataclass(frozen=True, slots=True)
class RedactedThinkingContent:
    data: str

    @property
    def type(self) -> ContentType:
        return ContentType.REDACTED_THINKING

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type.value, "data": self.data}


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ToolCall:
        call_id = value.get("id")
        name = value.get("name")
        arguments = value.get("arguments")
        if type(call_id) is not str or not call_id:
            raise ValueError("tool call id must be a nonempty string")
        if type(name) is not str or not name:
            raise ValueError("tool call name must be a nonempty string")
        if type(arguments) is not dict:
            raise ValueError("tool call arguments must be an object")
        return cls(
            id=call_id,
            name=name,
            arguments=arguments,
        )


@dataclass(frozen=True, slots=True)
class ToolUseContent:
    tool_call: ToolCall

    @property
    def type(self) -> ContentType:
        return ContentType.TOOL_USE

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type.value, "tool_call": self.tool_call.to_dict()}


ContentBlock = (
    ImageContent
    | TextContent
    | ThinkingContent
    | RedactedThinkingContent
    | ToolUseContent
)
TextBlock = TextContent
ThinkingBlock = ThinkingContent
RedactedThinkingBlock = RedactedThinkingContent
ToolUseBlock = ToolUseContent


MEMORY_EXCLUSION_META_KEY: Final = "io.github.hwang2409.zeta/memory"
MEMORY_EXCLUSION_VALUE: Final = "exclude"
VISIBLE_RESPONSE_META_KEY: Final = "io.github.hwang2409.zeta/visible_response"

ToolContentMeta = TypedDict(
    "ToolContentMeta",
    {
        "io.github.hwang2409.zeta/memory": Literal["exclude"],
        "io.github.hwang2409.zeta/visible_response": Literal[True],
    },
    total=False,
)


class ToolMemoryExclusionSummary(TypedDict):
    excluded_items: int
    types: dict[Literal["text", "image", "resource"], int]
    structured_content_omitted: bool


class ToolAnnotations(TypedDict, total=False):
    audience: list[Literal["user", "assistant"]]
    priority: float
    lastModified: str


class ToolTextBlock(TypedDict):
    """MCP text content; size metadata is measured in explicit units."""

    type: Literal["text"]
    text: str
    truncated: bool
    full_size: int
    full_size_chars: NotRequired[int]
    next_offset: NotRequired[int]
    spill_path: NotRequired[str]
    annotations: NotRequired[ToolAnnotations]
    _meta: NotRequired[ToolContentMeta]


type StructuredContentValue = (
    str
    | int
    | bool
    | None
    | list[StructuredContentValue]
    | dict[str, StructuredContentValue]
)


class ToolImageBlock(TypedDict):
    type: Literal["image"]
    data: str
    mimeType: str
    caption: NotRequired[str]
    width: NotRequired[int]
    height: NotRequired[int]
    path: NotRequired[str]
    size: NotRequired[int]
    annotations: NotRequired[ToolAnnotations]
    _meta: NotRequired[ToolContentMeta]


class ToolTextResource(TypedDict):
    uri: str
    mimeType: NotRequired[str]
    text: str


class ToolBlobResource(TypedDict):
    uri: str
    mimeType: NotRequired[str]
    blob: str


class ToolTextResourceBlock(TypedDict):
    type: Literal["resource"]
    resource: ToolTextResource
    annotations: NotRequired[ToolAnnotations]
    _meta: NotRequired[ToolContentMeta]


class ToolBlobResourceBlock(TypedDict):
    type: Literal["resource"]
    resource: ToolBlobResource
    annotations: NotRequired[ToolAnnotations]
    _meta: NotRequired[ToolContentMeta]


ToolResourceBlock = ToolTextResourceBlock | ToolBlobResourceBlock
ToolContentBlock = ToolTextBlock | ToolImageBlock | ToolResourceBlock


def _validate_json_value(value: object) -> None:
    if value is None or type(value) in {str, int, bool, float}:
        if type(value) is float and not math.isfinite(value):
            raise ValueError("floating point values must be finite")
        return
    if type(value) is list:
        for item in value:
            _validate_json_value(item)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("object keys must be strings")
            _validate_json_value(item)
        return
    raise ValueError("must contain JSON values")


def validate_tool_content_block(
    index: int,
    block: object,
    *,
    complete_image: bool = False,
    allow_transient_meta: bool = False,
    images_validated: bool = False,
) -> ToolContentBlock:
    prefix = f"content[{index}]"
    if type(block) is not dict:
        raise ValueError(f"{prefix} must be an object")
    block_type = block.get("type")
    if block_type == "text":
        return _validate_text_block(
            prefix, block, allow_transient_meta=allow_transient_meta
        )
    if block_type == "image":
        return _validate_image_block(
            prefix,
            block,
            complete_image=complete_image,
            allow_transient_meta=allow_transient_meta,
            images_validated=images_validated,
        )
    if block_type == "resource":
        return _validate_resource_block(
            prefix, block, allow_transient_meta=allow_transient_meta
        )
    raise ValueError(f"{prefix}.type is unsupported: {block_type}")


def _validate_text_block(
    prefix: str, block: dict[str, Any], *, allow_transient_meta: bool = False
) -> ToolTextBlock:
    required_keys = {"type", "text", "truncated", "full_size"}
    try:
        reject_unknown_keys(block, "tool_result_text")
    except ValueError:
        raise ValueError(f"{prefix} has an invalid text shape") from None
    if not required_keys <= set(block):
        raise ValueError(f"{prefix} has an invalid text shape")
    if type(block["text"]) is not str:
        raise ValueError(f"{prefix}.text must be a string")
    if type(block["truncated"]) is not bool:
        raise ValueError(f"{prefix}.truncated must be a boolean")
    if type(block["full_size"]) is not int or block["full_size"] < 0:
        raise ValueError(f"{prefix}.full_size must be nonnegative")
    if "full_size_chars" in block and (
        type(block["full_size_chars"]) is not int or block["full_size_chars"] < 0
    ):
        raise ValueError(f"{prefix}.full_size_chars must be nonnegative")
    if "next_offset" in block and (
        type(block["next_offset"]) is not int or block["next_offset"] < 0
    ):
        raise ValueError(f"{prefix}.next_offset must be nonnegative")
    if "spill_path" in block and (
        type(block["spill_path"]) is not str or not block["spill_path"]
    ):
        raise ValueError(f"{prefix}.spill_path must be a nonempty string")
    normalized: ToolTextBlock = {
        "type": "text",
        "text": block["text"],
        "truncated": block["truncated"],
        "full_size": block["full_size"],
    }
    if "full_size_chars" in block:
        normalized["full_size_chars"] = block["full_size_chars"]
    if "next_offset" in block:
        normalized["next_offset"] = block["next_offset"]
    if "spill_path" in block:
        normalized["spill_path"] = block["spill_path"]
    if "annotations" in block:
        normalized["annotations"] = _validate_annotations(prefix, block["annotations"])
    if "_meta" in block:
        normalized["_meta"] = _validate_tool_content_meta(
            prefix, block["_meta"], allow_transient=allow_transient_meta
        )
    return normalized


def _validate_image_payload(
    prefix: str, block: dict[str, Any], *, complete_image: bool
) -> None:
    try:
        data = base64.b64decode(block["data"], validate=True)
    except (binascii.Error, ValueError):
        raise ValueError(f"{prefix}.data must be valid base64") from None
    mime_type = block.get("mimeType")
    if type(mime_type) is not str or not mime_type:
        return
    if not image_signature_matches(mime_type, data):
        raise ValueError(f"{prefix}.data does not match media type {mime_type}")
    if complete_image and (
        mime_type in SUPPORTED_IMAGE_MEDIA_TYPES
        and image_validation_status(mime_type, data) != "valid"
    ):
        raise ValueError(f"{prefix}.data is not a complete image")


def _validate_image_block(
    prefix: str,
    block: dict[str, Any],
    *,
    complete_image: bool,
    allow_transient_meta: bool = False,
    images_validated: bool = False,
) -> ToolImageBlock:
    required_keys = {"type", "data", "mimeType"}
    try:
        reject_unknown_keys(block, "tool_result_image")
    except ValueError:
        raise ValueError(f"{prefix} has an invalid image shape") from None
    if not required_keys <= set(block):
        raise ValueError(f"{prefix} has an invalid image shape")
    if type(block.get("data")) is not str:
        raise ValueError(f"{prefix}.data must be a string")
    if not block["data"]:
        raise ValueError(f"{prefix}.data must be nonempty base64")
    if not (
        images_validated
        and type(block.get("mimeType")) is str
        and signature_proven(block["mimeType"], block["data"])
    ):
        _validate_image_payload(prefix, block, complete_image=complete_image)
    if type(block.get("mimeType")) is not str:
        raise ValueError(f"{prefix}.mimeType must be a string")
    if not block["mimeType"]:
        raise ValueError(f"{prefix}.mimeType must be nonempty")
    normalized_image: ToolImageBlock = {
        "type": "image",
        "data": block["data"],
        "mimeType": block["mimeType"],
    }
    for key in ("caption", "path", "width", "height", "size"):
        if key not in block:
            continue
        value = block[key]
        if key == "caption":
            if type(value) is not str:
                raise ValueError(f"{prefix}.caption must be a string")
        elif key == "path":
            if type(value) is not str or not value:
                raise ValueError(f"{prefix}.path must be a nonempty string")
        elif type(value) is not int or value < 1:
            raise ValueError(f"{prefix}.{key} must be a positive integer")
        normalized_image[key] = value
    if "annotations" in block:
        normalized_image["annotations"] = _validate_annotations(
            prefix, block["annotations"]
        )
    if "_meta" in block:
        normalized_image["_meta"] = _validate_tool_content_meta(
            prefix, block["_meta"], allow_transient=allow_transient_meta
        )
    return normalized_image


def _validate_resource_block(
    prefix: str, block: dict[str, Any], *, allow_transient_meta: bool = False
) -> ToolResourceBlock:
    required_keys = {"type", "resource"}
    try:
        reject_unknown_keys(block, "tool_result_resource")
    except ValueError:
        raise ValueError(f"{prefix} has an invalid resource shape") from None
    if not required_keys <= set(block):
        raise ValueError(f"{prefix} has an invalid resource shape")
    resource = block.get("resource")
    if type(resource) is not dict:
        raise ValueError(f"{prefix}.resource must be an object")
    try:
        reject_unknown_keys(resource, "tool_result_resource_contents")
    except ValueError:
        raise ValueError(f"{prefix}.resource has unsupported fields") from None
    resource_keys = {"uri", "mimeType", "text", "blob"}
    if not set(resource) <= resource_keys:
        raise ValueError(f"{prefix}.resource has unsupported fields")
    if type(resource.get("uri")) is not str:
        raise ValueError(f"{prefix}.resource.uri must be a string")
    has_text = "text" in resource
    has_blob = "blob" in resource
    if has_text == has_blob:
        raise ValueError(f"{prefix}.resource must contain text or blob")
    payload_key = "text" if has_text else "blob"
    if type(resource[payload_key]) is not str:
        raise ValueError(f"{prefix}.resource.{payload_key} must be a string")
    mime_type = resource.get("mimeType")
    if mime_type is not None and type(mime_type) is not str:
        raise ValueError(f"{prefix}.resource.mimeType must be a string")
    normalized_resource: ToolTextResource | ToolBlobResource
    if has_text:
        normalized_resource = {"uri": resource["uri"], "text": resource["text"]}
    else:
        normalized_resource = {"uri": resource["uri"], "blob": resource["blob"]}
    if mime_type is not None:
        normalized_resource["mimeType"] = mime_type
    normalized_block: ToolTextResourceBlock | ToolBlobResourceBlock = {
        "type": "resource",
        "resource": normalized_resource,
    }
    if "annotations" in block:
        normalized_block["annotations"] = _validate_annotations(
            prefix, block["annotations"]
        )
    if "_meta" in block:
        normalized_block["_meta"] = _validate_tool_content_meta(
            prefix, block["_meta"], allow_transient=allow_transient_meta
        )
    return normalized_block


def _validate_annotations(prefix: str, value: object) -> ToolAnnotations:
    if type(value) is not dict:
        raise ValueError(f"{prefix}.annotations must be an object")
    try:
        reject_unknown_keys(value, "tool_result_annotations")
    except ValueError:
        raise ValueError(f"{prefix}.annotations has unsupported fields") from None
    allowed_keys = {"audience", "priority", "lastModified"}
    if not set(value) <= allowed_keys:
        raise ValueError(f"{prefix}.annotations has unsupported fields")
    normalized: ToolAnnotations = {}
    if "audience" in value:
        audience = value["audience"]
        if type(audience) is not list or any(
            type(role) is not str or role not in {"user", "assistant"}
            for role in audience
        ):
            raise ValueError(
                f"{prefix}.annotations.audience must contain user or assistant"
            )
        normalized["audience"] = list(audience)
    if "priority" in value:
        priority = value["priority"]
        if (
            type(priority) not in {int, float}
            or not math.isfinite(priority)
            or not 0 <= priority <= 1
        ):
            raise ValueError(f"{prefix}.annotations.priority must be between 0 and 1")
        normalized["priority"] = float(priority)
    if "lastModified" in value:
        last_modified = value["lastModified"]
        if type(last_modified) is not str:
            raise ValueError(f"{prefix}.annotations.lastModified must be a string")
        normalized["lastModified"] = last_modified
    return normalized


def _validate_tool_content_meta(
    prefix: str, value: object, *, allow_transient: bool = False
) -> ToolContentMeta:
    if type(value) is not dict:
        raise ValueError(f"{prefix}._meta must be an object")
    # The durable shape is still the ZETA-562 closed map. Only live result
    # validation admits the transient member, which the agent adapter consumes.
    try:
        reject_unknown_keys(
            {key: val for key, val in value.items() if key != VISIBLE_RESPONSE_META_KEY}
            if allow_transient else value,
            "tool_result_meta",
        )
    except ValueError:
        raise ValueError(f"{prefix}._meta has unsupported fields") from None
    normalized: ToolContentMeta = {}
    if not value or MEMORY_EXCLUSION_META_KEY in value:
        marker = value.get(MEMORY_EXCLUSION_META_KEY)
        if type(marker) is not str:
            raise ValueError(
                f"{prefix}._meta.{MEMORY_EXCLUSION_META_KEY} must be {MEMORY_EXCLUSION_VALUE!r}"
            )
        try:
            require_closed_variant("tool_result_meta.memory", marker)
        except ValueError:
            raise ValueError(
                f"{prefix}._meta.{MEMORY_EXCLUSION_META_KEY} must be {MEMORY_EXCLUSION_VALUE!r}"
            ) from None
        normalized[MEMORY_EXCLUSION_META_KEY] = MEMORY_EXCLUSION_VALUE
    if VISIBLE_RESPONSE_META_KEY in value:
        visible = value[VISIBLE_RESPONSE_META_KEY]
        if visible is not True:
            raise ValueError(
                f"{prefix}._meta.{VISIBLE_RESPONSE_META_KEY} must be True"
            )
        normalized[VISIBLE_RESPONSE_META_KEY] = True
    return normalized


def consume_visible_response_meta(
    blocks: Sequence[ToolContentBlock],
) -> tuple[list[ToolContentBlock], bool]:
    """Strip the exact marker from normalized blocks without mutating them."""
    cleaned: list[ToolContentBlock] = []
    marked = False
    for block in blocks:
        meta = block.get("_meta")
        if meta is not None and meta.get(VISIBLE_RESPONSE_META_KEY) is True:
            marked = True
            block = block.copy()
            marker = meta.get(MEMORY_EXCLUSION_META_KEY)
            if marker is None:
                del block["_meta"]
            else:
                block["_meta"] = {MEMORY_EXCLUSION_META_KEY: marker}
        cleaned.append(block)
    return cleaned, marked


def memory_excluded(block: object) -> bool:
    """Return whether a tool content block carries the recognized auto-memory exclusion marker."""
    if not isinstance(block, Mapping):
        return False
    meta = block.get("_meta")
    if not isinstance(meta, Mapping):
        return False
    marker = meta.get(MEMORY_EXCLUSION_META_KEY)
    return type(marker) is str and marker == MEMORY_EXCLUSION_VALUE


def memory_exclusion_summary(
    blocks: Sequence[Mapping[str, Any]] | None,
    *,
    has_structured_content: bool = False,
) -> ToolMemoryExclusionSummary | None:
    """Return the bounded non-reconstructable summary for excluded spans, or None."""
    if not blocks:
        return None
    counts: dict[Literal["text", "image", "resource"], int] = {}
    excluded = 0
    for block in blocks:
        if not memory_excluded(block):
            continue
        excluded += 1
        block_type = block.get("type")
        if block_type == "text":
            counts["text"] = counts.get("text", 0) + 1
        elif block_type == "image":
            counts["image"] = counts.get("image", 0) + 1
        elif block_type == "resource":
            counts["resource"] = counts.get("resource", 0) + 1
    if excluded == 0:
        return None
    ordered_types: dict[Literal["text", "image", "resource"], int] = {}
    for kind in ("text", "image", "resource"):
        if kind in counts:
            ordered_types[kind] = counts[kind]
    return {
        "excluded_items": excluded,
        "types": ordered_types,
        "structured_content_omitted": bool(has_structured_content),
    }


def flatten_tool_content(
    blocks: Sequence[ToolContentBlock],
    *,
    detailed_images: bool = False,
    tool_name: str | None = None,
) -> str:
    values: list[str] = []
    for block in blocks:
        if block["type"] == "text":
            text = block["text"]
            if block["truncated"]:
                if "full_size_chars" in block:
                    next_offset = block.get("next_offset")
                    continuation = (
                        f"; next_offset={next_offset}"
                        if next_offset is not None
                        else ""
                    )
                    text = (
                        f"{text}\n[truncated: full_size_chars="
                        f"{block['full_size_chars']} chars{continuation}]"
                    )
                else:
                    shown_bytes = len(text.encode("utf-8"))
                    text = (
                        f"{text}\n[truncated: {shown_bytes} of "
                        f"{block['full_size']} bytes]"
                    )
            values.append(text)
        elif block["type"] == "image":
            values.append(
                image_description(block, detailed=detailed_images, tool_name=tool_name)
            )
        else:
            values.append(f"[resource: {block['resource']['uri']}]")
    return "\n".join(values)


class StructuredToolResult(TypedDict):
    """MCP-compatible result returned by the tool registry."""

    content: list[ToolContentBlock]
    isError: bool
    structuredContent: dict[str, StructuredContentValue] | None
    isCanceled: NotRequired[bool]


def content_from_dict(
    value: Mapping[str, Any], *, images_validated: bool = False
) -> ContentBlock:
    content_type_value = value.get("type")
    if type(content_type_value) is not str:
        raise ValueError("content type must be a string")
    content_type = ContentType(content_type_value)
    if content_type is ContentType.TEXT:
        text = value.get("text")
        if type(text) is not str:
            raise ValueError("text content text must be a string")
        path = value.get("path")
        size = value.get("size")
        if path is not None and (type(path) is not str or not path):
            raise ValueError("text content path must be a nonempty string")
        if size is not None and (type(size) is not int or size < 0):
            raise ValueError("text content size must be a nonnegative integer")
        if (path is None) != (size is None):
            raise ValueError("text content path and size must be provided together")
        return TextContent(text, path, size)
    if content_type is ContentType.IMAGE:
        data = value.get("data")
        mime_type = value.get("mimeType")
        path = value.get("path")
        size = value.get("size")
        if type(data) is not str or not data:
            raise ValueError("image content data must be nonempty base64")
        if type(mime_type) is not str or not mime_type:
            raise ValueError("image content mimeType must be nonempty")
        if not (images_validated and signature_proven(mime_type, data)):
            try:
                decoded = base64.b64decode(data, validate=True)
            except (binascii.Error, ValueError):
                raise ValueError("image content data must be valid base64") from None
            if not image_signature_matches(mime_type, decoded):
                raise ValueError(
                    f"image content data does not match media type {mime_type}"
                )
        if path is not None and (type(path) is not str or not path):
            raise ValueError("image content path must be a nonempty string")
        if size is not None and (type(size) is not int or size < 0):
            raise ValueError("image content size must be a nonnegative integer")
        return ImageContent(data, mime_type, path, size)
    if content_type is ContentType.THINKING:
        text = value.get("text")
        if type(text) is not str:
            raise ValueError("thinking content text must be a string")
        signature = value.get("signature")
        if signature is not None and type(signature) is not str:
            raise ValueError("thinking content signature must be a string")
        return ThinkingContent(text, signature)
    if content_type is ContentType.REDACTED_THINKING:
        data = value.get("data")
        if type(data) is not str or not data:
            raise ValueError("redacted thinking data must be a nonempty string")
        return RedactedThinkingContent(data)
    tool_call = value.get("tool_call")
    if type(tool_call) is not dict:
        raise ValueError("tool-use content tool_call must be an object")
    return ToolUseContent(ToolCall.from_dict(tool_call))


@dataclass(frozen=True, slots=True)
class ToolResult:
    tool_call_id: str
    content: str
    is_error: bool = False
    content_blocks: list[ToolContentBlock] | None = field(default=None, compare=False)
    structured_content: dict[str, StructuredContentValue] | None = field(
        default=None, compare=False
    )
    is_canceled: bool = field(default=False, compare=False)
    lifecycle_projection: dict[str, Any] | None = field(default=None, compare=False)
    # UTC ISO-8601 dispatch and result times (tool_timing storage feature); both or neither.
    started_at: str | None = field(default=None, compare=False)
    ended_at: str | None = field(default=None, compare=False)
    # Turn-local only: never serialized in to_dict() or decoded in from_dict().
    visible_response: bool = field(default=False, compare=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "tool_call_id": self.tool_call_id,
            "content": self.content,
            "is_error": self.is_error,
        }
        if self.is_canceled:
            result["is_canceled"] = True
        if self.started_at is not None:
            result["started_at"] = self.started_at
            result["ended_at"] = self.ended_at
        if self.content_blocks is not None:
            result["content_blocks"] = self.content_blocks
        if self.structured_content is not None:
            result["structured_content"] = self.structured_content
        return result

    @classmethod
    def from_dict(
        cls, value: Mapping[str, Any], *, images_validated: bool = False
    ) -> ToolResult:
        """Parse a stored tool result. ``images_validated`` says a load already
        validated every image of this exact value fully, so a decoded header
        prefix is enough to accept each one again."""
        tool_call_id = value.get("tool_call_id")
        content = value.get("content")
        is_error = value.get("is_error")
        content_blocks = value.get("content_blocks")
        structured_content = value.get("structured_content")
        is_canceled = value.get("is_canceled", False)
        if type(tool_call_id) is not str or not tool_call_id:
            raise ValueError("tool result call id must be a nonempty string")
        if type(content) is not str:
            raise ValueError("tool result content must be a string")
        if type(is_error) is not bool:
            raise ValueError("tool result is_error must be a boolean")
        if type(is_canceled) is not bool:
            raise ValueError("tool result is_canceled must be a boolean")
        if content_blocks is not None:
            if type(content_blocks) is not list:
                raise ValueError("tool result content_blocks must be an array")
            normalized_blocks: list[ToolContentBlock] = []
            dropped_image = False
            for index, block in enumerate(content_blocks):
                try:
                    normalized_blocks.append(
                        validate_tool_content_block(
                            index,
                            block,
                            complete_image=True,
                            images_validated=images_validated,
                        )
                    )
                except ValueError as exc:
                    # Historical tool results keep their receipt if an image
                    # payload is no longer usable. New results stay strict in
                    # validate_tool_result before they reach this loader.
                    if isinstance(block, dict) and block.get("type") == "image":
                        dropped_image = True
                        continue
                    raise ValueError(
                        f"tool result content block is invalid: {exc}"
                    ) from exc
            content_blocks = normalized_blocks
            if dropped_image:
                normalized_blocks.append(
                    {
                        "type": "text",
                        "text": IMAGE_DEGRADATION_WARNING,
                        "truncated": False,
                        "full_size": len(IMAGE_DEGRADATION_WARNING.encode("utf-8")),
                    }
                )
                content = "\n".join(
                    part for part in (content, IMAGE_DEGRADATION_WARNING) if part
                )
        if structured_content is not None and type(structured_content) is not dict:
            raise ValueError("tool result structured_content must be an object")
        started_at = value.get("started_at")
        ended_at = value.get("ended_at")
        if (started_at is None) != (ended_at is None):
            raise ValueError("tool result started_at and ended_at come together")
        for stamp in (started_at, ended_at):
            if stamp is not None and not _is_utc_timestamp(stamp):
                raise ValueError("tool result timing must be UTC ISO-8601 strings")
        return cls(
            tool_call_id=tool_call_id,
            content=content,
            is_error=is_error,
            content_blocks=content_blocks,
            structured_content=(
                dict(structured_content) if structured_content is not None else None
            ),
            is_canceled=is_canceled,
            started_at=started_at,
            ended_at=ended_at,
        )


def without_tool_timing(value: Any) -> Any:
    """A tool_result dict without started_at/ended_at, for wire shapes and model prompts."""
    if isinstance(value, dict) and "started_at" in value:
        return {key: item for key, item in value.items() if key not in {"started_at", "ended_at"}}
    return value


def message_prompt_dict(message: Message) -> dict[str, Any]:
    """``message.to_dict()`` for text a model reads: tool timing stays out of prompts."""
    value = message.to_dict()
    if "tool_result" in value:
        value["tool_result"] = without_tool_timing(value["tool_result"])
    return value


def _is_utc_timestamp(value: object) -> bool:
    if type(value) is not str:
        return False
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.utcoffset() == timedelta(0)


@dataclass(frozen=True, slots=True)
class Message:
    role: MessageRole
    content: list[ContentBlock] = field(default_factory=list)
    tool_result: ToolResult | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "role": self.role.value,
            "content": [block.to_dict() for block in self.content],
        }
        if self.tool_result is not None:
            result["tool_result"] = self.tool_result.to_dict()
        if self.metadata:
            result["metadata"] = self.metadata
        return result

    @classmethod
    def from_dict(
        cls, value: Mapping[str, Any], *, images_validated: bool = False
    ) -> Message:
        role_value = value.get("role")
        content_value = value.get("content")
        if type(role_value) is not str:
            raise ValueError("message role must be a string")
        if type(content_value) is not list:
            raise ValueError("message content must be an array")
        if any(type(block) is not dict for block in content_value):
            raise ValueError("message content blocks must be objects")
        tool_result_value = value.get("tool_result")
        if "tool_result" in value and type(tool_result_value) is not dict:
            raise ValueError("message tool_result must be an object")
        metadata_value = value.get("metadata", {})
        if type(metadata_value) is not dict:
            raise ValueError("message metadata must be an object")
        return cls(
            role=MessageRole(role_value),
            content=[
                content_from_dict(block, images_validated=images_validated)
                for block in content_value
            ],
            tool_result=(
                ToolResult.from_dict(
                    tool_result_value, images_validated=images_validated
                )
                if tool_result_value is not None
                else None
            ),
            metadata=dict(metadata_value),
        )


def kept_every_image(value: Mapping[str, Any], message: Message) -> bool:
    """True when ``Message.from_dict(value)`` kept every tool result image.

    A stored image that fails full validation is dropped with a warning, so a
    later header-only decode of the same value must not see it as valid.
    """

    if message.tool_result is None or message.tool_result.content_blocks is None:
        return True
    raw = value["tool_result"]["content_blocks"]
    kept = message.tool_result.content_blocks
    return sum(type(block) is dict and block.get("type") == "image" for block in raw) == sum(
        block["type"] == "image" for block in kept
    )


def bounded_child_harness(value: object) -> str | None:
    return "agy" if type(value) is str and value == "agy" else None


# Providers send this line before each harness-authored system message.
HARNESS_INJECTED_SYSTEM_MESSAGE_MARKER = (
    "[harness-injected system message; not written by the user]"
)


def harness_notice(
    label: str,
    text: str,
    *,
    event: str,
    metadata: Mapping[str, Any] | None = None,
    visible: bool = True,
) -> Message:
    """Build model-facing zeta guidance with explicit non-user authorship."""

    return Message(
        MessageRole.SYSTEM,
        [TextContent(f"[zeta] {label}: {text}")],
        metadata={
            **(metadata or {}),
            "zeta_event": event,
            MESSAGE_ORIGIN_METADATA: MessageOrigin.HARNESS_NUDGE.value,
            "zeta.notice_visible": visible,
        },
    )


def is_visible_harness_notice(message: Message | Mapping[str, Any]) -> bool:
    """True for zeta-authored system guidance shown as a transcript notice."""

    role = message.role if isinstance(message, Message) else message.get("role")
    metadata = (
        message.metadata if isinstance(message, Message) else message.get("metadata", {})
    )
    return (
        role in {MessageRole.SYSTEM, MessageRole.SYSTEM.value}
        and isinstance(metadata, Mapping)
        and metadata.get(MESSAGE_ORIGIN_METADATA) == MessageOrigin.HARNESS_NUDGE.value
        and metadata.get("zeta.notice_visible") is True
    )


def is_passive_harness_message(message: Message | Mapping[str, Any]) -> bool:
    """True for provider-visible harness input that is not a user message."""

    metadata = (
        message.metadata if isinstance(message, Message) else message.get("metadata")
    )
    return (
        isinstance(metadata, Mapping)
        and metadata.get(MESSAGE_ORIGIN_METADATA) == MessageOrigin.HARNESS_NUDGE.value
    )


def require_new_message_origin(message: Message) -> Message:
    """Return a new message after validating its durable user origin."""

    if message.role is not MessageRole.USER:
        return message
    value = message.metadata.get(MESSAGE_ORIGIN_METADATA)
    if type(value) is not str:
        raise ValueError("new user message must have a valid zeta.origin")
    try:
        origin = MessageOrigin(value)
    except ValueError as exc:
        raise ValueError("new user message must have a valid zeta.origin") from exc
    if origin is MessageOrigin.UNKNOWN:
        raise ValueError("new user message cannot have unknown zeta.origin")
    return message


def with_message_origin(message: Message, origin: MessageOrigin) -> Message:
    """Return a message with one explicit durable authorship origin."""

    return Message(
        message.role,
        message.content,
        tool_result=message.tool_result,
        metadata={**message.metadata, MESSAGE_ORIGIN_METADATA: origin.value},
    )


def user_message_for_turn(
    text: str,
    *,
    origin: MessageOrigin,
    message: Message | None = None,
    reuse_persisted: bool = False,
) -> Message:
    """Build or validate one user turn, including verified historical reuse."""

    if message is None:
        return require_new_message_origin(
            with_message_origin(Message(MessageRole.USER, [TextContent(text)]), origin)
        )
    if message.role is not MessageRole.USER:
        raise ValueError("user_message must have the user role")
    stored_origin = message.metadata.get(MESSAGE_ORIGIN_METADATA)
    if reuse_persisted and origin is MessageOrigin.UNKNOWN:
        if stored_origin not in {None, MessageOrigin.UNKNOWN.value}:
            raise ValueError("user_message origin must match turn origin")
        return message
    require_new_message_origin(message)
    if stored_origin != origin.value:
        raise ValueError("user_message origin must match turn origin")
    return message


def assistant_text(message: Message) -> str:
    """Return assistant text without changing block boundaries."""

    return "".join(
        block.text for block in message.content if isinstance(block, TextContent)
    )


class StreamEventType(StrEnum):
    AGENT_START = "agent_start"
    TURN_START = "turn_start"
    COMPACTION_START = "compaction_start"
    COMPACTION_END = "compaction_end"
    MESSAGE_START = "message_start"
    MESSAGE_UPDATE = "message_update"
    MESSAGE_END = "message_end"
    RETRY = "retry"
    ASSISTANT_RESET = "assistant_reset"
    TOOL_APPROVAL_START = "tool_approval_start"
    TOOL_APPROVAL_END = "tool_approval_end"
    TOOL_EXECUTION_START = "tool_execution_start"
    TOOL_EXECUTION_UPDATE = "tool_execution_update"
    TOOL_EXECUTION_END = "tool_execution_end"
    AGENT_NOTIFICATION = "agent_notification"
    CONFIG_CHANGED = "config_changed"
    SESSION_SETTINGS_CHANGED = "session_settings_changed"
    CHILD_MESSAGE_DELIVERED = "child_message_delivered"
    ACCOUNT_LIMIT = "account_limit"
    ACCOUNT_STATE_UNKNOWN = "account_state_unknown"
    MODEL_SUCCESSOR = "model_successor"
    TURN_END = "turn_end"
    AGENT_END = "agent_end"
    NOTIFICATION_CONTEXT_ASSOCIATED = "notification_context_associated"
    DELIVERY_TOOL_POLICY_CHANGED = "delivery_tool_policy_changed"
    SESSION_TREE_BUDGET_WINDOW_CHANGED = "session_tree_budget_window_changed"
    SESSION_TREE_BUDGET_CHANGED = "session_tree_budget_changed"
    SESSION_TREE_BUDGET_CONFIG_CHANGED = "session_tree_budget_config_changed"
    # Live only, never stored: a root turn ended or an approval waits for the operator.
    OPERATOR_NOTIFICATION = "operator_notification"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class ErrorInfo:
    code: str
    message: str
    # Internal provider context; the server projects versioned wire errors.
    status_code: int | None = None
    provider_error: bool = False
    retryable: bool = field(default=False, compare=False, repr=False)
    local_connection_failure: bool = field(default=False, compare=False, repr=False)

    @property
    def provider_auth_failure(self) -> bool:
        return self.provider_error and (self.code == "auth_error" or self.status_code == 401)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.status_code is not None:
            result["status_code"] = self.status_code
        if self.provider_error:
            result["provider_error"] = True
        return result

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ErrorInfo:
        return cls(
            code=str(value["code"]),
            message=str(value["message"]),
            status_code=value.get("status_code"),
            provider_error=value.get("provider_error", False),
        )


@dataclass(frozen=True, slots=True)
class StreamEvent:
    type: StreamEventType
    message: Message | None = None
    content: ContentBlock | None = None
    delta: str | None = None
    tool_call: ToolCall | None = None
    tool_result: ToolResult | None = None
    error: ErrorInfo | None = None
    data: dict[str, Any] = field(default_factory=dict)
    # seq of the committed history row this event presents; serve-internal, never sent
    row_seq: int | None = None
    # Consumed inbox messages on AGENT_END, for the served turn finalizer.
    inbox_message_ids: tuple[str, ...] = ()
    # Live-only projection from the credential adapter, never persisted.
    auth_account: dict[str, str] | None = None
    # Internal completion metadata, never persisted or presented as a session event.
    upstream_response: UpstreamResponse | None = field(default=None, compare=False, repr=False)

    @property
    def kind(self) -> StreamEventType:
        return self.type

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"type": self.type.value}
        if self.message is not None:
            result["message"] = self.message.to_dict()
        if self.content is not None:
            result["content"] = self.content.to_dict()
        if self.delta is not None:
            result["delta"] = self.delta
        if self.tool_call is not None:
            result["tool_call"] = self.tool_call.to_dict()
        if self.tool_result is not None:
            result["tool_result"] = self.tool_result.to_dict()
        if self.error is not None:
            result["error"] = self.error.to_dict()
        if self.data:
            result["data"] = self.data
        return result

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> StreamEvent:
        content_value = value.get("content")
        error_value = value.get("error")
        return cls(
            type=StreamEventType(value["type"]),
            message=(
                Message.from_dict(value["message"])
                if isinstance(value.get("message"), Mapping)
                else None
            ),
            content=(
                content_from_dict(content_value)
                if isinstance(content_value, Mapping)
                else None
            ),
            delta=(str(value["delta"]) if "delta" in value else None),
            tool_call=(
                ToolCall.from_dict(value["tool_call"])
                if isinstance(value.get("tool_call"), Mapping)
                else None
            ),
            tool_result=(
                ToolResult.from_dict(value["tool_result"])
                if isinstance(value.get("tool_result"), Mapping)
                else None
            ),
            error=(
                ErrorInfo.from_dict(error_value)
                if isinstance(error_value, Mapping)
                else None
            ),
            data=dict(value.get("data", {})),
        )


ToolSchema = Mapping[str, Any]


@runtime_checkable
class ContextWindowBackend(Protocol):
    def set_token_budget(self, token_budget: int | None) -> None:
        """Set the provider-side context allocation for future requests."""


class CompletionBackend(Protocol):
    def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
        *,
        control: CompletionControl,
    ) -> CompletionRun:
        """Return the owner-managed run for one completion."""


@runtime_checkable
class OwnedCompletionBackend(CompletionBackend, Protocol):
    provider: str
    model: str

    @property
    def connection_setup_count(self) -> int: ...

    def retire(self) -> None: ...

    async def aclose(
        self, *, report_failure: CloseFailureReporter | None = None
    ) -> CloseOutcome: ...


def is_owned_completion_backend(value: object) -> TypeGuard[OwnedCompletionBackend]:
    return isinstance(value, OwnedCompletionBackend) and callable(
        getattr(value, "retire", None)
    )
