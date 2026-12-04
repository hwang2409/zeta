"""Resolve composer file references and stage clipboard images."""

from __future__ import annotations

import asyncio
import base64
import os
import platform
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from ..core.process_env import subprocess_env
from ..core.session_files import (
    child_directory,
    open_session_file,
    session_root,
    write_session_file,
)
from ..media.image_normalization import normalize_image_bytes
from ..media.image_policy import ImagePolicy
from ..media.images import image_signature_matches
from ..protocol.types import (
    ImageContent,
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    with_message_origin,
)

if TYPE_CHECKING:
    from ..core.store import ConversationStore

ATTACHMENT_MAX_TEXT_BYTES = 200 * 1024
ATTACHMENT_TOKEN_RE = re.compile(r'(?<!\S)@(?:"([^"\n]+)"|([^\s]+))')
_WEBP_CHUNKS = frozenset((b"VP8 ", b"VP8L", b"VP8X"))
_GIF_PREFIXES = (b"GIF87a", b"GIF89a")


class AttachmentError(ValueError):
    """Raised when a composer attachment cannot be read or decoded."""

    def __init__(self, message: str, *, reason: str = "unreadable") -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class AttachmentRef:
    token: str
    path: Path
    position: int = 0


@dataclass(frozen=True, slots=True)
class _AttachmentSource:
    path: Path
    token: str | None
    pending: bool


@dataclass(frozen=True, slots=True)
class PreparedAttachments:
    message: Message
    publication: tuple[Path, ...]
    notices: tuple[str, ...]


def attachment_refs(value: str, base_dir: str | Path) -> tuple[AttachmentRef, ...]:
    """Parse quoted or path-like local ``@`` references.

    Bare words such as ``@user`` and ``@dataclass`` remain prompt text.
    """

    if "@" not in value:
        return ()
    base: Path | None = None
    refs: list[AttachmentRef] = []
    for match in ATTACHMENT_TOKEN_RE.finditer(value):
        quoted_path = match.group(1)
        if quoted_path is not None:
            raw_path = quoted_path
        else:
            raw_path = match.group(2)
            if raw_path is None or "/" not in raw_path:
                continue
        try:
            path = Path(raw_path).expanduser()
            if not path.is_absolute():
                if base is None:
                    base = Path(base_dir)
                path = base / path
            path = _attachment_path(path)
        except (RuntimeError, OSError, ValueError):
            continue
        refs.append(AttachmentRef(match.group(0), path, match.start()))
    return tuple(refs)


def _ordered_attachment_sources(
    value: str,
    base_dir: str | Path,
    pending_paths: tuple[Path, ...],
    pending_tokens: Mapping[str, Path] | None,
) -> tuple[_AttachmentSource, ...]:
    positioned = [
        (ref.position, _AttachmentSource(ref.path, ref.token, False))
        for ref in attachment_refs(value, base_dir)
    ]
    token_positions: dict[Path, int] = {}
    for token, path in (pending_tokens or {}).items():
        position = value.find(token)
        if position >= 0:
            resolved = _attachment_path(path)
            token_positions[resolved] = min(
                position, token_positions.get(resolved, position)
            )
    after_text = len(value)
    for offset, path in enumerate(pending_paths):
        resolved = _attachment_path(path)
        positioned.append(
            (
                token_positions.get(resolved, after_text + offset),
                _AttachmentSource(resolved, None, True),
            )
        )
    positioned.sort(key=lambda item: item[0])
    return tuple(item for _, item in positioned)


def _image_media_type(data: bytes) -> str | None:
    if (
        len(data) >= 16
        and data[:4] == b"RIFF"
        and data[8:12] == b"WEBP"
        and data[12:16] in _WEBP_CHUNKS
    ):
        return "image/webp"
    if data.startswith(b"\x89PNG\r\n\x1a\n") and image_signature_matches("image/png", data):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff") and image_signature_matches("image/jpeg", data):
        return "image/jpeg"
    if data.startswith(_GIF_PREFIXES) and image_signature_matches("image/gif", data):
        return "image/gif"
    return None


def _attachment_path(path: Path) -> Path:
    # Preserve session components so link validation happens at descriptor opens.
    return path.absolute() if "sessions" in path.parts else path.resolve()


def _prepare_image_attachment(
    path: Path, data: bytes, media_type: str, image_policy: ImagePolicy | None
) -> ImageContent:
    if not image_signature_matches(media_type, data):
        raise AttachmentError(
            f"binary file is not an image: {path}", reason="not decodable"
        )
    if image_policy is not None:
        try:
            prepared = asyncio.run(normalize_image_bytes(data, image_policy))
        except ValueError as exc:
            raise AttachmentError(
                f"image cannot be prepared: {path}: {exc}",
                reason="not decodable",
            ) from exc
        data = prepared.data or b""
        media_type = prepared.media_type
    return ImageContent(
        base64.b64encode(data).decode("ascii"),
        media_type,
        str(path),
        len(data),
    )


def _read_attachment(
    path: Path,
    session_store: ConversationStore | None = None,
    image_policy: ImagePolicy | None = None,
) -> TextContent | ImageContent:
    try:
        with ExitStack() as cleanup:
            if session_store is not None and path.is_relative_to(
                session_store.session_dir
            ):
                directory_fd = session_store.directory_fd
                for component in path.parent.relative_to(
                    session_store.session_dir
                ).parts:
                    directory_fd = cleanup.enter_context(
                        child_directory(directory_fd, component)
                    )
                handle = cleanup.enter_context(
                    os.fdopen(
                        open_session_file(directory_fd, path.name, os.O_RDONLY), "rb"
                    )
                )
            elif "sessions" in path.parts:
                directory_fd = cleanup.enter_context(session_root(path.parent))
                handle = cleanup.enter_context(
                    os.fdopen(
                        open_session_file(directory_fd, path.name, os.O_RDONLY), "rb"
                    )
                )
            else:
                if not path.exists():
                    raise AttachmentError(
                        f"file does not exist: {path}", reason="missing"
                    )
                if not path.is_file():
                    raise AttachmentError(
                        f"directory attachments are not supported: {path}",
                        reason="directory",
                    )
                handle = cleanup.enter_context(path.open("rb"))
            size = os.fstat(handle.fileno()).st_size
            prefix = handle.read(64)
            media_type = _image_media_type(prefix)
            if media_type is None and size > ATTACHMENT_MAX_TEXT_BYTES:
                raise AttachmentError(
                    f"text file is {size} bytes; limit is {ATTACHMENT_MAX_TEXT_BYTES} bytes: {path}",
                    reason="too large",
                )
            data = prefix + handle.read()
    except FileNotFoundError as exc:
        raise AttachmentError(
            f"file does not exist: {path}", reason="missing"
        ) from exc
    except IsADirectoryError as exc:
        raise AttachmentError(
            f"directory attachments are not supported: {path}", reason="directory"
        ) from exc
    except AttachmentError:
        raise
    except (OSError, ValueError) as exc:
        raise AttachmentError(f"cannot read {path}: {exc}") from exc
    if media_type is not None:
        return _prepare_image_attachment(path, data, media_type, image_policy)
    if b"\x00" in data:
        raise AttachmentError(
            f"binary file is not an image: {path}", reason="not decodable"
        )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise AttachmentError(
            f"binary file is not an image: {path}", reason="not decodable"
        ) from None
    labeled = f"[file: {path} · {size} bytes]\n{text}"
    return TextContent(labeled, str(path), size)


def prepare_attachments(
    value: str,
    base_dir: str | Path,
    pending_paths: tuple[Path, ...] = (),
    *,
    attachment_value: str | None = None,
    session_store: ConversationStore | None = None,
    image_policy: ImagePolicy | None = None,
    prepared_paths: Mapping[Path, ImageContent] | None = None,
    pending_tokens: Mapping[str, Path] | None = None,
) -> PreparedAttachments:
    """Prepare every selected source once; callers must run this off-loop."""

    attached: set[Path] = set()
    reference_paths: set[Path] = set()
    publication: list[Path] = []
    notices: list[str] = []
    blocks = [TextContent(value)]
    source_value = value if attachment_value is None else attachment_value
    sources = _ordered_attachment_sources(
        source_value, base_dir, pending_paths, pending_tokens
    )
    for source in sources:
        if not source.pending:
            if source.path in reference_paths:
                continue
            reference_paths.add(source.path)
        elif source.path not in publication:
            publication.append(source.path)
        if source.path in attached:
            continue
        try:
            attachment = (
                prepared_paths.get(source.path)
                if source.pending and prepared_paths is not None
                else None
            )
            if attachment is None:
                attachment = _read_attachment(
                    source.path, session_store, image_policy
                )
        except AttachmentError as exc:
            if source.pending:
                publication.remove(source.path)
                notices.append(f"pending attachment dropped: {exc}")
            elif exc.reason != "missing":
                notices.append(f"{source.token} not attached: {exc.reason}")
            continue
        attached.add(source.path)
        blocks.append(attachment)
    message = with_message_origin(
        Message(MessageRole.USER, blocks), MessageOrigin.USER
    )
    return PreparedAttachments(message, tuple(publication), tuple(notices))


def build_user_message(
    value: str,
    base_dir: str | Path,
    pending_paths: tuple[Path, ...] = (),
    *,
    attachment_value: str | None = None,
    session_store: ConversationStore | None = None,
    on_reference_notice: Callable[[str], None] | None = None,
    image_policy: ImagePolicy | None = None,
) -> Message:
    """Build a user message for synchronous callers."""

    prepared = prepare_attachments(
        value,
        base_dir,
        pending_paths,
        attachment_value=attachment_value,
        session_store=session_store,
        image_policy=image_policy,
    )
    if on_reference_notice is not None:
        for notice in prepared.notices:
            on_reference_notice(notice)
    return prepared.message


def paste_image(session_dir: str | Path, *, directory_fd: int | None = None) -> Path:
    """Save a macOS clipboard image in the session directory."""

    if platform.system() != "Darwin":
        raise AttachmentError("image paste is only available on macOS")
    with tempfile.TemporaryDirectory(prefix="zeta-clipboard-") as temporary:
        destination = Path(temporary) / "clipboard.png"
        pngpaste = shutil.which("pngpaste")
        if pngpaste is not None:
            result = subprocess.run(
                [pngpaste, str(destination)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
                env=subprocess_env(),
            )
        else:
            script = """
use framework "AppKit"
on run argv
    set destination to item 1 of argv
    set imageData to current application's NSPasteboard's generalPasteboard()'s dataForType:(current application's NSPasteboardTypePNG)
    if imageData is missing value then return "empty"
    imageData's writeToFile:destination atomically:true
    return "ok"
end run
"""
            result = subprocess.run(
                ["osascript", "-e", script, str(destination)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
                env=subprocess_env(),
            )
        if result.returncode != 0 or not destination.is_file():
            raise AttachmentError("clipboard does not contain an image")
        try:
            data = destination.read_bytes()
        except OSError as exc:
            raise AttachmentError(f"cannot read clipboard image: {exc}") from exc
        if not data:
            raise AttachmentError("clipboard does not contain an image")
    name = f"clipboard-{uuid4().hex}.png"
    directory = (
        nullcontext(directory_fd)
        if directory_fd is not None
        else session_root(Path(session_dir))
    )
    try:
        with directory as pinned_fd:
            write_session_file(pinned_fd, name, data)
    except (OSError, ValueError) as exc:
        raise AttachmentError(f"cannot save clipboard image: {exc}") from exc
    return Path(session_dir) / name
