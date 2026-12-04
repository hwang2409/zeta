"""Provider-safe image normalization behind one cancellable interface.

Small unchanged images stay in-process. Transformations run in a worker which
is limited by a parent-owned 1 GiB RSS watchdog and a 30 second deadline.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from typing import Any, BinaryIO

from ..core.process_env import subprocess_env
from .image_policy import MAX_NORMALIZABLE_PIXELS, ImagePolicy
from .images import detect_image_media_type, image_dimensions, jpeg_dimensions

WORKER_RSS_BUDGET_BYTES = 1024 * 1024 * 1024
WORKER_DEADLINE_SECONDS = 30.0
_RSS_POLL_SECONDS = 0.2 if sys.platform == "darwin" else 0.05
_FORMAT_NAMES = {"GIF": "gif", "JPEG": "jpeg", "PNG": "png", "WEBP": "webp"}


@dataclass(frozen=True)
class PreparedImage:
    data: bytes | None
    media_type: str
    original_bytes: int
    original_width: int | None
    original_height: int | None
    original_format: str
    sent_width: int | None
    sent_height: int | None
    sent_format: str | None
    original_sha256: str
    note: str | None = None


@dataclass(frozen=True)
class NormalizationResult:
    image: PreparedImage | None = None
    utf8_text: bool = False
    error: str | None = None


@dataclass(frozen=True)
class _ImageHeader:
    media_type: str
    format_name: str
    dimensions: tuple[int, int]
    animated: bool | None
    orientation: int | None


def _pread_all(file_descriptor: int, file_size: int) -> bytes:
    chunks: list[bytes] = []
    offset = 0
    while offset < file_size:
        chunk = os.pread(file_descriptor, min(1024 * 1024, file_size - offset), offset)
        if not chunk:
            break
        chunks.append(chunk)
        offset += len(chunk)
    return b"".join(chunks)


def _sha256(file_descriptor: int, file_size: int) -> str:
    digest = hashlib.sha256()
    offset = 0
    while offset < file_size:
        chunk = os.pread(file_descriptor, min(1024 * 1024, file_size - offset), offset)
        if not chunk:
            break
        digest.update(chunk)
        offset += len(chunk)
    return digest.hexdigest()


def _fits(
    file_size: int,
    dimensions: tuple[int, int],
    media_type: str,
    policy: ImagePolicy,
) -> bool:
    raw_limit = policy.max_raw_bytes(media_type)
    return (raw_limit is None or file_size <= raw_limit) and (
        policy.max_dimension is None or max(dimensions) <= policy.max_dimension
    )


def _inspect_pil_header(
    handle: io.BufferedIOBase | io.RawIOBase | io.BytesIO, fallback: _ImageHeader
) -> _ImageHeader:
    try:
        from PIL import Image

        with Image.open(handle) as image:
            format_name = _FORMAT_NAMES.get(image.format or "")
            if format_name is None:
                return fallback
            orientation = 1
            if raw_exif := image.info.get("exif"):
                exif = Image.Exif()
                exif.load(raw_exif)
                orientation = exif.get(0x0112, 1)
            return _ImageHeader(
                f"image/{format_name}",
                format_name,
                image.size,
                getattr(image, "n_frames", 1) > 1,
                orientation,
            )
    except Image.DecompressionBombError:
        return fallback
    except (OSError, RuntimeError, SyntaxError, ValueError):
        return fallback


def _header_from_bytes(data: bytes) -> _ImageHeader | None:
    media_type = detect_image_media_type(data)
    if media_type is None:
        return None
    dimensions = image_dimensions(
        {"type": "image", "data": "", "mimeType": media_type}, data
    )
    if dimensions is None and media_type == "image/jpeg":
        dimensions = jpeg_dimensions(data)
    if dimensions is None:
        return None
    fallback = _ImageHeader(
        media_type,
        media_type.removeprefix("image/"),
        dimensions,
        None,
        None,
    )
    if dimensions[0] * dimensions[1] > MAX_NORMALIZABLE_PIXELS:
        return fallback
    with io.BytesIO(data) as handle:
        return _inspect_pil_header(handle, fallback)


def _header(
    file_descriptor: int, file_size: int
) -> tuple[_ImageHeader | None, bytes | None]:
    prefix = os.pread(file_descriptor, min(file_size, 64 * 1024), 0)
    prefetched = prefix if len(prefix) == file_size else None
    media_type = detect_image_media_type(prefix)
    if media_type is None:
        return None, prefetched
    dimensions = image_dimensions(
        {"type": "image", "data": "", "mimeType": media_type}, prefix
    )
    if dimensions is None and media_type == "image/jpeg":
        dimensions = jpeg_dimensions(
            prefetched
            if prefetched is not None
            else os.pread(file_descriptor, min(file_size, 8 * 1024 * 1024), 0)
        )
    if dimensions is None:
        return None, prefetched
    fallback = _ImageHeader(
        media_type,
        media_type.removeprefix("image/"),
        dimensions,
        None,
        None,
    )
    if dimensions[0] * dimensions[1] > MAX_NORMALIZABLE_PIXELS:
        return fallback, prefetched
    if prefetched is not None:
        with io.BytesIO(prefetched) as handle:
            return _inspect_pil_header(handle, fallback), prefetched
    try:
        with os.fdopen(os.dup(file_descriptor), "rb") as handle:
            return _inspect_pil_header(handle, fallback), None
    except OSError:
        return fallback, None


def _omitted(
    file_descriptor: int,
    file_size: int,
    header: _ImageHeader,
    note: str,
) -> NormalizationResult:
    return NormalizationResult(
        image=PreparedImage(
            data=None,
            media_type=header.media_type,
            original_bytes=file_size,
            original_width=header.dimensions[0],
            original_height=header.dimensions[1],
            original_format=header.format_name,
            sent_width=None,
            sent_height=None,
            sent_format=None,
            original_sha256=_sha256(file_descriptor, file_size),
            note=note,
        )
    )


def _fast_path_from_bytes(
    data: bytes,
    file_size: int,
    policy: ImagePolicy,
    header: _ImageHeader,
) -> NormalizationResult | None:
    if detect_image_media_type(data, complete=True) is None:
        return None
    width, height = header.dimensions
    return NormalizationResult(
        image=PreparedImage(
            data=data,
            media_type=header.media_type,
            original_bytes=file_size,
            original_width=width,
            original_height=height,
            original_format=header.format_name,
            sent_width=width,
            sent_height=height,
            sent_format=header.format_name,
            original_sha256=hashlib.sha256(data).hexdigest(),
        )
    )


def _fast_path_eligible(
    file_size: int, policy: ImagePolicy, header: _ImageHeader
) -> bool:
    return (
        header.animated is False
        and header.orientation == 1
        and header.format_name in policy.accepted_formats
        and _fits(file_size, header.dimensions, header.media_type, policy)
    )


def _fast_path(
    file_descriptor: int,
    file_size: int,
    policy: ImagePolicy,
    header: _ImageHeader,
    prefetched: bytes | None = None,
) -> NormalizationResult | None:
    if not _fast_path_eligible(file_size, policy, header):
        return None
    data = prefetched if prefetched is not None else _pread_all(file_descriptor, file_size)
    return _fast_path_from_bytes(data, file_size, policy, header)


def _process_rss_bytes(process_id: int) -> int:
    """Return current resident bytes for a worker on Linux or macOS."""

    proc_status = f"/proc/{process_id}/status"
    try:
        with open(proc_status, encoding="ascii") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    try:
        value = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(process_id)],
            text=True,
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=subprocess_env(),
        ).strip()
        return int(value) * 1024 if value else 0
    except (OSError, subprocess.CalledProcessError, ValueError):
        return 0


def _kill_worker(process: asyncio.subprocess.Process) -> bool:
    try:
        process.kill()
    except ProcessLookupError:
        return False
    return True


async def _watch_worker(process: asyncio.subprocess.Process) -> str | None:
    started = time.monotonic()
    while process.returncode is None:
        rss = await asyncio.to_thread(_process_rss_bytes, process.pid)
        if rss > WORKER_RSS_BUDGET_BYTES:
            return "RSS safety budget" if _kill_worker(process) else None
        if time.monotonic() - started > WORKER_DEADLINE_SECONDS:
            return "time safety deadline" if _kill_worker(process) else None
        await asyncio.sleep(_RSS_POLL_SECONDS)
    return None


_IMAGE_FIELDS = {
    "data_size",
    "media_type",
    "original_bytes",
    "original_width",
    "original_height",
    "original_format",
    "sent_width",
    "sent_height",
    "sent_format",
    "original_sha256",
    "note",
}


def _dimensions_in_range(width: object, height: object) -> bool:
    return all(type(side) is int and 0 < side < 2**31 for side in (width, height))


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate worker metadata field")
    return result


def _decode_worker_image(
    output: BinaryIO,
    image: dict[str, Any],
    body_size: int,
    file_descriptor: int,
    file_size: int,
    policy: ImagePolicy,
) -> PreparedImage:
    if not isinstance(image, dict) or image.keys() != _IMAGE_FIELDS:
        raise ValueError
    if type(image["original_bytes"]) is not int or not 0 < file_size == image["original_bytes"]:
        raise ValueError
    width, height = image["original_width"], image["original_height"]
    original_format = image["original_format"]
    if not _dimensions_in_range(width, height) or original_format not in _FORMAT_NAMES.values():
        raise ValueError
    if image["note"] is not None and not isinstance(image["note"], str):
        raise ValueError
    data_size = image.pop("data_size")
    sent = (image["sent_width"], image["sent_height"], image["sent_format"])
    if data_size is None:
        if (body_size, sent, image["media_type"]) != (
            0, (None, None, None), f"image/{original_format}"
        ):
            raise ValueError
        if width * height <= MAX_NORMALIZABLE_PIXELS:
            raise ValueError
        data = None
    else:
        data = _read_worker_image_body(
            output, sent, image["media_type"], data_size, body_size, policy
        )
    if image["original_sha256"] != _sha256(file_descriptor, file_size):
        raise ValueError
    return PreparedImage(data=data, **image)


def _read_worker_image_body(
    output: BinaryIO,
    sent: tuple[int, int, str],
    media_type: str,
    data_size: int,
    body_size: int,
    policy: ImagePolicy,
) -> bytes:
    width, height, format_name = sent
    if format_name not in _FORMAT_NAMES.values() or format_name not in policy.accepted_formats:
        raise ValueError
    if media_type != f"image/{format_name}" or not _dimensions_in_range(width, height):
        raise ValueError
    if not (
        type(data_size) is int
        and 0 < data_size == body_size <= policy.max_worker_raw_bytes(media_type)
    ):
        raise ValueError
    if width * height > MAX_NORMALIZABLE_PIXELS or (
        policy.max_dimension is not None and max(width, height) > policy.max_dimension
    ):
        raise ValueError
    data = output.read(data_size)
    if len(data) != data_size or detect_image_media_type(data, complete=True) != media_type:
        raise ValueError
    if image_dimensions(
        {"type": "image", "data": "", "mimeType": media_type}, data
    ) != (width, height):
        raise ValueError
    return data


def _read_worker_result(
    output: BinaryIO, file_descriptor: int, file_size: int, policy: ImagePolicy
) -> NormalizationResult:
    try:
        output.seek(0)
        metadata = output.readline(64 * 1024)
        if not metadata.endswith(b"\n"):
            raise ValueError
        payload = json.loads(metadata, object_pairs_hook=_unique_json_object)
        body_size = os.fstat(output.fileno()).st_size - output.tell()
        match payload:
            case {"kind": "image", "image": image} if len(payload) == 2:
                return NormalizationResult(
                    image=_decode_worker_image(
                        output, image, body_size, file_descriptor, file_size, policy
                    )
                )
            case {"kind": "text"} if len(payload) == 1 and body_size == 0:
                return NormalizationResult(utf8_text=True)
            case {"kind": "error", "error": str(error)} if len(payload) == 2 and body_size == 0:
                return NormalizationResult(error=error)
    except (RecursionError, TypeError, ValueError):
        pass
    return NormalizationResult(error="invalid image worker response")


async def normalize_image_bytes(data: bytes, policy: ImagePolicy) -> PreparedImage:
    """Normalize an in-memory image through the isolated worker."""

    file_size = len(data)
    header = _header_from_bytes(data)
    if (
        header is not None
        and header.dimensions[0] * header.dimensions[1] <= MAX_NORMALIZABLE_PIXELS
        and _fast_path_eligible(file_size, policy, header)
    ):
        fast = _fast_path_from_bytes(data, file_size, policy, header)
        if fast is not None and fast.image is not None and fast.image.data is not None:
            return fast.image

    with tempfile.TemporaryFile() as handle:
        handle.write(data)
        handle.flush()
        result = await prepare_image(
            os.dup(handle.fileno()), file_size=file_size, policy=policy
        )
    if result.image is None or result.image.data is None:
        detail = result.error or (result.image.note if result.image else None)
        raise ValueError(detail or "image normalization failed")
    return result.image


async def prepare_image(
    file_descriptor: int,
    *,
    file_size: int,
    policy: ImagePolicy,
) -> NormalizationResult:
    """Return a provider-safe image while owning and closing ``file_descriptor``.

    Valid images at or below one gigapixel return pixels unless the worker hits
    its hard RSS or time budget. Larger valid images return metadata and a hash.
    """

    with ExitStack() as input_cleanup:
        input_cleanup.callback(os.close, file_descriptor)
        header, prefetched = _header(file_descriptor, file_size)
        if (
            header is not None
            and header.dimensions[0] * header.dimensions[1] > MAX_NORMALIZABLE_PIXELS
        ):
            return _omitted(
                file_descriptor,
                file_size,
                header,
                "Pixels could not be sent because the image exceeds 1 gigapixel; "
                "the original remains available at the reported path.",
            )
        if header is not None:
            fast = _fast_path(file_descriptor, file_size, policy, header, prefetched)
            if fast is not None:
                return fast

        serialized = asdict(policy)
        serialized["accepted_formats"] = sorted(policy.accepted_formats)
        serialized["wire_limit_unit"] = policy.wire_limit_unit.value
        serialized["animation"] = policy.animation.value
        config = json.dumps(serialized)
        with ExitStack() as cleanup:
            output = cleanup.enter_context(tempfile.TemporaryFile())
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "zeta.media.image_normalization_worker",
                str(file_descriptor),
                str(output.fileno()),
                str(file_size),
                config,
                pass_fds=(file_descriptor, output.fileno()),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                env=await asyncio.to_thread(subprocess_env),
            )
            communication = asyncio.create_task(process.communicate())
            watcher = asyncio.create_task(_watch_worker(process))
            try:
                _stdout, stderr = await communication
                limit = await watcher
            except asyncio.CancelledError:
                _kill_worker(process)
                await process.wait()
                communication.cancel()
                watcher.cancel()
                raise
            finally:
                if not watcher.done():
                    watcher.cancel()
            if limit is not None:
                await process.wait()
                if header is not None:
                    return _omitted(
                        file_descriptor,
                        file_size,
                        header,
                        f"Pixels were not sent because normalization hit the {limit}; "
                        "the original remains available at the reported path.",
                    )
                return NormalizationResult(error=f"image normalization hit the {limit}")
            if process.returncode != 0:
                detail = stderr.decode("utf-8", "replace").strip()
                return NormalizationResult(
                    error=f"image worker failed: {detail or process.returncode}"
                )
            # The decoder owns both files even if its caller is cancelled.
            cleanup.enter_context(input_cleanup.pop_all())
            owned = cleanup.pop_all()

            def decode() -> NormalizationResult:
                with owned:
                    return _read_worker_result(output, file_descriptor, file_size, policy)

            return await asyncio.shield(asyncio.to_thread(decode))
