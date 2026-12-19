"""Model-coordinate to target-local point mapping.

Ported from zeta's own archive ``origin/feature/computer-use:src/zeta/tools/computer/scaling.py``
(commit ``65e49c721``), updated for the 1568 px / 1.15 MP fit box and target-local points
(no global-origin offset).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .executor import Point

MAX_LONG_EDGE = 1568
MAX_PIXELS = 1_150_000


class OutOfBounds(ValueError):
    """A model coordinate or region fell outside the downscaled screenshot."""


def fit(width: int, height: int) -> tuple[int, int]:
    """Fit ``(width, height)`` inside the 1568 px long-edge / 1.15 MP box without upscaling."""

    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    factor = min(
        1.0,
        MAX_LONG_EDGE / max(width, height),
        math.sqrt(MAX_PIXELS / (width * height)),
    )
    return (
        max(1, math.floor(width * factor)),
        max(1, math.floor(height * factor)),
    )


@dataclass(frozen=True, slots=True)
class ScreenGeometry:
    """Geometry of the last screenshot returned to the model.

    ``frame_*`` are captured physical pixels; ``image_*`` are the returned
    pixels the model sees; ``scale`` is physical pixels per point; ``target``
    is the opaque target identity key of that capture.
    """

    frame_width: int
    frame_height: int
    scale: float
    image_width: int
    image_height: int
    target: str


def to_local(geometry: ScreenGeometry, x: int, y: int) -> Point:
    """Map one model screenshot pixel to a target-local point (no origin added)."""

    if (
        type(x) is bool
        or type(y) is bool
        or not (0 <= x < geometry.image_width and 0 <= y < geometry.image_height)
    ):
        raise OutOfBounds(
            f"coordinate ({x}, {y}) is outside the "
            f"{geometry.image_width}x{geometry.image_height} screenshot"
        )
    local_x = (x * geometry.frame_width / geometry.image_width) / geometry.scale
    local_y = (y * geometry.frame_height / geometry.image_height) / geometry.scale
    return (local_x, local_y)


def to_model(geometry: ScreenGeometry, point: Point) -> tuple[int, int]:
    """Map one target-local point back to a clamped model screenshot pixel."""

    local_x, local_y = point
    model_x = local_x * geometry.scale * geometry.image_width / geometry.frame_width
    model_y = local_y * geometry.scale * geometry.image_height / geometry.frame_height
    return (
        round(min(max(model_x, 0.0), geometry.image_width - 1)),
        round(min(max(model_y, 0.0), geometry.image_height - 1)),
    )


def region_to_frame_box(
    geometry: ScreenGeometry, region: Sequence[int]
) -> tuple[int, int, int, int]:
    """Map a model ``[x1, y1, x2, y2]`` zoom region to physical frame pixel bounds."""

    if len(region) != 4 or any(type(value) is not int for value in region):
        raise OutOfBounds("zoom region must contain four integers [x1, y1, x2, y2]")
    x1, y1, x2, y2 = region
    if not (
        0 <= x1 < x2 <= geometry.image_width
        and 0 <= y1 < y2 <= geometry.image_height
    ):
        raise OutOfBounds(
            f"region ({x1}, {y1}, {x2}, {y2}) is outside the "
            f"{geometry.image_width}x{geometry.image_height} screenshot"
        )
    fx1 = max(
        0,
        min(
            geometry.frame_width - 1,
            math.floor(x1 * geometry.frame_width / geometry.image_width),
        ),
    )
    fy1 = max(
        0,
        min(
            geometry.frame_height - 1,
            math.floor(y1 * geometry.frame_height / geometry.image_height),
        ),
    )
    fx2 = max(
        fx1 + 1,
        min(
            geometry.frame_width,
            math.ceil(x2 * geometry.frame_width / geometry.image_width),
        ),
    )
    fy2 = max(
        fy1 + 1,
        min(
            geometry.frame_height,
            math.ceil(y2 * geometry.frame_height / geometry.image_height),
        ),
    )
    return (fx1, fy1, fx2, fy2)


__all__ = [
    "MAX_LONG_EDGE",
    "MAX_PIXELS",
    "OutOfBounds",
    "ScreenGeometry",
    "fit",
    "region_to_frame_box",
    "to_local",
    "to_model",
]
