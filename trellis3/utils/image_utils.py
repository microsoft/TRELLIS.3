"""Shared native-image mappings for encoder pixels and spatial observations."""

import math
from typing import Optional, Sequence, Tuple

from PIL import Image


def clipped_crop_box(box, image_size, *, padding=0.):
    """Expand LTRB bounds by real context only, clipped to source (width, height)."""
    if (len(box) != 4 or any(not math.isfinite(v) for v in box)
            or box[2] <= box[0] or box[3] <= box[1]
            or len(image_size) != 2 or any(v <= 0 or int(v) != v for v in image_size)
            or not math.isfinite(padding) or padding < 0):
        raise ValueError("Expected nonempty crop, positive source dimensions and nonnegative padding")
    width, height = image_size
    dx, dy = (box[2] - box[0]) * padding, (box[3] - box[1]) * padding
    result = (max(0, math.floor(box[0] - dx)), max(0, math.floor(box[1] - dy)),
              min(width, math.ceil(box[2] + dx)), min(height, math.ceil(box[3] + dy)))
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError("Crop has no intersection with the source image")
    return tuple(int(v) for v in result)


def rectangular_image_size(image_size, longest_side, *, multiple=32):
    """Return (width, height), preserving aspect up to encoder patch-grid rounding."""
    if (len(image_size) != 2 or any(not math.isfinite(v) or v <= 0 for v in image_size)
            or multiple <= 0 or int(multiple) != multiple
            or longest_side < multiple or longest_side % multiple):
        raise ValueError("Expected positive image dimensions and a patch-aligned longest side")
    scale = longest_side / max(image_size)
    return tuple(max(multiple, int(round(v * scale / multiple)) * multiple) for v in image_size)


def cover_crop_mapping(
    source_size: Sequence[int], output_size: Sequence[int],
    crop: Optional[Sequence[float]] = None,
) -> Tuple[float, Tuple[float, float], Tuple[float, float, float, float]]:
    """Expand a required native crop to the output ratio without trimming or stretching.

    Return scale, native-to-output offset, and fractional source crop (LTRB).
    Expanded pixels must be sampled from the native image, not a precropped input.
    """
    if len(source_size) != 2 or len(output_size) != 2:
        raise ValueError("Image sizes must contain height and width")
    if any(not math.isfinite(value) or value <= 0 for value in (*source_size, *output_size)):
        raise ValueError("Image dimensions must be finite and positive")
    source_h, source_w = source_size
    height, width = output_size
    required = (0, 0, source_w, source_h) if crop is None else tuple(crop)
    if (len(required) != 4 or any(not math.isfinite(value) for value in required)
            or required[2] <= required[0] or required[3] <= required[1]):
        raise ValueError("Required crop must contain finite left/top/right/bottom with positive area")
    x0, y0, x1, y1 = required
    scale = min(width / (x1 - x0), height / (y1 - y0))
    crop_w, crop_h = width / scale, height / scale
    left, top = (x0 + x1 - crop_w) / 2, (y0 + y1 - crop_h) / 2
    return scale, (-left * scale, -top * scale), (left, top, left + crop_w, top + crop_h)


def fit_image(
    image: Image.Image, size: Tuple[int, int], crop: Optional[Sequence[float]] = None,
) -> Image.Image:
    """Sample native pixels from a crop expanded to cover the required region."""
    height, width = size
    scale, (offset_x, offset_y), _crop = cover_crop_mapping(
        (image.height, image.width), size, crop,
    )
    source = image.convert("RGB")
    affine = (1 / scale, 0, -offset_x / scale, 0, 1 / scale, -offset_y / scale)
    if scale < 1:
        # Affine interpolation alone does not antialias reductions. Prefilter
        # at the output scale, then compensate integer rounding per axis.
        source = source.resize(
            (max(1, math.ceil(image.width * scale)), max(1, math.ceil(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
        map_x = source.width / (image.width * scale)
        map_y = source.height / (image.height * scale)
        affine = (map_x, 0, -offset_x * map_x, 0, map_y, -offset_y * map_y)
    return source.transform(
        (width, height), Image.Transform.AFFINE, affine,
        resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0),
    )

