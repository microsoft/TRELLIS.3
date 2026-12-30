"""Deterministic spatial grids, validation and feature/position packing."""
from numbers import Real
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from ..utils.image_utils import cover_crop_mapping


DINO_IMAGE_SIZES = tuple(range(512, 2048 + 1, 256))


DINO_PATCH_SIZE = 16


_RNG_TYPES = (np.random.Generator, np.random.RandomState)


def _positive_integer(value, name: str) -> int:
    if isinstance(value, torch.Tensor) and value.ndim == 0:
        value = value.item()
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value <= 0
        or int(value) != value
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def select_dino_image_size(latent_resolution, patch_size=16, rng=None) -> int:
    """Select 512..2048 in steps of 256 using the raw image/patch/latent ratio.

    With an RNG, sample uniformly from sizes whose ratio is in [0.5, 2].
    Without one, choose the legal ratio closest to one (smaller size on ties).
    Resolutions outside the supported range saturate at the nearest end size.
    The raw grid is not rounded, including for non-divisor patch sizes.
    """
    resolution = _positive_integer(latent_resolution, "latent_resolution")
    patch_size = _positive_integer(patch_size, "patch_size")
    if rng is not None and not isinstance(rng, _RNG_TYPES):
        raise TypeError("rng must be a NumPy Generator or RandomState, or None")
    grids = np.asarray(DINO_IMAGE_SIZES, dtype=np.float64) / patch_size
    legal = [
        size for size, grid in zip(DINO_IMAGE_SIZES, grids)
        if 0.5 * resolution <= grid <= 2.0 * resolution
    ]
    if not legal:
        return DINO_IMAGE_SIZES[0] if grids[0] > 2.0 * resolution else DINO_IMAGE_SIZES[-1]
    if rng is not None:
        return int(rng.choice(legal))
    return min(legal, key=lambda size: abs(size / patch_size - resolution))


def pool_spatial_positions(
    positions: torch.Tensor,
    mask: torch.Tensor,
    *,
    crop: Optional[Sequence[float]] = None,
    grid_size: Union[int, Tuple[int, int]],
    image_size: Optional[Tuple[int, int]] = None,
    continuous_crop: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Crop/pad an HWC world-position image, then mask-weighted AREA pool.

    Pool directly from the original rendered pixels to the DINO patch grid;
    never resize to an intermediate appearance-image resolution. ``crop`` uses
    PIL's exclusive-right/bottom bounding box and zero-padding convention.
    ``image_size`` expands the required crop to cover the output H/W ratio;
    integrate native pixel footprints into patches and exclude out-of-source pixels.
    Partially occupied patches are valid and average only valid foreground.
    ``continuous_crop`` enables exact fractional pixel-footprint integration for
    affine-mapped native crops; it cannot be combined with ``image_size``.
    Returned row-major tensors have shapes [grid_h * grid_w, 3] and [N].
    """
    if not isinstance(positions, torch.Tensor) or positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("positions must be a floating [H,W,3] tensor")
    if not positions.is_floating_point() or min(positions.shape[:2]) < 1:
        raise ValueError("positions must be a nonempty floating [H,W,3] tensor")
    if not isinstance(mask, torch.Tensor) or mask.shape != positions.shape[:2] or mask.dtype != torch.bool:
        raise ValueError("mask must be a boolean [H,W] tensor matching positions")
    if mask.device != positions.device:
        raise ValueError("positions and mask must be on the same device")
    if isinstance(grid_size, (tuple, list)):
        if len(grid_size) != 2:
            raise ValueError("grid_size must be an integer or (height, width)")
        size = tuple(_positive_integer(value, "grid_size") for value in grid_size)
    else:
        side = _positive_integer(grid_size, "grid_size")
        size = (side, side)
    height, width = positions.shape[:2]
    crop = (0, 0, width, height) if crop is None else tuple(crop)
    if not isinstance(continuous_crop, bool):
        raise ValueError("continuous_crop must be boolean")
    if continuous_crop:
        if image_size is not None:
            raise ValueError("continuous_crop cannot be combined with image_size")
        if len(crop) != 4 or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                                 or not np.isfinite(value) for value in crop):
            raise ValueError("Continuous crop must contain four finite pixel coordinates")
        x0, y0, x1, y1 = map(float, crop)
    else:
        if len(crop) != 4 or any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer)) for value in crop
        ):
            raise ValueError("crop must contain four integer pixel coordinates")
        x0, y0, x1, y1 = map(int, crop)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("crop must have positive width and height")

    # NaN * 0 is still NaN: clear invalid coordinates before weighted pooling.
    valid = mask & torch.isfinite(positions).all(-1)
    points = positions.float()
    channels = torch.cat([
        torch.where(valid[..., None], points, 0).permute(2, 0, 1),
        valid.float().unsqueeze(0),
    ], dim=0)
    if continuous_crop or image_size is not None:
        if continuous_crop:
            row_edges = torch.arange(size[0] + 1, device=points.device, dtype=torch.float64)
            row_edges = row_edges * ((y1 - y0) / size[0]) + y0
            column_edges = torch.arange(size[1] + 1, device=points.device, dtype=torch.float64)
            column_edges = column_edges * ((x1 - x0) / size[1]) + x0
        else:
            output_h, output_w = (_positive_integer(value, "image_size") for value in image_size)
            scale, (offset_x, offset_y), _crop = cover_crop_mapping(
                (height, width), (output_h, output_w), crop,
            )
            row_edges = (torch.arange(size[0] + 1, device=points.device, dtype=torch.float32)
                         * (output_h / size[0]) - offset_y) / scale
            column_edges = (torch.arange(size[1] + 1, device=points.device, dtype=torch.float32)
                            * (output_w / size[1]) - offset_x) / scale

        def overlap_weights(edges, source_extent):
            if continuous_crop:
                # Boundary roundoff must not turn a zero-area foreground pixel into a valid patch.
                tolerance = 8 * torch.finfo(edges.dtype).eps * edges.abs().clamp_min(source_extent)
                edges = torch.where((edges - edges.round()).abs() <= tolerance, edges.round(), edges)
            low = edges[:-1, None]
            high = edges[1:, None]
            pixel = torch.arange(source_extent, device=points.device, dtype=edges.dtype)[None, :]
            return (torch.minimum(high, pixel + 1) - torch.maximum(low, pixel)).clamp_min(0).to(channels.dtype)

        rows = overlap_weights(row_edges, height)
        columns = overlap_weights(column_edges, width)
        pooled = torch.matmul(torch.matmul(rows, channels), columns.T)
        weights = pooled[3].reshape(-1)
        pooled_positions = pooled[:3].flatten(1).T / torch.where(weights > 0, weights, 1)[:, None]
        pooled_mask = (weights > 0) & torch.isfinite(pooled_positions).all(-1)
        return torch.where(pooled_mask[:, None], pooled_positions, 0), pooled_mask
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, width), min(y1, height)
    if sx0 >= sx1 or sy0 >= sy1:
        channels = channels.new_zeros((4, y1 - y0, x1 - x0))
    else:
        channels = F.pad(
            channels[:, sy0:sy1, sx0:sx1],
            (sx0 - x0, x1 - sx1, sy0 - y0, y1 - sy1),
        )
    pooled = F.interpolate(channels.unsqueeze(0), size=size, mode="area")[0]
    weights = pooled[3].reshape(-1)
    pooled_positions = pooled[:3].flatten(1).T / weights.clamp_min(1e-12)[:, None]
    pooled_mask = (weights > 0) & torch.isfinite(pooled_positions).all(-1)
    return torch.where(pooled_mask[:, None], pooled_positions, 0), pooled_mask


def _validate_image_positions(
    positions: Optional[Sequence[Any]],
    masks: Optional[Sequence[Any]],
    metadata: Sequence[Mapping[str, Any]],
    features: Optional[Sequence[Optional[torch.Tensor]]] = None,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]]]:
    """Validate already-augmented raw patch grids; never resample or add points.

    CLS/register tokens belong only to the feature tensor. Positions may arrive
    flattened or as a grid and are returned flattened, with invalid entries zeroed.
    """
    count = len(metadata)
    if positions is None and masks is None:
        positions, masks = [None] * count, [None] * count
    if (
        not isinstance(positions, (list, tuple))
        or not isinstance(masks, (list, tuple))
        or len(positions) != count
        or len(masks) != count
    ):
        raise ValueError("Spatial positions and masks must be lists aligned with ALL interleaved images")
    if features is not None and len(features) != count:
        raise ValueError("DINO features and image metadata must have matching image counts")
    result_positions, result_masks = [], []
    for index, (position, mask, meta) in enumerate(zip(positions, masks, metadata)):
        grid = meta.get("grid_size")
        if (
            not isinstance(grid, (list, tuple)) or len(grid) != 2
            or any(isinstance(v, bool) or int(v) != v or int(v) <= 0 for v in grid)
        ):
            raise ValueError("DINO metadata grid_size must contain two positive integers")
        height, width = (int(v) for v in grid)
        prefix = meta.get("prefix_tokens", 0)
        if isinstance(prefix, bool) or int(prefix) != prefix or int(prefix) < 0:
            raise ValueError("DINO metadata prefix_tokens must be a nonnegative integer")
        prefix = int(prefix)
        if meta.get("pack_size", 1) != 1:
            raise ValueError("Spatial image positions require the raw DINO patch grid (pack_size=1)")
        if "patch_tokens_only" in meta:
            expected_prefix = 0 if meta["patch_tokens_only"] else int(meta.get("original_prefix_tokens", prefix))
            if prefix != expected_prefix:
                raise ValueError("DINO metadata prefix alignment disagrees with patch_tokens_only")
        if features is not None:
            feature = features[index]
            if feature is None:
                if position is not None or mask is not None:
                    raise ValueError("Registered spatial images require DINO features")
            elif feature.ndim != 2 or feature.shape[0] != prefix + height * width:
                raise ValueError("DINO feature tokens do not match grid_size plus CLS/register prefix")
        if position is None and mask is None:
            result_positions.append(None)
            result_masks.append(None)
            continue
        if position is None or mask is None:
            raise ValueError("Each spatial image needs both positions and a position mask, or two Nones")
        position = torch.as_tensor(position, dtype=torch.float32)
        mask = torch.as_tensor(mask, device=position.device)
        if tuple(position.shape) not in ((height * width, 3), (height, width, 3)):
            raise ValueError("Spatial image positions must match the raw DINO patch grid, excluding prefix tokens")
        if tuple(mask.shape) != tuple(position.shape[:-1]):
            raise ValueError("Spatial image position mask shape must match positions")
        if mask.dtype != torch.bool and not bool(((mask == 0) | (mask == 1)).all()):
            raise ValueError("Spatial image position masks must contain only finite boolean values")
        position = position.reshape(-1, 3)
        mask = mask.reshape(-1).bool()
        if not bool(torch.isfinite(position[mask]).all()):
            raise ValueError("Valid spatial image positions must be finite")
        result_positions.append(torch.where(mask[:, None], position, 0).contiguous())
        result_masks.append(mask.contiguous())
    return result_positions, result_masks


def pack_spatial_dino_condition(
    output: Any, sample_index: int, *, feature_dim: int,
) -> Dict[str, Any]:
    """Pack spatial patches into explicit tensors, including absent/empty lanes."""
    features = output.spatial_image_features[sample_index]
    metadata = output.spatial_image_feature_metadata[sample_index]
    reference = output.global_context[sample_index]
    context_parts, point_parts = [], []
    if features is not None:
        positions, masks = _validate_image_positions(
            output.image_positions[sample_index], output.image_position_masks[sample_index],
            metadata, features,
        )
        for feature, meta, points, mask in zip(features, metadata, positions, masks):
            if points is not None:
                context_parts.append(feature[int(meta.get("prefix_tokens", 0)):][mask])
                point_parts.append(points[mask])
    return {
        "spatial_dino_context": torch.cat(context_parts, dim=0).contiguous() if context_parts
        else reference.new_empty((0, feature_dim)),
        "spatial_points": torch.cat(point_parts, dim=0).contiguous() if point_parts
        else reference.new_empty((0, 3), dtype=torch.float32),
    }
