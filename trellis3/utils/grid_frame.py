"""Isotropic training grids. Geometry and camera coordinates remain in world space."""

from dataclasses import dataclass
from functools import cache
import itertools
import math

import numpy as np
import torch


@dataclass(frozen=True)
class GridFrame:
    shape: tuple
    origin: tuple
    pitch: float

    def __post_init__(self):
        if len(self.shape) != 3 or any(int(n) != n or n < 1 for n in self.shape):
            raise ValueError('Grid shape requires three positive integers')
        if len(self.origin) != 3 or not np.isfinite(self.origin).all():
            raise ValueError('Grid origin requires three finite values')
        if not math.isfinite(self.pitch) or self.pitch <= 0:
            raise ValueError('Grid pitch must be finite and positive')

    @classmethod
    def legacy(cls, resolution):
        return cls((int(resolution),) * 3, (-0.5,) * 3, 1.0 / int(resolution))

    @classmethod
    def from_dict(cls, value):
        return cls(tuple(value['shape']), tuple(value['origin']), float(value['pitch']))

    def as_dict(self):
        return dict(shape=self.shape, origin=self.origin, pitch=self.pitch)

    def centers(self, coords, block_size=1):
        return coords.new_tensor(self.origin, dtype=torch.float32) + (
            coords.float() + 0.5
        ) * (self.pitch / block_size)

    def coordinates(self, points):
        return (points - points.new_tensor(self.origin)) / self.pitch


@dataclass(frozen=True)
class DenseGridAugmentation:
    probability: float = 0.5
    max_aspect_ratio: float = 2.0
    max_grid_cells: int = 262144
    max_axis_size: int = 128

    def __post_init__(self):
        if not math.isfinite(self.probability) or not 0 <= self.probability <= 1:
            raise ValueError('dense_grid_augmentation.probability must be in [0,1]')
        if not math.isfinite(self.max_aspect_ratio) or not 1 < self.max_aspect_ratio <= 2:
            raise ValueError('dense_grid_augmentation.max_aspect_ratio must be in (1,2]')
        for name in ('max_grid_cells', 'max_axis_size'):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value < 2:
                raise ValueError(f'dense_grid_augmentation.{name} must be an integer >=2')

    def sample(self, rng):
        # Zero probability, like an absent policy, consumes no RNG.
        return self.probability > 0 and float(rng.random()) < self.probability

    def sample_axis_ratios(self, rng):
        """Log-uniform weights within the configured ratio limit."""
        weights = np.exp(rng.uniform(0.0, math.log(self.max_aspect_ratio), size=3))
        return tuple(float(value) for value in weights / weights.min())

    def sample_request(self, rng):
        if not self.sample(rng):
            return None
        return {
            "axis_ratios": self.sample_axis_ratios(rng),
            "max_aspect_ratio": self.max_aspect_ratio, "max_grid_cells": self.max_grid_cells,
            "max_axis_size": self.max_axis_size,
        }


def fit_grid(shape, lower, upper, margin_tokens=0):
    shape = np.asarray(shape, dtype=np.int64)
    lower, upper = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    available = shape - 2 * float(margin_tokens)
    if np.any(available <= 0) or np.any(upper < lower):
        raise ValueError('Grid must have room for the complete target and its halo')
    pitch = float(np.max((upper - lower) / available))
    if not math.isfinite(pitch) or pitch <= 0:
        raise ValueError('Cannot fit a degenerate or nonfinite target')
    # One representable step protects the terminal boundary against roundoff.
    pitch = float(np.nextafter(pitch, math.inf))
    origin = (lower + upper - shape * pitch) * 0.5
    return GridFrame(tuple(int(n) for n in shape), tuple(float(x) for x in origin), pitch)


def _validate_axis_ratios(axis_ratios, policy):
    ratios = np.asarray(axis_ratios, dtype=np.float64)
    if ratios.shape != (3,) or not np.isfinite(ratios).all() or np.any(ratios <= 0):
        raise ValueError('Dense grid axis_ratios require three finite positive values')
    ratios = ratios / ratios.min()
    if ratios.max() > policy.max_aspect_ratio + 1e-12:
        raise ValueError('Dense grid axis_ratios exceed max_aspect_ratio')
    return ratios


def _rounded_ratio_shapes(axis_ratios, scalar, policy, radius=1):
    """A small integer neighbourhood around one scalar multiple of the ratios."""
    ratios = _validate_axis_ratios(axis_ratios, policy)
    ideal = ratios * float(scalar)
    options = [
        range(max(1, math.floor(value) - radius), math.ceil(value) + radius + 1)
        for value in ideal
    ]
    for shape in itertools.product(*options):
        if (
            max(shape) <= policy.max_axis_size
            and max(shape) <= min(shape) * policy.max_aspect_ratio + 1e-12
        ):
            yield tuple(int(value) for value in shape)


def _ratio_error(shape, axis_ratios):
    shape_log = np.log(np.asarray(shape, dtype=np.float64))
    ratio_log = np.log(np.asarray(axis_ratios, dtype=np.float64))
    delta = shape_log - ratio_log
    delta -= delta.mean()
    return float(np.square(delta).sum())


def ratio_dense_shape(nominal, axis_ratios, policy):
    """Round only near the sampled ratio's nominal-volume scalar.

    Floor/ceil combinations form the complete neighbourhood. Candidates
    within five percent of the nearest token-count error are ranked by ratio
    fidelity first, then by token error. This prevents an exact factorization
    from repeatedly erasing the sampled proportions while keeping the count
    close to the scheduled budget.
    """
    nominal = int(nominal)
    if nominal < 1 or nominal > policy.max_grid_cells:
        raise ValueError('Nominal dense tokens exceed the explicit grid resource limit')
    ratios = _validate_axis_ratios(axis_ratios, policy)
    scalar = (nominal / float(np.prod(ratios))) ** (1.0 / 3.0)
    candidates = {
        shape for shape in _rounded_ratio_shapes(ratios, scalar, policy, radius=0)
        if math.prod(shape) <= policy.max_grid_cells
    }
    if not candidates:
        raise ValueError('No ratio-shaped grid fits the explicit grid resource limits')
    best_count_error = min(abs(math.prod(shape) - nominal) for shape in candidates)
    count_slack = max(1, math.ceil(0.05 * nominal))
    candidates = {
        shape for shape in candidates
        if abs(math.prod(shape) - nominal) <= best_count_error + count_slack
    }
    return min(
        candidates,
        key=lambda shape: (_ratio_error(shape, ratios), abs(math.prod(shape) - nominal), shape),
    )


def partition_frame_region(coords, frame, region, region_record):
    """Share planned token-space membership, retaining arbitrary world-space frames."""
    from .completion_regions import (
        partition_box_token_offsets, partition_region_points,
    )

    margin = region_record['selection_margin_tokens']
    faces = region_record.get('context_faces')
    target_shape = region_record['region'].get('grid_target_shape')
    if region.kind == 'box' and target_shape is not None:
        target_shape = np.asarray(target_shape, dtype=np.float64)
        if (
            target_shape.shape != (3,) or not np.isfinite(target_shape).all()
            or np.any(target_shape < 1) or np.any(target_shape != np.floor(target_shape))
        ):
            raise ValueError('grid_target_shape requires three positive integers')
        # Metadata alone is not sufficient: callers may supply a different frame
        # or edit the box. Only the exact planner construction licenses token space.
        if (
            np.array_equal(region.half_extents, target_shape * frame.pitch * 0.5)
            and np.array_equal(
                frame.origin,
                region.cube_center - np.asarray(frame.shape) * frame.pitch * 0.5,
            )
        ):
            offset = coords.double() + 0.5 - coords.new_tensor(frame.shape, dtype=torch.float64) / 2
            half_shape = torch.as_tensor(target_shape, device=coords.device) / 2
            return partition_box_token_offsets(offset, half_shape, margin, faces)
    points = (coords.double() + 0.5) * frame.pitch + coords.new_tensor(
        frame.origin, dtype=torch.float64,
    )
    return partition_region_points(points, region, 1 / frame.pitch, margin, faces)


def frame_partition_counts(frame, region_record):
    """Count with the same grid membership path used by the field producer."""
    from .completion_regions import restore_region

    geometry = region_record['region']
    if geometry['kind'] not in ('cube', 'box'):
        raise ValueError('Completion grid augmentation requires a box region')
    region = restore_region(
        geometry, region_record['reference_extent'], allow_box=True,
    )
    lengths = tuple(int(value) for value in frame.shape)
    count = math.prod(lengths)
    target_count = context_count = 0
    for start in range(0, count, 262144):
        linear = torch.arange(start, min(start + 262144, count))
        coords = torch.stack((
            linear // (lengths[1] * lengths[2]),
            linear // lengths[2] % lengths[1],
            linear % lengths[2],
        ), dim=-1)
        target, context = partition_frame_region(coords, frame, region, region_record)
        target_count += int(target.sum())
        context_count += int(context.sum())
    return target_count, context_count


def _box_record(center, target_shape, pitch, reference_extent):
    from .completion_regions import Region

    box = Region.box(
        np.asarray(center, dtype=np.float64),
        np.asarray(target_shape, dtype=np.float64) * float(pitch) * 0.5,
        float(reference_extent),
    ).to_dict()
    box['grid_target_shape'] = list(target_shape)
    return box


def plan_completion_grid(region_record, nominal, policy, axis_ratios, latent_resolution):
    """Choose a ratio-shaped target box near the target+selected-context budget.

    Pitch and center are invariant. A monotone scalar search locates the budget
    scale, then only the floor/ceiling neighbourhood around that sampled ratio is
    considered; an unrelated exact-volume cuboid cannot win. Repeated shapes
    share one partition count within this invocation.
    """
    if int(nominal) < 1 or int(nominal) > policy.max_grid_cells:
        raise ValueError('Nominal completion tokens exceed the explicit grid resource limit')
    geometry = region_record['region']
    if geometry['kind'] != 'cube':
        raise ValueError('Completion grid augmentation requires a cube region')
    ratios = _validate_axis_ratios(axis_ratios, policy)
    pitch = 1.0 / int(latent_resolution)
    margin = float(region_record['selection_margin_tokens'])
    padding = max(0, math.floor(margin + 0.5 + 1e-12))
    center = np.asarray(geometry['center'], dtype=np.float64)

    @cache
    def evaluate(shape):
        frame_shape = tuple(value + 2 * padding for value in shape)
        if max(frame_shape) > policy.max_axis_size or math.prod(frame_shape) > policy.max_grid_cells:
            return None
        origin = center - np.asarray(frame_shape) * pitch * 0.5
        frame = GridFrame(frame_shape, tuple(float(value) for value in origin), pitch)
        box = _box_record(center, shape, pitch, region_record['reference_extent'])
        augmented = {**region_record, 'region': box}
        target, context = frame_partition_counts(frame, augmented)
        return frame, target, context, box

    low = 1.0 / ratios.min()
    high = policy.max_axis_size / ratios.max()
    scalars = [low, high, (nominal / float(np.prod(ratios))) ** (1.0 / 3.0)]
    for _ in range(32):
        middle = (low + high) * 0.5
        scalars.append(middle)
        shape = tuple(max(1, int(round(value * middle))) for value in ratios)
        result = evaluate(shape)
        actual = math.inf if result is None else result[1] + result[2]
        if actual < nominal:
            low = middle
        else:
            high = middle
    candidates = {}
    for scalar in scalars[-5:] + [low, high, scalars[2]]:
        for shape in _rounded_ratio_shapes(ratios, scalar, policy, radius=0):
            result = evaluate(shape)
            if result is not None and result[1]:
                candidates[shape] = result
    if not candidates:
        raise ValueError('No completion grid fits target+halo within explicit grid resource limits')
    best_count_error = min(
        abs(result[1] + result[2] - nominal) for result in candidates.values()
    )
    count_slack = max(1, math.ceil(0.05 * nominal))
    finalists = [
        value for value, result in candidates.items()
        if abs(result[1] + result[2] - nominal) <= best_count_error + count_slack
    ]
    shape = min(finalists, key=lambda value: (
        _ratio_error(value, ratios),
        abs(candidates[value][1] + candidates[value][2] - nominal),
        value,
    ))
    return candidates[shape]


def spatial_grid_tensors(grid_frames, resolutions, device):
    """Optional metadata adapter; no model parameters or checkpoint changes."""
    if grid_frames is None:
        origins = torch.full((len(resolutions), 3), -0.5, device=device)
        pitches = resolutions.float().reciprocal()
    else:
        if len(grid_frames) != len(resolutions):
            raise ValueError('Grid frame count must match the sample batch')
        explicit = [(i, GridFrame.from_dict(f)) for i, f in enumerate(grid_frames) if f is not None]
        legacy = resolutions[[i for i, f in enumerate(grid_frames) if f is None]]
        if bool(torch.isnan(legacy).any()):
            raise ValueError('cannot convert float NaN to integer')
        if bool(torch.isinf(legacy).any()):
            raise OverflowError('cannot convert float infinity to integer')
        legacy = legacy.trunc() if legacy.is_floating_point() else legacy
        if bool((legacy == 0).any()):
            raise ZeroDivisionError('float division by zero')
        if bool((legacy < 1).any()):
            raise ValueError('Grid shape requires three positive integers')
        origins = torch.full((len(resolutions), 3), -0.5, device=device, dtype=torch.float32)
        # Match legacy int(resolution) and Python's double-precision division
        # without extracting a device scalar for every legacy sample.
        pitches = resolutions.to(device=device, dtype=torch.float64).trunc().reciprocal().float()
        if explicit:
            indices, frames = zip(*explicit)
            origins[list(indices)] = torch.tensor([f.origin for f in frames], device=device, dtype=torch.float32)
            pitches[list(indices)] = torch.tensor([f.pitch for f in frames], device=device, dtype=torch.float32)
    return origins, pitches
