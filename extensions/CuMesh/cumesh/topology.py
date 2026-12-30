"""Native primal-voxel topology extraction using endpoint lines and vertex QEM.

The only extraction path is CUDA/CUB. Python validates configuration and borrows
SparseTensor storage; the explicit CPU reference is never a fallback.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math


@dataclass(frozen=True)
class TopologyConfig:
    noise_sigma: float = .01
    band: float = 2.5
    voxel_center_distance: float = 1.
    line_rms_floor: float = .05
    line_rms_sigma: float = 2.2
    angle_degrees: float = 8.
    line_distance_floor: float = .25
    line_distance_sigma: float = 10.
    max_gap: float = 2.5
    qem_rcond: float = 1e-6
    grid_shape: tuple[int, int, int] = (1024, 1024, 1024)
    block_size: int = 16
    batch_count: int = 1
    feature_mean: tuple[float, ...] = (0., 0., 0.)
    feature_std: tuple[float, ...] = (1., 1., 1.)
    output_origin: tuple[float, float, float] = (0., 0., 0.)
    output_scale: float = 1.
    hash_load_factor: float = .5
    max_workspace_bytes: int = 4 * 1024**3
    max_rounds: int = 256
    max_support_entries: int = 64_000_000

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        unknown = set(values) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown voxel27 topology parameters: {sorted(unknown)}")
        for name in ("grid_shape", "feature_mean", "feature_std", "output_origin"):
            if name in values:
                values[name] = tuple(values[name])
        return cls(**values)

    def __post_init__(self):
        if len(self.grid_shape) != 3 or any(type(value) is not int or not 0 < value < 2**31 for value in self.grid_shape):
            raise ValueError("grid_shape requires three positive integers")
        for name in ("block_size", "batch_count", "max_workspace_bytes", "max_rounds", "max_support_entries"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if math.prod(self.grid_shape) * self.batch_count >= 2**63 or self.block_size**3 >= 2**31:
            raise ValueError("grid or block size exceeds native index capacity")
        for name in ("feature_mean", "feature_std"):
            values = getattr(self, name)
            if len(values) not in (3, 6) or any(
                isinstance(value, bool) or not math.isfinite(value)
                for value in values
            ):
                raise ValueError(f"{name} requires three or six finite numbers")
        if len(self.feature_mean) != len(self.feature_std):
            raise ValueError("feature_mean and feature_std require matching channels")
        if len(self.output_origin) != 3 or any(
            isinstance(value, bool) or not math.isfinite(value)
            for value in self.output_origin
        ):
            raise ValueError("output_origin requires three finite numbers")
        if min(self.feature_std) <= 0:
            raise ValueError("feature_std must be positive")
        for name in ("noise_sigma", "band", "voxel_center_distance", "line_rms_floor", "line_rms_sigma",
                     "angle_degrees", "line_distance_floor", "line_distance_sigma", "max_gap",
                     "qem_rcond", "output_scale", "hash_load_factor"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if value < 0 or (name != "noise_sigma" and value == 0):
                raise ValueError(f"{name} must be {'nonnegative' if name == 'noise_sigma' else 'positive'}")
        if self.angle_degrees >= 90:
            raise ValueError("angle_degrees must be below 90")
        if not 0 < self.qem_rcond < 1 or not 0 < self.hash_load_factor <= .75:
            raise ValueError("qem_rcond must be in (0,1) and hash_load_factor in (0,.75]")


def _cuda_backend():
    override = globals().get("_native_backend")
    if override is None:
        try:
            from . import _C
        except ImportError as error:
            raise RuntimeError("Build CuMesh before extracting topology") from error
        override = _C
    if not hasattr(override, "topology_extract"):
        raise RuntimeError("Rebuild CuMesh: the installed extension lacks the voxel27 topology kernels")
    return override


def extract(sparse_tensor, *, config=None):
    """Return a shared-vertex graph and triangle candidates from native kernels.

    Input coords are CUDA contiguous int32 [Nb,4], ordered (batch,block_x,block_y,
    block_z); features are contiguous FP32/FP16/BF16 with either three edge
    channels or six vertex-plus-edge channels per voxel. Six-channel extraction
    reads the final three edge channels. Only coords/feats are read from the
    supplied object. Missing neighbors remain absent, and an incomplete
    neighborhood can fit a line with >=4 band samples.

    Vertex positions minimize incident edge-line quadrics. A fragment creates a
    graph edge only with exactly two adjacent vertex components; faces are
    nondegenerate graph three-cycles, not a general manifold/occupancy guarantee.

    The result is a dict containing CUDA vertices, edges, faces and diagnostics.
    Geometry positions use (centered_voxel + output_origin) * output_scale.
    Coordinate indices stay uncentered and scalar fit diagnostics use voxel
    units. Thresholds, neighborhood evidence and QEM ranks remain available.
    Capacity exhaustion and nonconvergence raise rather than returning a partial
    success. Legacy axis/triangle-solver settings are intentionally unsupported.
    """
    if config is None:
        config = TopologyConfig()
    if not isinstance(config, TopologyConfig):
        raise TypeError("config must be TopologyConfig")
    return _cuda_backend().topology_extract(sparse_tensor.coords, sparse_tensor.feats, asdict(config))


__all__ = ["TopologyConfig", "extract"]
