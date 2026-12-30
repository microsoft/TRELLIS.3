"""Self-contained constrained Gauss-Newton normal unbaking.

This module does not import the production unbake solver. It performs adaptive
subdivision, normal-map sampling, matrix-free Direct L1/SD/damping
Gauss-Newton solves, and per-vertex local projection in this file.
"""
from __future__ import annotations

import contextlib
import math
import os
import time
from typing import Callable, Optional, Sequence, Tuple

import torch

from .cumesh import CuMesh


__all__ = [
    "ALGORITHM_ID",
    "FINAL_GN_CONFIG",
    "RAW_DIAGNOSTIC_SCHEMA_VERSION",
    "unbake_normals",
]


ALGORITHM_ID = "local_clamped_gn_l1_v2"
RAW_DIAGNOSTIC_SCHEMA_VERSION = 1
_PROFILE_ENABLED = os.environ.get("TRELLIS_UNBAKE_GN_PROFILE") == "1"
_RAW_ANGLE_THRESHOLDS = (5.0, 10.0, 20.0, 30.0, 45.0, 60.0)
_RAW_ANGLE_BIN_WIDTH_DEG = 0.1
_RAW_LOG_AREA_BIN_WIDTH = 0.01
FINAL_GN_CONFIG = {
    "backend": "cuda_components",
    "diagnostics_mode": "compact",
    "pn_subdivide": True,
    "displacement_weight": 1e4,
    "normal_weight": 1.0,
    "normal_loss": "l1",
    "normal_l1_epsilon": 1e-3,
    "symmetric_dirichlet_weight": 0.01,
    "damping_weight": 1.0,
    "boundary_damping_multiplier": 4.0,
    "pcg_tolerance": 1e-4,
    "pcg_iterations": 32,
    "gn_iterations": 8,
    "max_step_normal_degrees": 30.0,
    "step_area_ratio_min": 0.7,
    "step_area_ratio_max": 1.3,
    "input_area_ratio_min": 0.5,
    "input_area_ratio_max": 2.0,
    "input_normal_dot_min": 0.05,
    "input_constraint_min_area_fraction": 2e-10,
    "local_projection_rounds": 16,
    "projection_residual_policy": "local_freeze_closure",
    "projection_freeze_rounds": 16,
    "projection_closure_rounds": 16,
    "face_bisection_steps": 8,
    "local_boundary_fraction": 0.995,
    "local_fallback_shrink": 0.5,
    "energy_backtracks": 16,
    "energy_rtol": 1e-6,
    "min_vertex_step": 1e-6,
    "area_ratio_tolerance": 2e-3,
    "step_normal_dot_tolerance": 1e-6,
}


def _profile_region(name: str):
    if _PROFILE_ENABLED:
        return torch.autograd.profiler.record_function(name)
    return contextlib.nullcontext()


def _lazy_import_nvdiffrast():
    try:
        import nvdiffrast.torch as dr
    except ImportError as error:  # pragma: no cover - environment dependent
        raise ImportError(
            "unbake_gn requires nvdiffrast when normal_maps are provided"
        ) from error
    return dr


def _face_target_normals(corner_normals: torch.Tensor) -> torch.Tensor:
    summed = corner_normals.sum(dim=1)
    return summed / summed.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _face_geometry(
    vertices: torch.Tensor,
    faces: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    triangles = vertices[faces]
    edge_1 = triangles[:, 1] - triangles[:, 0]
    edge_2 = triangles[:, 2] - triangles[:, 0]
    area_vector = torch.cross(edge_1, edge_2, dim=-1)
    double_area = area_vector.norm(dim=-1)
    valid = torch.isfinite(double_area) & double_area.gt(1e-20)
    normals = area_vector / double_area.clamp_min(1e-30).unsqueeze(-1)
    normals = torch.where(valid.unsqueeze(-1), normals, torch.zeros_like(normals))
    return normals, 0.5 * double_area, edge_1, edge_2


def _face_areas(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    return _face_geometry(vertices, faces)[1]


def _quantile_1d(values: torch.Tensor, probability: float) -> float:
    values = values.reshape(-1)
    if values.numel() == 0:
        return float("nan")
    rank = float(probability) * max(values.numel() - 1, 0)
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    lower_value = torch.kthvalue(values, lower + 1).values
    if lower == upper:
        return float(lower_value)
    upper_value = torch.kthvalue(values, upper + 1).values
    return float(lower_value + (rank - lower) * (upper_value - lower_value))


def _weighted_histogram_quantiles(
    values: torch.Tensor,
    weights: torch.Tensor,
    probabilities: Sequence[float],
    *,
    lower: float,
    upper: float,
    bin_width: float,
) -> list[float]:
    if values.numel() == 0:
        return [float("nan")] * len(probabilities)
    bin_count = int(math.ceil((float(upper) - float(lower)) / float(bin_width)))
    indices = torch.floor((values - float(lower)) / float(bin_width)).long()
    indices = indices.clamp(0, bin_count - 1)
    histogram = torch.bincount(indices, weights=weights, minlength=bin_count)
    cumulative = histogram.cumsum(0)
    total = cumulative[-1]
    result = []
    for probability in probabilities:
        target = total * float(probability)
        index = int(torch.searchsorted(cumulative, target, right=False))
        result.append(float(lower) + (index + 0.5) * float(bin_width))
    return result


def _angle_degrees(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    dot = (left * right).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(dot))


def _weighted_angle_summary(
    prefix: str,
    angles: torch.Tensor,
    linear_areas: torch.Tensor,
    valid: torch.Tensor,
    total_linear_area: torch.Tensor,
) -> dict[str, object]:
    values = angles[valid]
    weights = linear_areas[valid]
    valid_weight = weights.sum()
    result: dict[str, object] = {
        f"{prefix}_valid_face_count": int(valid.sum()),
        f"{prefix}_valid_linear_area_fraction": float(
            valid_weight / total_linear_area.clamp_min(1e-30)
        ),
    }
    if values.numel() == 0 or float(valid_weight) <= 0.0:
        for statistic in ("mean", "rms", "p50", "p95", "p99", "max"):
            result[f"{prefix}_{statistic}"] = float("nan")
        for threshold in _RAW_ANGLE_THRESHOLDS:
            result[f"{prefix}_gt_{int(threshold)}_deg_area_fraction"] = float("nan")
        return result
    result.update({
        f"{prefix}_mean": float((weights * values).sum() / valid_weight),
        f"{prefix}_rms": float(
            torch.sqrt((weights * values.square()).sum() / valid_weight)
        ),
        f"{prefix}_max": float(values.max()),
    })
    quantiles = _weighted_histogram_quantiles(
        values,
        weights,
        (0.50, 0.95, 0.99),
        lower=0.0,
        upper=180.0,
        bin_width=_RAW_ANGLE_BIN_WIDTH_DEG,
    )
    for name, value in zip(("p50", "p95", "p99"), quantiles):
        result[f"{prefix}_{name}"] = value
    for threshold in _RAW_ANGLE_THRESHOLDS:
        result[f"{prefix}_gt_{int(threshold)}_deg_area_fraction"] = float(
            weights[values > threshold].sum() / valid_weight
        )
    return result


def _compute_raw_diagnostics(
    output_vertices: torch.Tensor,
    faces: torch.Tensor,
    linear_reference_triangles: torch.Tensor,
    target_normals: torch.Tensor,
    parent_normals: torch.Tensor,
    edge_threshold: float,
) -> dict[str, object]:
    faces = faces.long()
    vertex_ids = faces.reshape(-1)
    linear_reference_vertices = torch.zeros_like(output_vertices)
    linear_reference_vertices.index_add_(
        0, vertex_ids, linear_reference_triangles.reshape(-1, 3)
    )
    vertex_counts = torch.bincount(
        vertex_ids, minlength=output_vertices.shape[0]
    )
    referenced_vertices = vertex_counts > 0
    linear_reference_vertices[referenced_vertices] /= vertex_counts[
        referenced_vertices
    ].to(output_vertices.dtype).unsqueeze(-1)
    displacement = (output_vertices - linear_reference_vertices).norm(dim=-1)
    nonfinite_displacement = referenced_vertices & ~torch.isfinite(displacement)
    finite_displacement = referenced_vertices & torch.isfinite(displacement)
    finite_values = displacement[finite_displacement]
    result: dict[str, object] = {
        "raw_diagnostic_schema_version": RAW_DIAGNOSTIC_SCHEMA_VERSION,
        "raw_diagnostic_length_units": "normalized_asset_coordinates",
        "raw_diagnostic_face_weighting": "linear_reference_area",
        "raw_normal_quantile_bin_width_deg": _RAW_ANGLE_BIN_WIDTH_DEG,
        "raw_log_area_quantile_bin_width": _RAW_LOG_AREA_BIN_WIDTH,
        "raw_referenced_vertex_count": int(referenced_vertices.sum()),
        "raw_nonfinite_vertex_count": int(nonfinite_displacement.sum()),
        "raw_nonfinite_vertex_fraction": float(
            nonfinite_displacement.sum()
            / referenced_vertices.sum().clamp_min(1)
        ) if referenced_vertices.numel() else 0.0,
        "raw_unreferenced_vertex_count": int((~referenced_vertices).sum()),
        "raw_linear_displacement_count": int(finite_values.numel()),
    }
    if finite_values.numel():
        result.update({
            "raw_linear_displacement_mean": float(finite_values.mean()),
            "raw_linear_displacement_rms": float(
                torch.sqrt(finite_values.square().mean())
            ),
            "raw_linear_displacement_p50": _quantile_1d(finite_values, 0.50),
            "raw_linear_displacement_p95": _quantile_1d(finite_values, 0.95),
            "raw_linear_displacement_p99": _quantile_1d(finite_values, 0.99),
            "raw_linear_displacement_max": float(finite_values.max()),
        })
        normalized = finite_values / float(edge_threshold)
        result.update({
            "raw_linear_displacement_over_edge_threshold_p95": _quantile_1d(
                normalized, 0.95
            ),
            "raw_linear_displacement_over_edge_threshold_p99": _quantile_1d(
                normalized, 0.99
            ),
            "raw_linear_displacement_over_edge_threshold_max": float(
                normalized.max()
            ),
        })
    else:
        for name in ("mean", "rms", "p50", "p95", "p99", "max"):
            result[f"raw_linear_displacement_{name}"] = float("nan")
        for name in ("p95", "p99", "max"):
            result[f"raw_linear_displacement_over_edge_threshold_{name}"] = (
                float("nan")
            )

    linear_edge_1 = (
        linear_reference_triangles[:, 1] - linear_reference_triangles[:, 0]
    )
    linear_edge_2 = (
        linear_reference_triangles[:, 2] - linear_reference_triangles[:, 0]
    )
    linear_cross = torch.cross(linear_edge_1, linear_edge_2, dim=-1)
    linear_double_area = linear_cross.norm(dim=-1)
    linear_valid = torch.isfinite(linear_double_area) & linear_double_area.gt(1e-20)
    linear_normals = (
        linear_cross / linear_double_area.clamp_min(1e-30).unsqueeze(-1)
    )
    linear_normals = torch.where(
        linear_valid.unsqueeze(-1), linear_normals, torch.zeros_like(linear_normals)
    )
    linear_areas = 0.5 * linear_double_area
    output_normals, output_areas, _, _ = _face_geometry(output_vertices, faces)
    output_valid = torch.isfinite(output_areas) & output_areas.gt(1e-20)
    target_valid = (
        torch.isfinite(target_normals).all(dim=-1)
        & target_normals.norm(dim=-1).gt(1e-20)
    )
    parent_valid = (
        torch.isfinite(parent_normals).all(dim=-1)
        & parent_normals.norm(dim=-1).gt(1e-20)
    )
    total_linear_area = linear_areas[linear_valid].sum()
    finite_linear_area = linear_areas[torch.isfinite(linear_areas)].sum()
    result.update({
        "raw_face_count": int(faces.shape[0]),
        "raw_invalid_linear_face_count": int((~linear_valid).sum()),
        "raw_invalid_output_face_count": int((~output_valid).sum()),
        "raw_invalid_linear_area_fraction": float(
            linear_areas[~linear_valid & torch.isfinite(linear_areas)].sum()
            / finite_linear_area.clamp_min(1e-30)
        ),
        "raw_surface_area_ratio": float(
            output_areas[output_valid].sum() / total_linear_area.clamp_min(1e-30)
        ),
    })

    target_offset_valid = linear_valid & target_valid
    output_offset_valid = linear_valid & output_valid
    target_error_valid = output_valid & target_valid & linear_valid
    target_offset = _angle_degrees(linear_normals, target_normals)
    output_offset = _angle_degrees(linear_normals, output_normals)
    target_error = _angle_degrees(output_normals, target_normals)
    result.update(_weighted_angle_summary(
        "raw_solver_target_normal_offset_deg",
        target_offset,
        linear_areas,
        target_offset_valid,
        total_linear_area,
    ))
    result.update(_weighted_angle_summary(
        "raw_output_normal_offset_deg",
        output_offset,
        linear_areas,
        output_offset_valid,
        total_linear_area,
    ))
    result.update(_weighted_angle_summary(
        "raw_solver_target_normal_error_deg",
        target_error,
        linear_areas,
        target_error_valid,
        total_linear_area,
    ))

    eligible = target_error_valid & target_offset.gt(1.0)
    eligible_area = linear_areas[eligible].sum()
    result.update({
        "raw_solver_target_recovery_eligible_face_count": int(eligible.sum()),
        "raw_solver_target_recovery_eligible_area_fraction": float(
            eligible_area / total_linear_area.clamp_min(1e-30)
        ),
    })
    if bool(eligible.any()) and float(eligible_area) > 0.0:
        recovery = 1.0 - target_error[eligible] / target_offset[eligible].clamp_min(1e-6)
        eligible_weights = linear_areas[eligible]
        result.update({
            "raw_solver_target_recovery_gt_50pct_area_fraction": float(
                eligible_weights[recovery > 0.50].sum() / eligible_area
            ),
            "raw_solver_target_recovery_gt_80pct_area_fraction": float(
                eligible_weights[recovery > 0.80].sum() / eligible_area
            ),
        })
    else:
        result.update({
            "raw_solver_target_recovery_gt_50pct_area_fraction": float("nan"),
            "raw_solver_target_recovery_gt_80pct_area_fraction": float("nan"),
        })

    area_valid = linear_valid & output_valid
    area_ratio = output_areas[area_valid] / linear_areas[area_valid]
    area_weights = linear_areas[area_valid]
    area_weight = area_weights.sum()
    result.update({
        "raw_source_child_area_ratio_valid_face_count": int(area_valid.sum()),
        "raw_source_child_area_ratio_min": (
            float(area_ratio.min()) if area_ratio.numel() else float("nan")
        ),
        "raw_source_child_area_ratio_max": (
            float(area_ratio.max()) if area_ratio.numel() else float("nan")
        ),
    })
    if area_ratio.numel() and float(area_weight) > 0.0:
        log_ratio = torch.log10(area_ratio.clamp_min(1e-30))
        quantiles = _weighted_histogram_quantiles(
            log_ratio,
            area_weights,
            (0.01, 0.05, 0.50, 0.95, 0.99),
            lower=-8.0,
            upper=8.0,
            bin_width=_RAW_LOG_AREA_BIN_WIDTH,
        )
        for name, value in zip(("p01", "p05", "p50", "p95", "p99"), quantiles):
            result[f"raw_source_child_area_ratio_{name}"] = 10.0 ** value
        result.update({
            "raw_source_child_area_ratio_lt_0p5_area_fraction": float(
                area_weights[area_ratio < 0.5].sum() / area_weight
            ),
            "raw_source_child_area_ratio_gt_2_area_fraction": float(
                area_weights[area_ratio > 2.0].sum() / area_weight
            ),
        })
    else:
        for name in ("p01", "p05", "p50", "p95", "p99"):
            result[f"raw_source_child_area_ratio_{name}"] = float("nan")
        result.update({
            "raw_source_child_area_ratio_lt_0p5_area_fraction": float("nan"),
            "raw_source_child_area_ratio_gt_2_area_fraction": float("nan"),
        })

    parent_dot = (output_normals * parent_normals).sum(dim=-1).clamp(-1.0, 1.0)
    parent_face_valid = output_valid & parent_valid
    parent_values = parent_dot[parent_face_valid]
    parent_weights = output_areas[parent_face_valid]
    parent_area = parent_weights.sum()
    severe_floor = math.cos(math.radians(150.0))
    result.update({
        "raw_parent_normal_dot_min": (
            float(parent_values.min()) if parent_values.numel() else float("nan")
        ),
        "raw_parent_flip_face_fraction": float(
            (parent_values < 0.0).float().mean()
        ) if parent_values.numel() else float("nan"),
        "raw_parent_flip_area_fraction": float(
            parent_weights[parent_values < 0.0].sum() / parent_area.clamp_min(1e-30)
        ),
        "raw_parent_severe_flip_face_fraction": float(
            (parent_values < severe_floor).float().mean()
        ) if parent_values.numel() else float("nan"),
        "raw_parent_severe_flip_area_fraction": float(
            parent_weights[parent_values < severe_floor].sum()
            / parent_area.clamp_min(1e-30)
        ),
    })
    if parent_values.numel() and float(parent_area) > 0.0:
        dot_quantiles = _weighted_histogram_quantiles(
            parent_values,
            parent_weights,
            (0.01, 0.05, 0.50),
            lower=-1.0,
            upper=1.0,
            bin_width=0.001,
        )
        for name, value in zip(("p01", "p05", "p50"), dot_quantiles):
            result[f"raw_parent_normal_dot_{name}"] = value
    else:
        for name in ("p01", "p05", "p50"):
            result[f"raw_parent_normal_dot_{name}"] = float("nan")
    return result


def _compute_face_tbn(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    uvs: torch.Tensor,
    corner_normals: torch.Tensor,
    epsilon: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    triangles = vertices[faces]
    edge_1 = triangles[:, 1] - triangles[:, 0]
    edge_2 = triangles[:, 2] - triangles[:, 0]
    uv_edge_1 = uvs[:, 1] - uvs[:, 0]
    uv_edge_2 = uvs[:, 2] - uvs[:, 0]
    determinant = (
        uv_edge_1[:, 0] * uv_edge_2[:, 1]
        - uv_edge_1[:, 1] * uv_edge_2[:, 0]
    )
    safe_determinant = torch.where(
        determinant.abs().lt(epsilon), torch.ones_like(determinant), determinant
    )
    inverse = safe_determinant.reciprocal()
    tangent_raw = inverse.unsqueeze(-1) * (
        uv_edge_2[:, 1:2] * edge_1 - uv_edge_1[:, 1:2] * edge_2
    )
    bitangent_raw = inverse.unsqueeze(-1) * (
        -uv_edge_2[:, 0:1] * edge_1 + uv_edge_1[:, 0:1] * edge_2
    )
    normal = _face_target_normals(corner_normals)
    tangent = tangent_raw - (
        tangent_raw * normal
    ).sum(dim=-1, keepdim=True) * normal
    tangent_norm = tangent.norm(dim=-1, keepdim=True)
    tangent_valid = tangent_norm.squeeze(-1).gt(epsilon)
    tangent = tangent / tangent_norm.clamp_min(epsilon)
    bitangent = torch.cross(normal, tangent, dim=-1)
    sign = (bitangent * bitangent_raw).sum(dim=-1).sign()
    sign = torch.where(sign.eq(0), torch.ones_like(sign), sign)
    bitangent = bitangent * sign.unsqueeze(-1)
    return (
        torch.stack((tangent, bitangent, normal), dim=-1),
        determinant.abs().ge(epsilon) & tangent_valid,
    )


def _sequence_value(values, index: int, default):
    if values is None or index >= len(values):
        return default
    value = values[index]
    if torch.is_tensor(value) and value.numel() == 1:
        return value.item()
    return value


def _mirror_repeat_uv(uv: torch.Tensor) -> torch.Tensor:
    period = torch.remainder(uv, 2.0)
    return 1.0 - torch.abs(1.0 - period)


def _sample_normal_maps_per_face(
    normal_maps: Sequence[Optional[torch.Tensor]],
    material_ids: torch.Tensor,
    uvs: torch.Tensor,
    *,
    encoding: str,
    y_flip: bool,
    boundary_mode: str,
    normal_scales: Optional[Sequence[float]],
    filter_modes: Optional[Sequence[str]],
    boundary_modes: Optional[Sequence[str]],
    mirror_uvs: Optional[Sequence[bool]],
    max_mip_level: Optional[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    if encoding not in ("snorm", "unorm"):
        raise ValueError(f"unsupported normal-map encoding {encoding!r}")
    dr = _lazy_import_nvdiffrast()
    face_count = uvs.shape[0]
    sampled_normals = torch.zeros(
        face_count, 3, device=uvs.device, dtype=uvs.dtype
    )
    valid = torch.zeros(face_count, device=uvs.device, dtype=torch.bool)
    material_ids = material_ids.long().reshape(-1)
    y_sign = (
        torch.tensor([1.0, -1.0, 1.0], device=uvs.device, dtype=uvs.dtype)
        if y_flip else None
    )
    for material, texture in enumerate(normal_maps):
        if texture is None or not torch.is_tensor(texture) or texture.numel() == 0:
            continue
        indices = (material_ids == material).nonzero(as_tuple=False).reshape(-1)
        if indices.numel() == 0:
            continue
        material_uvs = uvs.index_select(0, indices)
        centroids = material_uvs.mean(dim=1)
        if bool(_sequence_value(mirror_uvs, material, False)):
            centroids = _mirror_repeat_uv(centroids)
        uv_edge_1 = material_uvs[:, 1] - material_uvs[:, 0]
        uv_edge_2 = material_uvs[:, 2] - material_uvs[:, 0]
        derivatives = torch.stack(
            (
                uv_edge_1[:, 0], uv_edge_1[:, 1],
                uv_edge_2[:, 0], uv_edge_2[:, 1],
            ),
            dim=-1,
        )
        query_count = centroids.shape[0]
        query_height = int(math.ceil(math.sqrt(query_count)))
        query_width = int(math.ceil(query_count / query_height))
        padding = query_height * query_width - query_count
        if padding:
            centroids = torch.cat((centroids, centroids.new_zeros(padding, 2)))
            derivatives = torch.cat(
                (derivatives, derivatives.new_zeros(padding, 4))
            )
        uv_query = centroids.view(1, query_height, query_width, 2).contiguous()
        derivative_query = derivatives.view(
            1, query_height, query_width, 4
        ).contiguous()
        filter_mode = str(
            _sequence_value(filter_modes, material, "linear-mipmap-linear")
        )
        texture_arguments = {}
        if "mipmap" in filter_mode:
            texture_arguments["uv_da"] = derivative_query
            texture_arguments["max_mip_level"] = max_mip_level
        values = dr.texture(
            texture.to(dtype=uvs.dtype).unsqueeze(0).contiguous(),
            uv_query,
            filter_mode=filter_mode,
            boundary_mode=str(
                _sequence_value(boundary_modes, material, boundary_mode)
            ),
            **texture_arguments,
        ).view(-1, 3)[:query_count]
        if encoding == "unorm":
            values = values * 2.0 - 1.0
        if y_sign is not None:
            values = values * y_sign
        scale = float(_sequence_value(normal_scales, material, 1.0))
        if abs(scale - 1.0) >= 1e-8:
            values = torch.cat((values[:, :2] * scale, values[:, 2:]), dim=-1)
        values = values / values.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled_normals.index_copy_(0, indices, values)
        valid.index_fill_(0, indices, True)
    return sampled_normals, valid


def _target_normals_from_maps(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    uvs: torch.Tensor,
    corner_normals: torch.Tensor,
    material_ids: torch.Tensor,
    normal_maps: Sequence[Optional[torch.Tensor]],
    *,
    space: str,
    encoding: str,
    y_flip: bool,
    boundary_mode: str,
    normal_scales: Optional[Sequence[float]],
    filter_modes: Optional[Sequence[str]],
    boundary_modes: Optional[Sequence[str]],
    mirror_uvs: Optional[Sequence[bool]],
    max_mip_level: Optional[int],
) -> torch.Tensor:
    fallback = _face_target_normals(corner_normals)
    sampled, sampled_valid = _sample_normal_maps_per_face(
        normal_maps,
        material_ids,
        uvs,
        encoding=encoding,
        y_flip=y_flip,
        boundary_mode=boundary_mode,
        normal_scales=normal_scales if space == "tangent" else None,
        filter_modes=filter_modes,
        boundary_modes=boundary_modes,
        mirror_uvs=mirror_uvs,
        max_mip_level=max_mip_level,
    )
    if space == "tangent":
        tbn, tbn_valid = _compute_face_tbn(
            vertices, faces, uvs, corner_normals
        )
        world = (tbn @ sampled.unsqueeze(-1)).squeeze(-1)
        valid = sampled_valid & tbn_valid
    elif space == "object":
        world = sampled
        valid = sampled_valid
    else:
        raise ValueError(f"unsupported normal-map space {space!r}")
    world = world / world.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.where(valid.unsqueeze(-1), world, fallback)


def _face_symmetric_dirichlet_energy(
    reference: torch.Tensor,
    current: torch.Tensor,
) -> torch.Tensor:
    reference_x, shear, reference_y, valid = _face_sd_reference_frame(
        reference
    )
    current_edge_1 = current[:, 1] - current[:, 0]
    current_edge_2 = current[:, 2] - current[:, 0]
    jacobian_0 = current_edge_1 / reference_x.unsqueeze(-1)
    jacobian_1 = (
        current_edge_2 - jacobian_0 * shear.unsqueeze(-1)
    ) / reference_y.unsqueeze(-1)
    c00 = jacobian_0.square().sum(dim=-1)
    c01 = (jacobian_0 * jacobian_1).sum(dim=-1)
    c11 = jacobian_1.square().sum(dim=-1)
    trace = c00 + c11
    determinant = (c00 * c11 - c01.square()).clamp_min(1e-12)
    energy = (trace + trace / determinant - 4.0).clamp_min(0.0)
    return torch.where(valid, energy, torch.zeros_like(energy))


def _face_sd_reference_frame(
    reference: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    reference_edge_1 = reference[:, 1] - reference[:, 0]
    reference_edge_2 = reference[:, 2] - reference[:, 0]
    reference_x_raw = reference_edge_1.norm(dim=-1)
    x_valid = torch.isfinite(reference_x_raw) & reference_x_raw.gt(1e-20)
    reference_x_frame = torch.where(
        x_valid, reference_x_raw, torch.ones_like(reference_x_raw)
    )
    reference_u = reference_edge_1 / reference_x_frame.unsqueeze(-1)
    shear_raw = (reference_edge_2 * reference_u).sum(dim=-1)
    reference_y_squared = (
        reference_edge_2.square().sum(dim=-1) - shear_raw.square()
    ).clamp_min(0.0)
    valid = (
        x_valid & torch.isfinite(reference_y_squared)
        & reference_y_squared.gt(1e-40)
    )
    reference_x = torch.where(
        valid, reference_x_raw, torch.ones_like(reference_x_raw)
    )
    shear = torch.where(valid, shear_raw, torch.zeros_like(shear_raw))
    reference_y = torch.where(
        valid,
        reference_y_squared.clamp_min(1e-40).sqrt(),
        torch.ones_like(reference_y_squared),
    )
    return reference_x, shear, reference_y, valid


def _direct_normal_energy(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    target_normals: torch.Tensor,
    face_weights: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    normals, areas, _, _ = _face_geometry(vertices, faces)
    valid = torch.isfinite(areas) & areas.gt(1e-20)
    residual_squared = (normals - target_normals).square().sum(dim=-1)
    energy = face_weights * (
        (residual_squared + float(epsilon) ** 2).sqrt()
        - float(epsilon)
    )
    return torch.where(valid, energy, torch.zeros_like(energy)).sum()


def _face_reference_gradients(
    reference: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    edge_1 = reference[:, 1] - reference[:, 0]
    edge_2 = reference[:, 2] - reference[:, 0]
    reference_x = edge_1.norm(dim=-1)
    reference_u = edge_1 / reference_x.clamp_min(1e-30).unsqueeze(-1)
    shear = (edge_2 * reference_u).sum(dim=-1)
    reference_y = (
        edge_2.square().sum(dim=-1) - shear.square()
    ).clamp_min(0.0).sqrt()
    valid = (
        torch.isfinite(reference_x) & torch.isfinite(reference_y)
        & reference_x.gt(1e-20) & reference_y.gt(1e-20)
    )
    inverse_x = torch.where(
        valid, reference_x.reciprocal(), torch.zeros_like(reference_x)
    )
    inverse_y = torch.where(
        valid, reference_y.reciprocal(), torch.zeros_like(reference_y)
    )
    gradient_1 = torch.stack(
        (inverse_x, -shear * inverse_x * inverse_y), dim=-1
    )
    gradient_2 = torch.stack(
        (torch.zeros_like(inverse_y), inverse_y), dim=-1
    )
    return torch.stack((-gradient_1 - gradient_2, gradient_1, gradient_2), dim=1), valid


def _spectral_matrix_2x2(
    matrix: torch.Tensor,
    eigenvalue_min: torch.Tensor,
    eigenvalue_max: torch.Tensor,
    value_min: torch.Tensor,
    value_max: torch.Tensor,
) -> torch.Tensor:
    difference = eigenvalue_max - eigenvalue_min
    scale = (eigenvalue_max + eigenvalue_min).clamp_min(1e-30)
    distinct = difference.gt(1e-6 * scale)
    slope = (value_max - value_min) / difference.clamp_min(1e-30)
    intercept = value_min - slope * eigenvalue_min
    mean = 0.5 * (value_min + value_max)
    slope = torch.where(distinct, slope, torch.zeros_like(slope))
    intercept = torch.where(distinct, intercept, mean)
    identity = torch.eye(2, device=matrix.device, dtype=matrix.dtype)
    return slope.view(-1, 1, 1) * matrix + intercept.view(-1, 1, 1) * identity


def _symmetric_dirichlet_local_step(
    reference: torch.Tensor,
    current: torch.Tensor,
    weight: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    gradients, valid = _face_reference_gradients(reference)
    jacobian = torch.bmm(current.transpose(1, 2), gradients)
    covariance = torch.bmm(jacobian.transpose(1, 2), jacobian)
    c00 = covariance[:, 0, 0]
    c01 = covariance[:, 0, 1]
    c11 = covariance[:, 1, 1]
    trace = c00 + c11
    discriminant = (
        (c00 - c11).square() + 4.0 * c01.square()
    ).clamp_min(0.0).sqrt()
    eigenvalue_min = (0.5 * (trace - discriminant)).clamp_min(1e-6)
    eigenvalue_max = (0.5 * (trace + discriminant)).clamp_min(1e-6)
    sigma_min = eigenvalue_min.sqrt()
    sigma_max = eigenvalue_max.sqrt()

    def spectral_weight(sigma: torch.Tensor) -> torch.Tensor:
        inverse = sigma.reciprocal()
        return 2.0 * (
            1.0 + inverse + inverse.square() + inverse.pow(3)
        )

    metric = float(weight) * _spectral_matrix_2x2(
        covariance,
        eigenvalue_min,
        eigenvalue_max,
        spectral_weight(sigma_min).clamp_max(1e6),
        spectral_weight(sigma_max).clamp_max(1e6),
    )
    metric = torch.where(
        valid.view(-1, 1, 1), metric, torch.zeros_like(metric)
    )
    return gradients, metric.detach()


def _symmetric_dirichlet_local_step_cuda(
    reference: torch.Tensor,
    current: torch.Tensor,
    weight: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    from . import _C

    gradients, valid = _face_reference_gradients(reference)
    metric = _C.unbake_gn_sd_metric_cuda(
        current.contiguous(),
        gradients.contiguous(),
        valid.contiguous(),
        float(weight),
    )
    return gradients, metric.detach()


def _normal_gn_hessian_apply(
    direction: torch.Tensor,
    metric: torch.Tensor,
    faces: torch.Tensor,
    edge_1: torch.Tensor,
    edge_2: torch.Tensor,
    normal: torch.Tensor,
    double_area: torch.Tensor,
    face_weights: torch.Tensor,
    metric_is_identity: bool,
) -> torch.Tensor:
    displacement = (
        direction if metric_is_identity
        else (metric @ direction.unsqueeze(-1)).squeeze(-1)
    )
    face_displacement = displacement[faces]
    delta_edge_1 = face_displacement[:, 1] - face_displacement[:, 0]
    delta_edge_2 = face_displacement[:, 2] - face_displacement[:, 0]
    delta_area_vector = (
        torch.cross(delta_edge_1, edge_2, dim=-1)
        + torch.cross(edge_1, delta_edge_2, dim=-1)
    )
    delta_normal = delta_area_vector - normal * (
        normal * delta_area_vector
    ).sum(dim=-1, keepdim=True)
    delta_normal = delta_normal / double_area.clamp_min(1e-30).unsqueeze(-1)
    adjoint = face_weights.unsqueeze(-1) * delta_normal
    adjoint = adjoint - normal * (normal * adjoint).sum(dim=-1, keepdim=True)
    adjoint = adjoint / double_area.clamp_min(1e-30).unsqueeze(-1)
    gradient_1 = torch.cross(edge_2, adjoint, dim=-1)
    gradient_2 = torch.cross(adjoint, edge_1, dim=-1)
    face_gradient = torch.stack(
        (-gradient_1 - gradient_2, gradient_1, gradient_2), dim=1
    )
    valid = torch.isfinite(double_area) & double_area.gt(1e-20)
    face_gradient = torch.where(
        valid.view(-1, 1, 1), face_gradient, torch.zeros_like(face_gradient)
    )
    vertex_gradient = torch.zeros_like(displacement)
    vertex_gradient.index_add_(
        0, faces.reshape(-1), face_gradient.reshape(-1, 3)
    )
    return (
        vertex_gradient if metric_is_identity
        else (metric @ vertex_gradient.unsqueeze(-1)).squeeze(-1)
    )


def _sd_hessian_apply(
    direction: torch.Tensor,
    metric: torch.Tensor,
    faces: torch.Tensor,
    gradients: torch.Tensor,
    sd_metric: torch.Tensor,
    face_area: torch.Tensor,
    metric_is_identity: bool,
) -> torch.Tensor:
    displacement = (
        direction if metric_is_identity
        else (metric @ direction.unsqueeze(-1)).squeeze(-1)
    )
    jacobian = torch.bmm(
        displacement[faces].transpose(1, 2), gradients
    )
    weighted = torch.bmm(jacobian, sd_metric)
    face_gradient = torch.bmm(
        gradients, weighted.transpose(1, 2)
    ) * face_area.view(-1, 1, 1)
    vertex_gradient = torch.zeros_like(displacement)
    vertex_gradient.index_add_(
        0, faces.reshape(-1), face_gradient.reshape(-1, 3)
    )
    return (
        vertex_gradient if metric_is_identity
        else (metric @ vertex_gradient.unsqueeze(-1)).squeeze(-1)
    )


def _direct_hessian_apply(
    direction: torch.Tensor,
    metric: torch.Tensor,
    faces: torch.Tensor,
    edge_1: torch.Tensor,
    edge_2: torch.Tensor,
    normal: torch.Tensor,
    double_area: torch.Tensor,
    normal_weights: torch.Tensor,
    gradients: torch.Tensor,
    sd_metric: torch.Tensor,
    face_area: torch.Tensor,
    damping_weights: torch.Tensor,
    tikhonov: float,
    metric_is_identity: bool,
) -> torch.Tensor:
    result = _normal_gn_hessian_apply(
        direction, metric, faces, edge_1, edge_2, normal,
        double_area, normal_weights, metric_is_identity,
    )
    result = result + _sd_hessian_apply(
        direction, metric, faces, gradients, sd_metric,
        face_area, metric_is_identity,
    )
    displacement = (
        direction if metric_is_identity
        else (metric @ direction.unsqueeze(-1)).squeeze(-1)
    )
    damping = 2.0 * damping_weights.unsqueeze(-1) * displacement
    if not metric_is_identity:
        damping = (metric @ damping.unsqueeze(-1)).squeeze(-1)
    return result + damping + float(tikhonov) * direction


_compiled_direct_hessian = None


def _get_direct_hessian(enable_compile: bool):
    global _compiled_direct_hessian
    if not enable_compile:
        return _direct_hessian_apply
    if _compiled_direct_hessian is None:
        try:
            _compiled_direct_hessian = torch.compile(
                _direct_hessian_apply, dynamic=True
            )
        except Exception:  # pragma: no cover - backend dependent
            _compiled_direct_hessian = _direct_hessian_apply
    return _compiled_direct_hessian


def _current_face_terms(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    target_normals: torch.Tensor,
    face_weights: torch.Tensor,
    epsilon: float,
    backend: str,
):
    if backend == "cuda_components":
        from . import _C

        return _C.unbake_gn_face_terms_cuda(
            vertices,
            faces,
            target_normals,
            face_weights,
            float(epsilon),
        )
    normal, area, edge_1, edge_2 = _face_geometry(vertices, faces)
    double_area = 2.0 * area
    residual_squared = (normal - target_normals).square().sum(dim=-1)
    valid = torch.isfinite(area) & area.gt(1e-20)
    robust_norm = (
        residual_squared + float(epsilon) ** 2
    ).sqrt()
    gn_weights = torch.where(
        valid,
        face_weights / robust_norm.clamp_min(1e-30),
        torch.zeros_like(face_weights),
    )
    energy = torch.where(
        valid,
        face_weights * (robust_norm - float(epsilon)),
        torch.zeros_like(face_weights),
    )
    return edge_1, edge_2, normal, double_area, gn_weights, energy, valid


def _direct_inverse_diagonal(
    faces: torch.Tensor,
    edge_1: torch.Tensor,
    edge_2: torch.Tensor,
    double_area: torch.Tensor,
    normal_gn_weights: torch.Tensor,
    gradients: torch.Tensor,
    sd_metric: torch.Tensor,
    face_area: torch.Tensor,
    damping_weights: torch.Tensor,
    tikhonov: float,
) -> torch.Tensor:
    normal_scale = (
        normal_gn_weights
        * (
            edge_1.square().sum(dim=-1)
            + edge_2.square().sum(dim=-1)
        )
        / double_area.square().clamp_min(1e-30)
    )
    vertex_diagonal = torch.zeros_like(damping_weights)
    vertex_diagonal.index_add_(
        0, faces.reshape(-1),
        normal_scale[:, None].expand(-1, 3).reshape(-1),
    )
    gradient_metric = torch.bmm(gradients, sd_metric)
    sd_face_diagonal = (
        gradient_metric * gradients
    ).sum(dim=-1) * face_area.unsqueeze(-1)
    vertex_diagonal.index_add_(
        0, faces.reshape(-1), sd_face_diagonal.reshape(-1)
    )
    vertex_diagonal = (
        vertex_diagonal + 2.0 * damping_weights + float(tikhonov)
    ).clamp_min(1e-12)
    return vertex_diagonal.reciprocal()


def _pcg(
    matrix_vector: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    inverse_diagonal: Optional[torch.Tensor],
    tolerance: float,
    max_iterations: int,
    check_every: int = 8,
) -> Tuple[torch.Tensor, dict]:
    solution = torch.zeros_like(rhs)
    residual = rhs.clone()
    rhs_norm = rhs.norm().clamp_min(1.0)
    target = float(tolerance * rhs_norm)
    preconditioned = (
        inverse_diagonal.unsqueeze(-1) * residual
        if inverse_diagonal is not None else residual
    )
    search = preconditioned.clone()
    residual_dot = (residual * preconditioned).sum()
    initial_norm = float(residual.norm())
    info = {
        "n_iter": 0,
        "r_init": initial_norm,
        "r_final": initial_norm,
        "rhs_norm": float(rhs_norm),
        "converged": initial_norm <= target,
    }
    if info["converged"]:
        return solution, info
    safe_solution = solution.clone()
    safe_norm = initial_norm
    for iteration in range(int(max_iterations)):
        matrix_search = matrix_vector(search)
        denominator = (search * matrix_search).sum().clamp_min(1e-30)
        step = residual_dot / denominator
        solution = solution + step * search
        residual = residual - step * matrix_search
        preconditioned = (
            inverse_diagonal.unsqueeze(-1) * residual
            if inverse_diagonal is not None else residual
        )
        new_dot = (residual * preconditioned).sum()
        search = preconditioned + new_dot / residual_dot.clamp_min(1e-30) * search
        residual_dot = new_dot
        if (iteration + 1) % int(check_every) == 0 or iteration + 1 == max_iterations:
            residual_norm = float(residual.norm())
            if not math.isfinite(residual_norm):
                info.update(
                    n_iter=iteration + 1,
                    r_final=safe_norm,
                    status="nonfinite",
                )
                return safe_solution, info
            safe_solution.copy_(solution)
            safe_norm = residual_norm
            if residual_norm <= target:
                info.update(
                    n_iter=iteration + 1,
                    r_final=residual_norm,
                    converged=True,
                )
                return solution, info
    info.update(n_iter=int(max_iterations), r_final=safe_norm)
    return safe_solution, info


def _boundary_vertex_mask(
    edges: torch.Tensor,
    boundary_edge_ids: torch.Tensor,
    vertex_count: int,
) -> torch.Tensor:
    mask = torch.zeros(
        int(vertex_count), device=edges.device, dtype=torch.bool
    )
    if boundary_edge_ids.numel() > 0:
        vertices = torch.unique(
            edges[boundary_edge_ids.long()].reshape(-1)
        )
        mask[vertices] = True
    return mask


def _vertex_damping_weights(
    vertex_dual_area: torch.Tensor,
    boundary_vertex_mask: torch.Tensor,
    displacement_weight: float,
    direct_damping_weight: float,
    boundary_damping_multiplier: float,
) -> torch.Tensor:
    base = (
        float(direct_damping_weight)
        * float(displacement_weight)
        * vertex_dual_area
    )
    return base * torch.where(
        boundary_vertex_mask,
        torch.full_like(base, float(boundary_damping_multiplier)),
        torch.ones_like(base),
    )


def _constraint_state(
    current_vertices: torch.Tensor,
    candidate_vertices: torch.Tensor,
    faces: torch.Tensor,
    input_triangles: torch.Tensor,
    input_normals: Optional[torch.Tensor] = None,
    input_areas: Optional[torch.Tensor] = None,
    *,
    max_step_normal_degrees: float,
    step_area_ratio_min: float,
    step_area_ratio_max: float,
    input_area_ratio_min,
    input_area_ratio_max,
    input_normal_dot_min,
    area_ratio_tolerance: float = 2e-3,
    step_normal_dot_tolerance: float = 1e-6,
) -> dict:
    current_normal, current_area, _, _ = _face_geometry(current_vertices, faces)
    candidate_normal, candidate_area, _, _ = _face_geometry(candidate_vertices, faces)
    if input_normals is None or input_areas is None:
        input_edge_1 = input_triangles[:, 1] - input_triangles[:, 0]
        input_edge_2 = input_triangles[:, 2] - input_triangles[:, 0]
        input_cross = torch.cross(input_edge_1, input_edge_2, dim=-1)
        input_double_area = input_cross.norm(dim=-1)
        input_valid = (
            torch.isfinite(input_double_area) & input_double_area.gt(1e-20)
        )
        input_normal = (
            input_cross / input_double_area.clamp_min(1e-30).unsqueeze(-1)
        )
        input_area = 0.5 * input_double_area
    else:
        input_normal = input_normals
        input_area = input_areas
        input_valid = (
            torch.isfinite(input_area) & input_area.gt(1e-20)
            & torch.isfinite(input_normal).all(dim=-1)
        )
    current_valid = torch.isfinite(current_area) & current_area.gt(1e-20)
    candidate_valid = torch.isfinite(candidate_area) & candidate_area.gt(1e-20)
    protected = current_valid
    step_normal_dot = (candidate_normal * current_normal).sum(dim=-1)
    step_area_ratio = candidate_area / current_area.clamp_min(1e-30)
    input_normal_dot = (candidate_normal * input_normal).sum(dim=-1)
    input_normal_floor = torch.as_tensor(
        input_normal_dot_min,
        device=candidate_normal.device,
        dtype=candidate_normal.dtype,
    )
    input_area_ratio = candidate_area / input_area.clamp_min(1e-30)
    input_area_floor = torch.as_tensor(
        input_area_ratio_min,
        device=candidate_area.device,
        dtype=candidate_area.dtype,
    )
    input_area_ceiling = torch.as_tensor(
        input_area_ratio_max,
        device=candidate_area.device,
        dtype=candidate_area.dtype,
    )
    input_protected = input_valid & (current_valid | candidate_valid)
    normal_floor = math.cos(math.radians(float(max_step_normal_degrees)))
    nonfinite = protected & ~candidate_valid
    step_normal_violation = protected & (
        step_normal_dot.lt(normal_floor - float(step_normal_dot_tolerance))
        | ~torch.isfinite(step_normal_dot)
    )
    step_area_violation = protected & (
        step_area_ratio.lt(
            float(step_area_ratio_min) - float(area_ratio_tolerance)
        )
        | step_area_ratio.gt(
            float(step_area_ratio_max) + float(area_ratio_tolerance)
        )
        | ~torch.isfinite(step_area_ratio)
    )
    input_orientation_violation = input_protected & (
        input_normal_dot.lt(input_normal_floor)
        | ~torch.isfinite(input_normal_dot)
    )
    input_area_violation = input_protected & (
        input_area_ratio.lt(
            input_area_floor - float(area_ratio_tolerance)
        )
        | input_area_ratio.gt(
            input_area_ceiling + float(area_ratio_tolerance)
        )
        | ~torch.isfinite(input_area_ratio)
    )
    violated = (
        nonfinite | step_normal_violation | step_area_violation
        | input_orientation_violation | input_area_violation
    )

    def protected_min(value: torch.Tensor, mask: torch.Tensor, default: float):
        selected = value[mask]
        return float(selected.min()) if selected.numel() else default

    def protected_max(value: torch.Tensor, mask: torch.Tensor, default: float):
        selected = value[mask]
        return float(selected.max()) if selected.numel() else default

    return {
        "violated": violated,
        "nonfinite": nonfinite,
        "step_normal": step_normal_violation,
        "step_area": step_area_violation,
        "input_orientation": input_orientation_violation,
        "input_area": input_area_violation,
        "max_step_normal_deg": math.degrees(math.acos(max(-1.0, min(
            1.0, protected_min(step_normal_dot, protected, 1.0)
        )))),
        "step_area_ratio_min": protected_min(step_area_ratio, protected, 1.0),
        "step_area_ratio_max": protected_max(step_area_ratio, protected, 1.0),
        "input_normal_dot_min": protected_min(
            input_normal_dot, input_protected, 1.0
        ),
        "input_area_ratio_min": protected_min(
            input_area_ratio, input_protected, 1.0
        ),
        "input_area_ratio_max": protected_max(
            input_area_ratio, input_protected, 1.0
        ),
    }


def _face_feasible_at_scale(
    current_triangles: torch.Tensor,
    scaled_displacement: torch.Tensor,
    input_triangles: torch.Tensor,
    input_normals: Optional[torch.Tensor],
    input_areas: Optional[torch.Tensor],
    scale: torch.Tensor,
    *,
    max_step_normal_degrees: float,
    step_area_ratio_min: float,
    step_area_ratio_max: float,
    input_area_ratio_min,
    input_area_ratio_max,
    input_normal_dot_min,
    area_ratio_tolerance: float,
    step_normal_dot_tolerance: float,
) -> torch.Tensor:
    candidate = current_triangles + scale.view(-1, 1, 1) * scaled_displacement

    def geometry(triangles: torch.Tensor):
        cross = torch.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
            dim=-1,
        )
        double_area = cross.norm(dim=-1)
        valid = torch.isfinite(double_area) & double_area.gt(1e-20)
        normal = cross / double_area.clamp_min(1e-30).unsqueeze(-1)
        return normal, 0.5 * double_area, valid

    current_normal, current_area, current_valid = geometry(current_triangles)
    candidate_normal, candidate_area, candidate_valid = geometry(candidate)
    if input_normals is None or input_areas is None:
        input_normal, input_area, input_valid = geometry(input_triangles)
    else:
        input_normal = input_normals
        input_area = input_areas
        input_valid = (
            torch.isfinite(input_area) & input_area.gt(1e-20)
            & torch.isfinite(input_normal).all(dim=-1)
        )
    step_dot = (candidate_normal * current_normal).sum(dim=-1)
    step_area = candidate_area / current_area.clamp_min(1e-30)
    input_dot = (candidate_normal * input_normal).sum(dim=-1)
    input_normal_floor = torch.as_tensor(
        input_normal_dot_min,
        device=candidate_normal.device,
        dtype=candidate_normal.dtype,
    )
    input_area_ratio = candidate_area / input_area.clamp_min(1e-30)
    input_area_floor = torch.as_tensor(
        input_area_ratio_min,
        device=candidate_area.device,
        dtype=candidate_area.dtype,
    )
    input_area_ceiling = torch.as_tensor(
        input_area_ratio_max,
        device=candidate_area.device,
        dtype=candidate_area.dtype,
    )
    return (
        (~current_valid | (
            candidate_valid
            & step_dot.ge(
                math.cos(math.radians(max_step_normal_degrees))
                - float(step_normal_dot_tolerance)
            )
            & step_area.ge(step_area_ratio_min - float(area_ratio_tolerance))
            & step_area.le(step_area_ratio_max + float(area_ratio_tolerance))
        ))
        & (~input_valid | (~current_valid & ~candidate_valid) | (
            candidate_valid
            & input_dot.ge(input_normal_floor)
            & input_area_ratio.ge(
                input_area_floor - float(area_ratio_tolerance)
            )
            & input_area_ratio.le(
                input_area_ceiling + float(area_ratio_tolerance)
            )
        ))
    )


def _scatter_vertex_minimum(
    vertex_count: int,
    faces: torch.Tensor,
    face_values: torch.Tensor,
    current_values: torch.Tensor,
) -> torch.Tensor:
    proposed = torch.ones(
        vertex_count, device=current_values.device, dtype=current_values.dtype
    )
    corner_values = (
        face_values[:, None].expand(-1, 3)
        if face_values.ndim == 1 else face_values
    )
    proposed.scatter_reduce_(
        0,
        faces.reshape(-1),
        corner_values.reshape(-1),
        reduce="amin",
        include_self=True,
    )
    return torch.minimum(current_values, proposed)


def _project_vertex_steps(
    current_vertices: torch.Tensor,
    displacement: torch.Tensor,
    faces: torch.Tensor,
    input_triangles: torch.Tensor,
    input_normals: Optional[torch.Tensor] = None,
    input_areas: Optional[torch.Tensor] = None,
    *,
    max_step_normal_degrees: float,
    step_area_ratio_min: float,
    step_area_ratio_max: float,
    input_area_ratio_min,
    input_area_ratio_max,
    input_normal_dot_min,
    projection_rounds: int,
    face_bisection_steps: int,
    boundary_fraction: float,
    fallback_shrink: float,
    area_ratio_tolerance: float = 2e-3,
    step_normal_dot_tolerance: float = 1e-6,
    detailed_diagnostics: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    vertex_count = current_vertices.shape[0]
    alpha = torch.ones(
        vertex_count, device=current_vertices.device, dtype=current_vertices.dtype
    )
    touched = (
        torch.zeros(
            vertex_count, device=current_vertices.device, dtype=torch.bool
        )
        if detailed_diagnostics else None
    )
    constraint_counts = [] if detailed_diagnostics else None
    final_state = None
    for projection_round in range(int(projection_rounds)):
        candidate = current_vertices + alpha.unsqueeze(-1) * displacement
        state = _constraint_state(
            current_vertices,
            candidate,
            faces,
            input_triangles,
            input_normals=input_normals,
            input_areas=input_areas,
            max_step_normal_degrees=max_step_normal_degrees,
            step_area_ratio_min=step_area_ratio_min,
            step_area_ratio_max=step_area_ratio_max,
            input_area_ratio_min=input_area_ratio_min,
            input_area_ratio_max=input_area_ratio_max,
            input_normal_dot_min=input_normal_dot_min,
            area_ratio_tolerance=area_ratio_tolerance,
            step_normal_dot_tolerance=step_normal_dot_tolerance,
        )
        final_state = state
        violated = state["violated"]
        if not bool(violated.any()):
            break
        violating_faces = faces[violated]
        if detailed_diagnostics:
            touched[violating_faces.reshape(-1)] = True
            constraint_counts.append({
                "faces": int(violated.sum()),
                "nonfinite": int(state["nonfinite"].sum()),
                "step_normal": int(state["step_normal"].sum()),
                "step_area": int(state["step_area"].sum()),
                "input_orientation": int(
                    state["input_orientation"].sum()
                ),
                "input_area": int(state["input_area"].sum()),
            })
        face_alpha = alpha[violating_faces]
        scaled_displacement = face_alpha.unsqueeze(-1) * displacement[
            violating_faces
        ]
        current_triangles = current_vertices[violating_faces]
        violating_input = input_triangles[violated]
        violating_input_normals = (
            input_normals[violated] if input_normals is not None else None
        )
        violating_input_areas = (
            input_areas[violated] if input_areas is not None else None
        )
        violating_input_area_min = (
            input_area_ratio_min[violated]
            if torch.is_tensor(input_area_ratio_min)
            else input_area_ratio_min
        )
        violating_input_area_max = (
            input_area_ratio_max[violated]
            if torch.is_tensor(input_area_ratio_max)
            else input_area_ratio_max
        )
        violating_input_normal_min = (
            input_normal_dot_min[violated]
            if torch.is_tensor(input_normal_dot_min)
            else input_normal_dot_min
        )
        lower = torch.zeros(
            violating_faces.shape[0],
            device=alpha.device,
            dtype=alpha.dtype,
        )
        upper = torch.ones_like(lower)
        for _ in range(int(face_bisection_steps)):
            middle = 0.5 * (lower + upper)
            feasible = _face_feasible_at_scale(
                current_triangles,
                scaled_displacement,
                violating_input,
                violating_input_normals,
                violating_input_areas,
                middle,
                max_step_normal_degrees=max_step_normal_degrees,
                step_area_ratio_min=step_area_ratio_min,
                step_area_ratio_max=step_area_ratio_max,
                input_area_ratio_min=violating_input_area_min,
                input_area_ratio_max=violating_input_area_max,
                input_normal_dot_min=violating_input_normal_min,
                area_ratio_tolerance=area_ratio_tolerance,
                step_normal_dot_tolerance=step_normal_dot_tolerance,
            )
            lower = torch.where(feasible, middle, lower)
            upper = torch.where(feasible, upper, middle)
        safe_scale = lower * float(boundary_fraction)
        face_limit = face_alpha * safe_scale.unsqueeze(-1)
        alpha = _scatter_vertex_minimum(
            vertex_count, violating_faces, face_limit, alpha
        )
    candidate = current_vertices + alpha.unsqueeze(-1) * displacement
    final_state = _constraint_state(
        current_vertices,
        candidate,
        faces,
        input_triangles,
        input_normals=input_normals,
        input_areas=input_areas,
        max_step_normal_degrees=max_step_normal_degrees,
        step_area_ratio_min=step_area_ratio_min,
        step_area_ratio_max=step_area_ratio_max,
        input_area_ratio_min=input_area_ratio_min,
        input_area_ratio_max=input_area_ratio_max,
        input_normal_dot_min=input_normal_dot_min,
        area_ratio_tolerance=area_ratio_tolerance,
        step_normal_dot_tolerance=step_normal_dot_tolerance,
    )
    fallback_rounds = 0
    while bool(final_state["violated"].any()) and fallback_rounds < int(projection_rounds):
        violating_vertices = torch.unique(
            faces[final_state["violated"]].reshape(-1)
        )
        if detailed_diagnostics:
            touched[violating_vertices] = True
        alpha[violating_vertices] *= float(fallback_shrink)
        candidate = current_vertices + alpha.unsqueeze(-1) * displacement
        final_state = _constraint_state(
            current_vertices,
            candidate,
            faces,
            input_triangles,
            input_normals=input_normals,
            input_areas=input_areas,
            max_step_normal_degrees=max_step_normal_degrees,
            step_area_ratio_min=step_area_ratio_min,
            step_area_ratio_max=step_area_ratio_max,
            input_area_ratio_min=input_area_ratio_min,
            input_area_ratio_max=input_area_ratio_max,
            input_normal_dot_min=input_normal_dot_min,
            area_ratio_tolerance=area_ratio_tolerance,
            step_normal_dot_tolerance=step_normal_dot_tolerance,
        )
        fallback_rounds += 1
    for _ in range(int(projection_rounds)):
        if not bool(final_state["violated"].any()):
            break
        violating_vertices = torch.unique(
            faces[final_state["violated"]].reshape(-1)
        )
        alpha[violating_vertices] = 0.0
        candidate = current_vertices + alpha.unsqueeze(-1) * displacement
        final_state = _constraint_state(
            current_vertices,
            candidate,
            faces,
            input_triangles,
            input_normals=input_normals,
            input_areas=input_areas,
            max_step_normal_degrees=max_step_normal_degrees,
            step_area_ratio_min=step_area_ratio_min,
            step_area_ratio_max=step_area_ratio_max,
            input_area_ratio_min=input_area_ratio_min,
            input_area_ratio_max=input_area_ratio_max,
            input_normal_dot_min=input_normal_dot_min,
            area_ratio_tolerance=area_ratio_tolerance,
            step_normal_dot_tolerance=step_normal_dot_tolerance,
        )
    for _ in range(int(projection_rounds)):
        if not bool(final_state["violated"].any()):
            break
        violating_vertices = torch.unique(
            faces[final_state["violated"]].reshape(-1)
        )
        alpha[violating_vertices] *= float(fallback_shrink)
        candidate = current_vertices + alpha.unsqueeze(-1) * displacement
        final_state = _constraint_state(
            current_vertices,
            candidate,
            faces,
            input_triangles,
            input_normals=input_normals,
            input_areas=input_areas,
            max_step_normal_degrees=max_step_normal_degrees,
            step_area_ratio_min=step_area_ratio_min,
            step_area_ratio_max=step_area_ratio_max,
            input_area_ratio_min=input_area_ratio_min,
            input_area_ratio_max=input_area_ratio_max,
            input_normal_dot_min=input_normal_dot_min,
            area_ratio_tolerance=area_ratio_tolerance,
            step_normal_dot_tolerance=step_normal_dot_tolerance,
        )
    feasible = not bool(final_state["violated"].any())
    if not feasible:
        alpha.zero_()
        candidate = current_vertices.clone()
        final_state = _constraint_state(
            current_vertices,
            candidate,
            faces,
            input_triangles,
            input_normals=input_normals,
            input_areas=input_areas,
            max_step_normal_degrees=max_step_normal_degrees,
            step_area_ratio_min=step_area_ratio_min,
            step_area_ratio_max=step_area_ratio_max,
            input_area_ratio_min=input_area_ratio_min,
            input_area_ratio_max=input_area_ratio_max,
            input_normal_dot_min=input_normal_dot_min,
            area_ratio_tolerance=area_ratio_tolerance,
            step_normal_dot_tolerance=step_normal_dot_tolerance,
        )
    diagnostics = {
        "max_step_normal_deg": final_state["max_step_normal_deg"],
        "step_area_ratio_min": final_state["step_area_ratio_min"],
        "step_area_ratio_max": final_state["step_area_ratio_max"],
        "input_normal_dot_min": final_state["input_normal_dot_min"],
        "input_area_ratio_min": final_state["input_area_ratio_min"],
        "input_area_ratio_max": final_state["input_area_ratio_max"],
        "feasible": feasible,
        "projection_rounds": projection_round + 1 if 'projection_round' in locals() else 0,
        "fallback_rounds": fallback_rounds,
    }
    if detailed_diagnostics:
        quantiles = torch.quantile(
            alpha,
            torch.tensor(
                [0.01, 0.5], device=alpha.device, dtype=alpha.dtype
            ),
        )
        diagnostics.update({
            "constraint_counts": constraint_counts,
            "touched_vertices": int(touched.sum()),
            "touched_vertex_fraction": float(touched.float().mean()),
            "alpha_min": float(alpha.min()),
            "alpha_p01": float(quantiles[0]),
            "alpha_p50": float(quantiles[1]),
            "alpha_mean": float(alpha.mean()),
            "alpha_lt_0p25_fraction": float(
                alpha.lt(0.25).float().mean()
            ),
            "alpha_lt_0p5_fraction": float(
                alpha.lt(0.5).float().mean()
            ),
            "alpha_lt_0p99_fraction": float(
                alpha.lt(0.99).float().mean()
            ),
        })
    return candidate, alpha, diagnostics


def _cuda_project_vertex_steps(
    current_vertices: torch.Tensor,
    displacement: torch.Tensor,
    faces: torch.Tensor,
    input_triangles: torch.Tensor,
    input_normals: torch.Tensor,
    input_areas: torch.Tensor,
    *,
    max_step_normal_degrees: float,
    step_area_ratio_min: float,
    step_area_ratio_max: float,
    input_area_ratio_min,
    input_area_ratio_max,
    input_normal_dot_min,
    projection_rounds: int,
    face_bisection_steps: int,
    boundary_fraction: float,
    fallback_shrink: float,
    area_ratio_tolerance: float,
    step_normal_dot_tolerance: float,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    if int(projection_rounds) != 16 or int(face_bisection_steps) != 8:
        raise ValueError("CUDA projection requires the final 16x8 profile")

    def face_parameter(value) -> torch.Tensor:
        return torch.as_tensor(
            value,
            device=current_vertices.device,
            dtype=current_vertices.dtype,
        ).expand(faces.shape[0]).contiguous()

    from . import _C

    with _profile_region("gn.projection_cuda"):
        (
            candidate,
            alpha,
            projection_counts,
            fallback_counts,
            final_violation_count,
            extrema,
        ) = _C.unbake_gn_project_cuda(
            current_vertices,
            displacement,
            faces,
            input_normals.contiguous(),
            input_areas.contiguous(),
            face_parameter(input_area_ratio_min),
            face_parameter(input_area_ratio_max),
            face_parameter(input_normal_dot_min),
            float(max_step_normal_degrees),
            float(step_area_ratio_min),
            float(step_area_ratio_max),
            float(area_ratio_tolerance),
            float(step_normal_dot_tolerance),
            float(boundary_fraction),
            float(fallback_shrink),
        )
    with _profile_region("gn.projection_diagnostics"):
        counts = torch.cat((
            projection_counts,
            fallback_counts,
            final_violation_count,
        )).cpu().tolist()
        extrema_values = extrema.cpu().tolist()
    projection_values = counts[:16]
    fallback_values = counts[16:32]
    final_violations = counts[32]
    used_projection_rounds = 16
    for round_index, count in enumerate(projection_values):
        if count == 0:
            used_projection_rounds = round_index + 1
            break
    used_fallback_rounds = 0
    for count in fallback_values:
        if count == 0:
            break
        used_fallback_rounds += 1

    step_dot_minimum = max(-1.0, min(1.0, float(extrema_values[0])))
    diagnostics = {
        "max_step_normal_deg": math.degrees(math.acos(step_dot_minimum)),
        "step_area_ratio_min": float(extrema_values[1]),
        "step_area_ratio_max": float(extrema_values[2]),
        "input_normal_dot_min": float(extrema_values[3]),
        "input_area_ratio_min": float(extrema_values[4]),
        "input_area_ratio_max": float(extrema_values[5]),
        "feasible": final_violations == 0,
        "projection_rounds": used_projection_rounds,
        "fallback_rounds": used_fallback_rounds,
    }
    return candidate, alpha, diagnostics


def _source_child_triangles(
    source_vertices: torch.Tensor,
    source_faces: torch.Tensor,
    parent_ids: torch.Tensor,
    barycentric_uv: torch.Tensor,
) -> torch.Tensor:
    source_triangles = source_vertices[source_faces[parent_ids]]
    u = barycentric_uv[..., 0:1]
    v = barycentric_uv[..., 1:2]
    w = 1.0 - u - v
    return (
        u * source_triangles[:, None, 0]
        + v * source_triangles[:, None, 1]
        + w * source_triangles[:, None, 2]
    )


def _solve_level(
    vertices: torch.Tensor,
    reference_vertices: torch.Tensor,
    faces: torch.Tensor,
    target_normals: torch.Tensor,
    metric: torch.Tensor,
    vertex_dual_area: torch.Tensor,
    boundary_vertex_mask: torch.Tensor,
    input_triangles: torch.Tensor,
    input_normals: torch.Tensor,
    input_areas: torch.Tensor,
    *,
    displacement_weight: float,
    direct_normal_weight: float,
    direct_sd_weight: float,
    direct_damping_weight: float,
    boundary_damping_multiplier: float,
    l1_epsilon: float,
    cg_tolerance: float,
    cg_max_iterations: int,
    use_jacobi: bool,
    tikhonov: float,
    enable_compile: bool,
    metric_is_identity: bool,
    gn_iterations: int,
    max_step_normal_degrees: float,
    step_area_ratio_min: float,
    step_area_ratio_max: float,
    input_area_ratio_min: float,
    input_area_ratio_max: float,
    input_normal_dot_min: float,
    input_constraint_min_area_fraction: float,
    local_projection_rounds: int,
    face_bisection_steps: int,
    local_boundary_fraction: float,
    local_fallback_shrink: float,
    energy_backtracks: int,
    energy_rtol: float,
    min_vertex_step: float,
    area_ratio_tolerance: float,
    step_normal_dot_tolerance: float,
    detailed_diagnostics: bool,
    backend: str,
) -> Tuple[torch.Tensor, dict]:
    faces = faces.long()
    cuda_faces = (
        faces.int().contiguous() if backend == "cuda_components" else faces
    )
    level_start = vertices.detach()
    direct_reference = level_start[faces]
    face_area = _face_areas(level_start, faces).detach()
    face_weights = (float(direct_normal_weight) * face_area).detach()
    damping_weights = _vertex_damping_weights(
        vertex_dual_area,
        boundary_vertex_mask,
        displacement_weight,
        direct_damping_weight,
        boundary_damping_multiplier,
    ).detach()
    current = level_start.clone()
    hessian_apply = (
        _get_direct_hessian(enable_compile)
        if backend != "cuda_components"
        else None
    )
    level_start_normal, level_start_area, _, _ = _face_geometry(
        level_start, faces
    )
    input_area_total = input_areas.sum().clamp_min(1e-30)
    input_constraint_min_area = (
        float(input_constraint_min_area_fraction) * input_area_total
    )
    level_start_input_dot = (
        level_start_normal * input_normals
    ).sum(dim=-1)
    input_constraint_exception = (
        input_areas <= input_constraint_min_area
    ) & (
        (level_start_area <= 1e-20) | (level_start_input_dot <= 0.0)
    )
    input_constraint_valid = ~input_constraint_exception
    constraint_input_areas = torch.where(
        input_constraint_valid, input_areas, torch.zeros_like(input_areas)
    ).detach()
    input_constraint_ignored_faces = int(input_constraint_exception.sum())
    input_constraint_frozen_vertices = None
    if input_constraint_ignored_faces:
        input_constraint_frozen_vertices = torch.zeros(
            level_start.shape[0], device=level_start.device, dtype=torch.bool
        )
        input_constraint_frozen_vertices[
            faces[~input_constraint_valid].reshape(-1)
        ] = True
        ignored_input_area_fraction = float(
            input_areas[~input_constraint_valid].sum() / input_area_total
        )
    else:
        ignored_input_area_fraction = 0.0
    effective_input_normal_min = torch.maximum(
        torch.zeros_like(level_start_input_dot),
        torch.minimum(
            torch.full_like(
                level_start_input_dot, float(input_normal_dot_min)
            ),
            level_start_input_dot,
        ),
    ).detach()
    level_start_input_ratio = (
        level_start_area / input_areas.clamp_min(1e-30)
    )
    effective_input_area_min = torch.minimum(
        torch.full_like(
            level_start_input_ratio, float(input_area_ratio_min)
        ),
        level_start_input_ratio,
    ).detach()
    effective_input_area_max = torch.maximum(
        torch.full_like(
            level_start_input_ratio, float(input_area_ratio_max)
        ),
        level_start_input_ratio,
    ).detach()
    cuda_sd_reference_frame = None
    cuda_sd_reference_valid = None
    if backend == "cuda_components":
        reference_x, reference_shear, reference_y, cuda_sd_reference_valid = (
            _face_sd_reference_frame(direct_reference)
        )
        cuda_sd_reference_frame = torch.stack(
            (reference_x, reference_shear, reference_y), dim=-1
        ).contiguous()

    def energy_terms(candidate: torch.Tensor):
        if backend == "cuda_components":
            from . import _C

            terms = _C.unbake_gn_energy_from_frame_cuda(
                candidate,
                reference_vertices,
                cuda_faces,
                target_normals,
                face_weights,
                cuda_sd_reference_frame,
                cuda_sd_reference_valid,
                face_area,
                damping_weights,
                float(l1_epsilon),
            )
            normal_energy, sd_energy, damping_energy = terms.unbind()
            total = (
                normal_energy
                + float(direct_sd_weight) * sd_energy
                + damping_energy
            )
            return total, normal_energy, sd_energy, damping_energy
        normal_energy = _direct_normal_energy(
            candidate,
            faces,
            target_normals,
            face_weights,
            l1_epsilon,
        )
        sd_energy = (
            face_area * _face_symmetric_dirichlet_energy(
                direct_reference, candidate[faces]
            )
        ).sum()
        damping_energy = (
            damping_weights
            * (candidate - reference_vertices).square().sum(dim=-1)
        ).sum()
        total = normal_energy + float(direct_sd_weight) * sd_energy + damping_energy
        return total, normal_energy, sd_energy, damping_energy

    with _profile_region("gn.initial_energy"):
        with torch.no_grad():
            initial_terms = energy_terms(current)
            current_energy = float(initial_terms[0])
    energy_history = [current_energy] if detailed_diagnostics else None
    outer_diagnostics = [] if detailed_diagnostics else None
    compact_projection_rounds = 0
    compact_fallback_rounds = 0
    compact_max_step_normal_deg = 0.0
    compact_step_area_ratio_min = 1.0
    compact_step_area_ratio_max = 1.0
    compact_input_normal_dot_min = 1.0
    compact_input_area_ratio_min = 1.0
    compact_input_area_ratio_max = 1.0
    stop_reason = "max_iterations"
    total_pcg_iterations = 0
    cuda_sd_gradients = None
    cuda_sd_valid = None
    if backend == "cuda_components":
        with _profile_region("gn.sd_reference_setup"):
            cuda_sd_gradients, cuda_sd_valid = _face_reference_gradients(
                direct_reference
            )
    for outer_iteration in range(int(gn_iterations)):
        if backend == "cuda_components":
            from . import _C

            with _profile_region("gn.gradient"):
                (
                    gradient,
                    edge_1,
                    edge_2,
                    normal,
                    double_area,
                    normal_gn_weights,
                    _,
                ) = _C.unbake_gn_gradient_face_terms_cuda(
                    current,
                    reference_vertices,
                    cuda_faces,
                    target_normals,
                    face_weights,
                    cuda_sd_gradients,
                    cuda_sd_valid,
                    face_area,
                    damping_weights,
                    float(l1_epsilon),
                    float(direct_sd_weight),
                )
                gradient_norm = float(gradient.norm())
        else:
            with _profile_region("gn.gradient"):
                zero = torch.zeros_like(current, requires_grad=True)
                displacement_variable = (
                    zero if metric_is_identity
                    else (metric @ zero.unsqueeze(-1)).squeeze(-1)
                )
                variable_terms = energy_terms(current + displacement_variable)
                gradient = torch.autograd.grad(
                    variable_terms[0], zero
                )[0].detach()
                gradient_norm = float(gradient.norm())
        if not bool(torch.isfinite(gradient).all()):
            stop_reason = "nonfinite_gradient"
            break
        if backend != "cuda_components":
            with _profile_region("gn.face_setup"):
                (
                    edge_1,
                    edge_2,
                    normal,
                    double_area,
                    normal_gn_weights,
                    _,
                    _,
                ) = _current_face_terms(
                    current,
                    faces,
                    target_normals,
                    face_weights,
                    l1_epsilon,
                    backend,
                )
                normal_gn_weights = normal_gn_weights.detach()
        with _profile_region("gn.sd_setup"):
            if backend == "cuda_components":
                gradients = cuda_sd_gradients
                sd_metric = _C.unbake_gn_sd_metric_cuda(
                    current[faces].contiguous(),
                    gradients,
                    cuda_sd_valid,
                    float(direct_sd_weight),
                )
            else:
                gradients, sd_metric = _symmetric_dirichlet_local_step(
                    direct_reference,
                    current[faces],
                    float(direct_sd_weight),
                )

        def matrix_vector(direction: torch.Tensor) -> torch.Tensor:
            if backend == "cuda_components":
                from . import _C

                return _C.unbake_gn_hessian_apply_cuda(
                    direction,
                    cuda_faces,
                    edge_1,
                    edge_2,
                    normal,
                    double_area,
                    normal_gn_weights,
                    gradients,
                    sd_metric,
                    face_area,
                    damping_weights,
                    float(tikhonov),
                )
            assert hessian_apply is not None
            return hessian_apply(
                direction,
                metric,
                faces,
                edge_1,
                edge_2,
                normal,
                double_area,
                normal_gn_weights,
                gradients,
                sd_metric,
                face_area,
                damping_weights,
                float(tikhonov),
                metric_is_identity,
            )

        inverse_diagonal = None
        if use_jacobi:
            with _profile_region("gn.jacobi"):
                if backend == "cuda_components":
                    from . import _C

                    inverse_diagonal = _C.unbake_gn_jacobi_cuda(
                        cuda_faces,
                        edge_1,
                        edge_2,
                        double_area,
                        normal_gn_weights,
                        gradients,
                        sd_metric,
                        face_area,
                        damping_weights,
                        float(tikhonov),
                    )
                else:
                    inverse_diagonal = _direct_inverse_diagonal(
                        faces,
                        edge_1,
                        edge_2,
                        double_area,
                        normal_gn_weights,
                        gradients,
                        sd_metric,
                        face_area,
                        damping_weights,
                        float(tikhonov),
                    )
        with _profile_region("gn.pcg"):
            if backend == "cuda_components":
                from . import _C

                proposal, residual_norm, rhs_norm = _C.unbake_gn_pcg_cuda(
                    -gradient,
                    inverse_diagonal,
                    cuda_faces,
                    edge_1,
                    edge_2,
                    normal,
                    double_area,
                    normal_gn_weights,
                    gradients,
                    sd_metric,
                    face_area,
                    damping_weights,
                    float(tikhonov),
                    cg_max_iterations,
                )
                cg_info = {"n_iter": cg_max_iterations}
                if detailed_diagnostics:
                    cg_info.update(
                        r_final=float(residual_norm),
                        rhs_norm=float(rhs_norm),
                    )
            else:
                proposal, cg_info = _pcg(
                    matrix_vector,
                    -gradient,
                    inverse_diagonal,
                    cg_tolerance,
                    cg_max_iterations,
                )
        total_pcg_iterations += int(cg_info["n_iter"])
        physical_proposal = (
            proposal if metric_is_identity
            else (metric @ proposal.unsqueeze(-1)).squeeze(-1)
        )
        if input_constraint_frozen_vertices is not None:
            physical_proposal[input_constraint_frozen_vertices] = 0.0
        projection = (
            _cuda_project_vertex_steps
            if backend == "cuda_components" and not detailed_diagnostics
            else _project_vertex_steps
        )
        projection_options = dict(
            input_normals=input_normals,
            input_areas=constraint_input_areas,
            max_step_normal_degrees=max_step_normal_degrees,
            step_area_ratio_min=step_area_ratio_min,
            step_area_ratio_max=step_area_ratio_max,
            input_area_ratio_min=effective_input_area_min,
            input_area_ratio_max=effective_input_area_max,
            input_normal_dot_min=effective_input_normal_min,
            projection_rounds=local_projection_rounds,
            face_bisection_steps=face_bisection_steps,
            boundary_fraction=local_boundary_fraction,
            fallback_shrink=local_fallback_shrink,
            area_ratio_tolerance=area_ratio_tolerance,
            step_normal_dot_tolerance=step_normal_dot_tolerance,
        )
        if projection is _project_vertex_steps:
            projection_options["detailed_diagnostics"] = detailed_diagnostics
        with _profile_region("gn.projection"):
            candidate, alpha, projection_info = projection(
                current,
                physical_proposal,
                faces,
                input_triangles,
                **projection_options,
            )
        compact_projection_rounds += int(projection_info["projection_rounds"])
        compact_fallback_rounds += int(projection_info["fallback_rounds"])
        compact_max_step_normal_deg = max(
            compact_max_step_normal_deg,
            float(projection_info["max_step_normal_deg"]),
        )
        compact_step_area_ratio_min = min(
            compact_step_area_ratio_min,
            float(projection_info["step_area_ratio_min"]),
        )
        compact_step_area_ratio_max = max(
            compact_step_area_ratio_max,
            float(projection_info["step_area_ratio_max"]),
        )
        compact_input_normal_dot_min = min(
            compact_input_normal_dot_min,
            float(projection_info["input_normal_dot_min"]),
        )
        compact_input_area_ratio_min = min(
            compact_input_area_ratio_min,
            float(projection_info["input_area_ratio_min"]),
        )
        compact_input_area_ratio_max = max(
            compact_input_area_ratio_max,
            float(projection_info["input_area_ratio_max"]),
        )
        with _profile_region("gn.candidate_energy"):
            with torch.no_grad():
                candidate_energy = float(energy_terms(candidate)[0])
        energy_scale = 1.0
        used_energy_backtracks = 0
        while (
            candidate_energy > current_energy * (1.0 + 1e-7)
            and used_energy_backtracks < int(energy_backtracks)
        ):
            energy_scale *= 0.5
            scaled_alpha = energy_scale * alpha
            candidate = current + scaled_alpha.unsqueeze(-1) * physical_proposal
            with _profile_region("gn.energy_backtrack_constraints"):
                check = _constraint_state(
                    current,
                    candidate,
                    faces,
                    input_triangles,
                    input_normals=input_normals,
                    input_areas=input_areas,
                    max_step_normal_degrees=max_step_normal_degrees,
                    step_area_ratio_min=step_area_ratio_min,
                    step_area_ratio_max=step_area_ratio_max,
                    input_area_ratio_min=effective_input_area_min,
                    input_area_ratio_max=effective_input_area_max,
                    input_normal_dot_min=effective_input_normal_min,
                    area_ratio_tolerance=area_ratio_tolerance,
                    step_normal_dot_tolerance=step_normal_dot_tolerance,
                )
            if bool(check["violated"].any()):
                candidate = current.clone()
                candidate_energy = current_energy
                energy_scale = 0.0
                break
            with _profile_region("gn.candidate_energy"):
                candidate_energy = float(energy_terms(candidate)[0])
            used_energy_backtracks += 1
        actual_decrease = current_energy - candidate_energy
        relative_decrease = actual_decrease / max(abs(current_energy), 1e-30)
        accepted_displacement = candidate - current
        if detailed_diagnostics:
            outer_diagnostics.append({
                "outer": outer_iteration,
                "energy_before": current_energy,
                "energy_after": candidate_energy,
                "relative_energy_decrease": relative_decrease,
                "gradient_norm": gradient_norm,
                "pcg": cg_info,
                "energy_scale": energy_scale,
                "energy_backtracks": used_energy_backtracks,
                "accepted_displacement_max": float(
                    accepted_displacement.norm(dim=-1).max()
                ),
                **projection_info,
            })
        if candidate_energy > current_energy * (1.0 + 1e-7):
            stop_reason = "no_energy_descent"
            break
        current = candidate.detach()
        current_energy = candidate_energy
        if detailed_diagnostics:
            energy_history.append(current_energy)
        if relative_decrease < float(energy_rtol):
            stop_reason = "energy_converged"
            break
        if float((energy_scale * alpha).max()) < float(min_vertex_step):
            stop_reason = "step_too_small"
            break
    with _profile_region("gn.final_energy"):
        with torch.no_grad():
            final_terms = energy_terms(current)
    info = {
        "algorithm": ALGORITHM_ID,
        "solver": "constrained_gauss_newton",
        "iterations": outer_iteration + 1 if 'outer_iteration' in locals() else 0,
        "pcg_iterations": total_pcg_iterations,
        "stop_reason": stop_reason,
        "energy_initial": float(initial_terms[0]),
        "energy_final": float(final_terms[0]),
        "E_direct_normal": float(final_terms[1]),
        "E_direct_symmetric_dirichlet": float(final_terms[2]),
        "E_direct_damping": float(final_terms[3]),
        "projection_rounds": compact_projection_rounds,
        "fallback_rounds": compact_fallback_rounds,
        "max_step_normal_deg": compact_max_step_normal_deg,
        "step_area_ratio_min": compact_step_area_ratio_min,
        "step_area_ratio_max": compact_step_area_ratio_max,
        "input_normal_dot_min": compact_input_normal_dot_min,
        "input_area_ratio_min": compact_input_area_ratio_min,
        "input_area_ratio_max": compact_input_area_ratio_max,
        "input_constraint_ignored_faces": input_constraint_ignored_faces,
        "input_constraint_frozen_vertices": (
            0 if input_constraint_frozen_vertices is None
            else int(input_constraint_frozen_vertices.sum())
        ),
        "input_constraint_ignored_area_fraction": ignored_input_area_fraction,
    }
    if detailed_diagnostics:
        info.update({"energy_history": energy_history, "outer": outer_diagnostics})
    return current, info


def _profiled_solve_level(*args, **kwargs):
    with _profile_region("gn.level_solve"):
        return _solve_level(*args, **kwargs)


def unbake_normals(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    corner_normals: torch.Tensor,
    edge_threshold: float,
    *,
    max_levels: int = 6,
    normal_maps: Optional[Sequence[Optional[torch.Tensor]]] = None,
    mat_ids: Optional[torch.Tensor] = None,
    uvs: Optional[torch.Tensor] = None,
    normal_map_encoding: str = "snorm",
    normal_map_y_flip: bool = False,
    normal_map_space: str = "tangent",
    normal_map_boundary_mode: str = "wrap",
    normal_map_scales: Optional[Sequence[float]] = None,
    normal_map_filter_modes: Optional[Sequence[str]] = None,
    normal_map_boundary_modes: Optional[Sequence[str]] = None,
    normal_map_mirror_uvs: Optional[Sequence[bool]] = None,
    normal_map_max_mip_level: Optional[int] = None,
    verbose: bool = False,
    backend: str = "cuda_components",
    gn_iterations: Optional[int] = None,
    pcg_iterations: Optional[int] = None,
    diagnostics_mode: str = "compact",
    return_diagnostics: bool = False,
    return_final_energy: bool = False,
    return_parent_mapping: bool = False,
    return_raw_diagnostics: bool = False,
) -> Tuple[torch.Tensor, ...]:
    """Recover mesh geometry from corner normals and optional normal maps.

    This is the constrained Gauss-Newton solver identified by
    :data:`ALGORITHM_ID`. Its objective and safety profile are fixed by
    :data:`FINAL_GN_CONFIG`; callers select only operational inputs, the CUDA
    or reference component backend, and diagnostics detail.

    Args:
        vertices: CUDA float-compatible tensor with shape ``(V, 3)``.
        faces: CUDA integer tensor with shape ``(F, 3)``.
        corner_normals: CUDA float-compatible tensor with shape ``(F, 3, 3)``.
        edge_threshold: Positive adaptive-subdivision edge threshold.
        max_levels: Maximum number of subdivision and solve levels.
        normal_maps: Optional per-material ``(H, W, 3)`` CUDA tensors.
        mat_ids: Per-face material IDs, required with ``normal_maps``.
        uvs: Per-corner UVs with shape ``(F, 3, 2)``, required with
            ``normal_maps``.
        backend: ``"cuda_components"`` for normal use or ``"reference"``
            for numerical debugging.
        gn_iterations: Positive Gauss-Newton outer iteration count per
            subdivision level. ``None`` uses the fixed release-profile default
            in :data:`FINAL_GN_CONFIG`.
        pcg_iterations: Positive PCG iteration count. ``None`` uses the fixed
            release-profile default in :data:`FINAL_GN_CONFIG`.
        diagnostics_mode: ``"compact"`` or ``"detailed"``.
        return_diagnostics: Append per-level solver diagnostics.
        return_final_energy: Append final normal, displacement, and symmetric
            Dirichlet energy-density tensors.
        return_parent_mapping: Append source face IDs and source barycentric
            coordinates for each output face.
        return_raw_diagnostics: Append scalar diagnostics for the raw
            high-density mesh before simplification.

    Returns:
        A tuple beginning with ``(vertices, faces, corner_normals)`` followed
        by the requested optional outputs in diagnostics, final-energy, and
        parent-mapping order. Raw diagnostics, when requested, are appended
        last as a scalar-only dictionary.

    Raises:
        ValueError: If an input tensor, option, or normal-map channel violates
            the public API contract.
    """
    if diagnostics_mode not in ("compact", "detailed"):
        raise ValueError("diagnostics_mode must be 'compact' or 'detailed'")
    if backend not in ("reference", "cuda_components"):
        raise ValueError("backend must be 'reference' or 'cuda_components'")
    if float(edge_threshold) <= 0.0:
        raise ValueError("edge_threshold must be positive")
    if int(max_levels) < 0:
        raise ValueError("max_levels must be nonnegative")
    if gn_iterations is not None and int(gn_iterations) <= 0:
        raise ValueError("gn_iterations must be positive")
    if pcg_iterations is not None and int(pcg_iterations) <= 0:
        raise ValueError("pcg_iterations must be positive")
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (V, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if corner_normals.ndim != 3 or corner_normals.shape[1:] != (3, 3):
        raise ValueError("corner_normals must have shape (F, 3, 3)")
    if corner_normals.shape[0] != faces.shape[0]:
        raise ValueError("corner_normals and faces must have the same F")
    if not vertices.is_floating_point():
        raise ValueError("vertices must have a floating-point dtype")
    if faces.dtype not in (torch.int32, torch.int64):
        raise ValueError("faces must have dtype int32 or int64")
    if not corner_normals.is_floating_point():
        raise ValueError("corner_normals must have a floating-point dtype")
    if not (
        vertices.is_cuda and faces.is_cuda and corner_normals.is_cuda
    ):
        raise ValueError("vertices, faces, and corner_normals must be CUDA tensors")
    if not (
        vertices.device == faces.device == corner_normals.device
    ):
        raise ValueError("vertices, faces, and corner_normals must share a device")
    pn_subdivide = bool(FINAL_GN_CONFIG["pn_subdivide"])
    displacement_weight = float(FINAL_GN_CONFIG["displacement_weight"])
    weight_by_angle = True
    use_vertex_metric = False
    use_jacobi = True
    enable_compile = True
    tikhonov_eps = None
    direct_normal_weight = float(FINAL_GN_CONFIG["normal_weight"])
    direct_normal_l1_epsilon = float(
        FINAL_GN_CONFIG["normal_l1_epsilon"]
    )
    direct_normal_sd_weight = float(
        FINAL_GN_CONFIG["symmetric_dirichlet_weight"]
    )
    direct_normal_damping_weight = float(
        FINAL_GN_CONFIG["damping_weight"]
    )
    gn_boundary_damping_multiplier = float(
        FINAL_GN_CONFIG["boundary_damping_multiplier"]
    )
    direct_normal_cg_tol = float(FINAL_GN_CONFIG["pcg_tolerance"])
    direct_normal_cg_max_iter = (
        int(FINAL_GN_CONFIG["pcg_iterations"])
        if pcg_iterations is None
        else int(pcg_iterations)
    )
    gn_iterations = (
        int(FINAL_GN_CONFIG["gn_iterations"])
        if gn_iterations is None
        else int(gn_iterations)
    )
    gn_max_step_normal_deg = float(
        FINAL_GN_CONFIG["max_step_normal_degrees"]
    )
    gn_step_area_ratio_min = float(FINAL_GN_CONFIG["step_area_ratio_min"])
    gn_step_area_ratio_max = float(FINAL_GN_CONFIG["step_area_ratio_max"])
    gn_input_area_ratio_min = float(FINAL_GN_CONFIG["input_area_ratio_min"])
    gn_input_area_ratio_max = float(FINAL_GN_CONFIG["input_area_ratio_max"])
    gn_input_normal_dot_min = float(FINAL_GN_CONFIG["input_normal_dot_min"])
    gn_input_constraint_min_area_fraction = float(
        FINAL_GN_CONFIG["input_constraint_min_area_fraction"]
    )
    gn_local_projection_rounds = int(
        FINAL_GN_CONFIG["local_projection_rounds"]
    )
    gn_face_bisection_steps = int(FINAL_GN_CONFIG["face_bisection_steps"])
    gn_local_boundary_fraction = float(
        FINAL_GN_CONFIG["local_boundary_fraction"]
    )
    gn_local_fallback_shrink = float(
        FINAL_GN_CONFIG["local_fallback_shrink"]
    )
    gn_energy_backtracks = int(FINAL_GN_CONFIG["energy_backtracks"])
    gn_energy_rtol = float(FINAL_GN_CONFIG["energy_rtol"])
    gn_min_vertex_step = float(FINAL_GN_CONFIG["min_vertex_step"])
    gn_area_ratio_tolerance = float(
        FINAL_GN_CONFIG["area_ratio_tolerance"]
    )
    gn_step_normal_dot_tolerance = float(
        FINAL_GN_CONFIG["step_normal_dot_tolerance"]
    )

    source_vertices = vertices.float().contiguous()
    source_faces = faces.int().contiguous()
    source_corner_normals = corner_normals.float().contiguous()
    source_face_normals, source_face_areas, _, _ = _face_geometry(
        source_vertices, source_faces.long()
    )
    current_vertices = source_vertices.clone()
    reference_vertices = source_vertices.clone()
    current_faces = source_faces.clone()
    reference_faces = source_faces.clone()
    current_corner_normals = source_corner_normals.clone()
    reference_corner_normals = source_corner_normals.clone()
    if normal_maps is not None:
        for material, texture in enumerate(normal_maps):
            if texture is None:
                continue
            if not torch.is_tensor(texture):
                raise ValueError(
                    f"normal_maps[{material}] must be a tensor or None"
                )
            if texture.numel() == 0:
                continue
            if texture.ndim != 3 or texture.shape[-1] != 3:
                raise ValueError(
                    f"normal_maps[{material}] must have shape (H, W, 3)"
                )
            if not texture.is_floating_point():
                raise ValueError(
                    f"normal_maps[{material}] must have a floating-point dtype"
                )
            if not texture.is_cuda or texture.device != vertices.device:
                raise ValueError(
                    f"normal_maps[{material}] must share the mesh CUDA device"
                )
    use_normal_maps = bool(
        normal_maps is not None
        and any(
            texture is not None
            and torch.is_tensor(texture)
            and texture.numel() > 0
            for texture in normal_maps
        )
    )
    if use_normal_maps and (uvs is None or mat_ids is None):
        raise ValueError("normal_maps require uvs and mat_ids")
    if use_normal_maps:
        if uvs.ndim != 3 or uvs.shape != (faces.shape[0], 3, 2):
            raise ValueError("uvs must have shape (F, 3, 2)")
        if mat_ids.ndim != 1 or mat_ids.shape[0] != faces.shape[0]:
            raise ValueError("mat_ids must have shape (F,)")
        if not uvs.is_floating_point():
            raise ValueError("uvs must have a floating-point dtype")
        if mat_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("mat_ids must have dtype int32 or int64")
        if not (uvs.is_cuda and mat_ids.is_cuda):
            raise ValueError("uvs and mat_ids must be CUDA tensors")
        if not (uvs.device == vertices.device == mat_ids.device):
            raise ValueError("all mesh and normal-map inputs must share a device")
    reference_uvs = uvs.float().contiguous() if use_normal_maps else None
    reference_material_ids = (
        mat_ids.float().view(-1, 1, 1).expand(-1, 3, 1).contiguous()
        if use_normal_maps else None
    )
    source_face_count = source_faces.shape[0]
    reference_parent_ids = (
        torch.arange(
            source_face_count,
            device=vertices.device,
            dtype=torch.float32,
        ).view(-1, 1, 1).expand(-1, 3, 1).contiguous()
    )
    reference_barycentric = (
        torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            device=vertices.device,
            dtype=torch.float32,
        ).view(1, 3, 2).expand(source_face_count, 3, 2).contiguous()
    )
    diagnostics = []
    final_target_normals = _face_target_normals(source_corner_normals)
    final_reference = reference_vertices
    final_face_area = _face_areas(source_vertices, source_faces.long())
    final_parent_normals = source_face_normals
    final_linear_triangles = source_vertices[source_faces.long()]

    for level in range(int(max_levels)):
        subdivision_mesh = CuMesh()
        subdivision_mesh.init(reference_vertices, reference_faces)
        attribute_parts = [reference_corner_normals]
        if use_normal_maps:
            attribute_parts.extend((reference_uvs, reference_material_ids))
        attribute_parts.extend((reference_parent_ids, reference_barycentric))
        subdivision_mesh.set_corner_attrs(
            torch.cat(attribute_parts, dim=-1).contiguous()
        )
        subdivision_mesh.set_vertex_attrs(current_vertices.contiguous())
        added_vertices, added_faces = subdivision_mesh.adaptive_subdivide(
            float(edge_threshold), pn_triangle=bool(pn_subdivide)
        )
        if added_vertices == 0 and added_faces == 0:
            break
        subdivided_reference, subdivided_faces = subdivision_mesh.read()
        subdivided_attributes = subdivision_mesh.read_corner_attrs()
        subdivided_vertices = subdivision_mesh.read_vertex_attrs().float()
        subdivided_corner_normals = subdivided_attributes[..., :3].contiguous()
        offset = 3
        if use_normal_maps:
            subdivided_uvs = subdivided_attributes[..., offset:offset + 2].contiguous()
            subdivided_material_ids = (
                subdivided_attributes[..., offset + 2][:, 0].round().long()
            )
            offset += 3
        else:
            subdivided_uvs = None
            subdivided_material_ids = None
        subdivided_parent_ids_attr = subdivided_attributes[
            ..., offset:offset + 1
        ].contiguous()
        subdivided_parent_ids = (
            subdivided_parent_ids_attr[:, 0, 0].round().long()
        )
        offset += 1
        subdivided_barycentric = subdivided_attributes[
            ..., offset:offset + 2
        ].contiguous()
        faces_long = subdivided_faces.long()

        metric_mesh = CuMesh()
        metric_mesh.init(subdivided_reference, subdivided_faces)
        metric_mesh.set_corner_attrs(subdivided_corner_normals)
        shape, star_area, _, _ = metric_mesh.compute_vertex_metric(
            weight_by_angle=bool(weight_by_angle)
        )
        metric_mesh.get_boundary_info()
        all_edges = metric_mesh.read_edges().long()
        boundary_edge_ids = metric_mesh.read_boundaries().long()
        boundary_vertex_mask = _boundary_vertex_mask(
            all_edges,
            boundary_edge_ids,
            subdivided_vertices.shape[0],
        )
        if use_vertex_metric:
            metric = shape.view(-1, 3, 3) if shape.ndim == 2 else shape
        else:
            metric = torch.empty(
                (0, 3, 3),
                device=vertices.device,
                dtype=subdivided_vertices.dtype,
            )
        vertex_dual_area = (star_area / 3.0).detach()
        if use_normal_maps:
            target_normals = _target_normals_from_maps(
                subdivided_reference,
                faces_long,
                subdivided_uvs,
                subdivided_corner_normals,
                subdivided_material_ids,
                normal_maps,
                space=normal_map_space,
                encoding=normal_map_encoding,
                y_flip=normal_map_y_flip,
                boundary_mode=normal_map_boundary_mode,
                normal_scales=normal_map_scales,
                filter_modes=normal_map_filter_modes,
                boundary_modes=normal_map_boundary_modes,
                mirror_uvs=normal_map_mirror_uvs,
                max_mip_level=normal_map_max_mip_level,
            ).detach()
        else:
            target_normals = _face_target_normals(
                subdivided_corner_normals
            ).detach()
        input_triangles = _source_child_triangles(
            source_vertices,
            source_faces.long(),
            subdivided_parent_ids,
            subdivided_barycentric,
        ).detach()
        input_normals = source_face_normals[
            subdivided_parent_ids
        ].detach()
        barycentric_edge_1 = (
            subdivided_barycentric[:, 1]
            - subdivided_barycentric[:, 0]
        )
        barycentric_edge_2 = (
            subdivided_barycentric[:, 2]
            - subdivided_barycentric[:, 0]
        )
        barycentric_determinant = (
            barycentric_edge_1[:, 0] * barycentric_edge_2[:, 1]
            - barycentric_edge_1[:, 1] * barycentric_edge_2[:, 0]
        ).abs()
        input_areas = (
            source_face_areas[subdivided_parent_ids]
            * barycentric_determinant
        ).detach()
        automatic_tikhonov = (
            0.0 if not use_vertex_metric
            else float(_face_areas(subdivided_reference, faces_long).mean()) * 1e-6
        )
        tikhonov = (
            automatic_tikhonov if tikhonov_eps is None else float(tikhonov_eps)
        )
        solved_vertices, level_info = _profiled_solve_level(
            subdivided_vertices,
            subdivided_reference.float(),
            faces_long,
            target_normals,
            metric.float(),
            vertex_dual_area,
            boundary_vertex_mask,
            input_triangles,
            input_normals,
            input_areas,
            displacement_weight=displacement_weight,
            direct_normal_weight=direct_normal_weight,
            direct_sd_weight=direct_normal_sd_weight,
            direct_damping_weight=direct_normal_damping_weight,
            boundary_damping_multiplier=gn_boundary_damping_multiplier,
            l1_epsilon=direct_normal_l1_epsilon,
            cg_tolerance=direct_normal_cg_tol,
            cg_max_iterations=direct_normal_cg_max_iter,
            use_jacobi=use_jacobi,
            tikhonov=tikhonov,
            enable_compile=enable_compile,
            metric_is_identity=not use_vertex_metric,
            gn_iterations=gn_iterations,
            max_step_normal_degrees=gn_max_step_normal_deg,
            step_area_ratio_min=gn_step_area_ratio_min,
            step_area_ratio_max=gn_step_area_ratio_max,
            input_area_ratio_min=gn_input_area_ratio_min,
            input_area_ratio_max=gn_input_area_ratio_max,
            input_normal_dot_min=gn_input_normal_dot_min,
            input_constraint_min_area_fraction=(
                gn_input_constraint_min_area_fraction
            ),
            local_projection_rounds=gn_local_projection_rounds,
            face_bisection_steps=gn_face_bisection_steps,
            local_boundary_fraction=gn_local_boundary_fraction,
            local_fallback_shrink=gn_local_fallback_shrink,
            energy_backtracks=gn_energy_backtracks,
            energy_rtol=gn_energy_rtol,
            min_vertex_step=gn_min_vertex_step,
            area_ratio_tolerance=gn_area_ratio_tolerance,
            step_normal_dot_tolerance=gn_step_normal_dot_tolerance,
            detailed_diagnostics=(diagnostics_mode == "detailed"),
            backend=backend,
        )
        level_info.update({
            "level": level,
            "Nv": int(subdivided_vertices.shape[0]),
            "Nf": int(subdivided_faces.shape[0]),
            "n_add_v": int(added_vertices),
            "n_add_f": int(added_faces),
            "boundary_vertex_count": int(boundary_vertex_mask.sum()),
            "boundary_vertex_fraction": float(
                boundary_vertex_mask.float().mean()
            ),
            "boundary_damping_multiplier": float(
                gn_boundary_damping_multiplier
            ),
        })
        diagnostics.append({
            "level": level,
            "edge_threshold": float(edge_threshold),
            "vertices": solved_vertices.detach(),
            "faces": subdivided_faces.detach(),
            "corner_normals": subdivided_corner_normals.detach(),
            "n_add_v": int(added_vertices),
            "n_add_f": int(added_faces),
            "info": level_info,
        })
        if verbose:
            print(
                f"[unbake_gn] L{level} V={level_info['Nv']} F={level_info['Nf']} "
                f"outer={level_info['iterations']} stop={level_info['stop_reason']} "
                f"E={level_info['energy_initial']:.6g}->{level_info['energy_final']:.6g}"
            )
        current_vertices = solved_vertices.contiguous()
        current_faces = subdivided_faces.int().contiguous()
        current_corner_normals = subdivided_corner_normals.contiguous()
        reference_vertices = subdivided_reference.contiguous()
        reference_faces = current_faces
        reference_corner_normals = current_corner_normals
        if use_normal_maps:
            reference_uvs = subdivided_uvs
            reference_material_ids = (
                subdivided_material_ids.float().view(-1, 1, 1)
                .expand(-1, 3, 1).contiguous()
            )
        reference_parent_ids = subdivided_parent_ids_attr
        reference_barycentric = subdivided_barycentric
        final_target_normals = target_normals
        final_reference = subdivided_reference
        final_face_area = _face_areas(subdivided_reference, faces_long)
        final_parent_normals = input_normals
        final_linear_triangles = input_triangles

    output = [current_vertices, current_faces, current_corner_normals]
    if return_diagnostics:
        output.append(diagnostics)
    if return_final_energy:
        faces_long = current_faces.long()
        normals, areas, _, _ = _face_geometry(current_vertices, faces_long)
        residual_squared = (
            normals - final_target_normals
        ).square().sum(dim=-1)
        normal_density = (
            residual_squared + float(direct_normal_l1_epsilon) ** 2
        ).sqrt() - float(direct_normal_l1_epsilon)
        displacement_density = (
            current_vertices - final_reference
        ).square().sum(dim=-1)
        sd_density = _face_symmetric_dirichlet_energy(
            final_reference[faces_long], current_vertices[faces_long]
        )
        output.extend((normal_density, displacement_density, sd_density))
    if return_parent_mapping:
        output.extend((
            reference_parent_ids[:, 0, 0].round().long().contiguous(),
            reference_barycentric.contiguous(),
        ))
    if return_raw_diagnostics:
        raw_started_at = time.perf_counter()
        raw_diagnostics = _compute_raw_diagnostics(
            current_vertices,
            current_faces,
            final_linear_triangles,
            final_target_normals,
            final_parent_normals,
            float(edge_threshold),
        )
        torch.cuda.synchronize(current_vertices.device)
        raw_diagnostics["raw_diagnostics_ms"] = float(
            (time.perf_counter() - raw_started_at) * 1e3
        )
        output.append(raw_diagnostics)
    return tuple(output)
