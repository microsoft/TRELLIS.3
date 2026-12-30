"""Reverse-bake (un-bake): recover a high-poly mesh from a low-poly mesh
plus prescribed per-corner normals (and optionally per-material
tangent-space normal maps).

Pipeline (per coarse-to-fine level i):

    1. Subdivide the reference mesh once with the fixed edge-length
       threshold ``edge_threshold``. Per-corner normals, UVs and per-face
       material ids ride along as corner attributes; the displaced mesh
       follows the same topology through per-vertex interpolation.
       Subdivision stops when no new sub-faces are produced or after
       ``max_levels`` levels.

    2. Build the per-vertex pure-shape SPD matrix ``M_v`` via
       ``CuMesh.compute_vertex_metric`` on the REFERENCE mesh. ``M_v``
       is normalised so its largest eigenvalue is 1, so
       ``delta_v = M_v t_v`` has ``|delta_v| = O(|t_v|)`` in length
       units. Its image is the subspace spanned by the corner normals
       at ``v`` (rank 1 / 2 / 3 depending on local smoothness). With
       ``use_vertex_metric=False``, ``M_v = I`` (full 3 DOF).

    3. Solve the area-integrated quadratic energy

         E(t) = E_n(P) + E_d(P) + E_r(P),   P_v = X_v + M_v t_v

       where ``X_v = V_ref_v`` are the reference vertex positions at the
       current level (all areas, basis vectors and weights below are
       computed on the reference surface and held fixed):

         E_n = Sum_f (1/2) Sum_{(i,j)}
                   cot(theta_{opp}) * (n_bar_f . (P_j - P_i))^2
               --- cotangent-Dirichlet energy of the scalar height
                   field h(x) = n_bar_f . P(x) on the reference
                   triangle, i.e. exactly int_f ||grad h||^2 dA_ref for
                   the piecewise-linear interpolation of h. Reaches
                   zero iff h is affine across each face, which is the
                   discrete analogue of "the displaced face is aligned
                   with the target plane".
         E_d = w_d Sum_v m_v ||P_v - X_v||^2
               --- standard lumped-mass quadrature of
                   ``int ||P - X||^2 dA`` with m_v = A*_v / 3 (the
                   barycentric vertex dual area).
         E_r = (w_r / 2) Sum_f Sum_{(i,j)}
                   cot(theta_{opp}) * ||pi_f(d_i - d_j)||^2
               --- exact area-integral of the Dirichlet energy of the
                   tangent-plane projection of the displacement field,
                   d_i = P_i - X_i; pi_f projects to the reference
                   tangent plane (u_f, v_f); cot(theta_k) is the
                   reference cotangent at the corner OPPOSITE to edge
                   (i,j). Equivalent to w_r Sum_f A_f ||D_f R_f^{-1}||_F^2.
                   Out-of-plane motion costs zero because pi_f kills it.

       Conceptually E_n + E_r forms a *soft* direction-wise split of
       the cotangent-Dirichlet of the displacement: E_n penalises the
       1D scalar field "height along the TARGET normal n_bar_f", while
       E_r penalises the 2D vector field "displacement within the
       REFERENCE tangent plane". These two subspaces are not strictly
       orthogonal when n_bar != n_ref (slight overlap), which is
       acceptable -- the overlap simply rewards smoother target-normal
       displacement around bent regions.

       ``n_bar_f`` is the per-face target normal: either
       ``normalise(n_0+n_1+n_2)`` from the per-corner normals or the
       per-material tangent-space normal map sampled at the face's UV
       centroid and rotated into world space via the face TBN.

       All coefficients are detached constants once the level starts, so
       E is strictly quadratic in t. The per-corner cotangent weights in
       both E_n and E_r are clamped to a configurable range
       ``[cot_clamp_min, cot_clamp_max]`` (default ``[0, 1e2]``) so the
       per-face stencil is PSD (drops obtuse-corner negatives) and the
       block-Jacobi preconditioner is robust against sliver triangles.
       The default solver is matrix-free
       preconditioned conjugate gradient (PCG) with a block-Jacobi
       preconditioner (per-vertex 3x3 Hessian blocks). LBFGS is kept as
       an optional fallback (``solver='lbfgs'``). The per-iteration
       energy kernel is wrapped in ``torch.compile(dynamic=True)`` by
       default (``enable_compile=True``); a single compiled graph is
       reused across all levels for a ~2.5-3x wall-time speedup, with a
       silent fall-back to eager mode if Inductor is unavailable.

    4. Carry the displaced vertices into the next level; corner
       normals / UVs / material ids keep their subdivided values.

The function returns the displaced high-poly mesh; optionally a
per-level diagnostics list and a final per-element energy-density
bundle.
"""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple

import torch

from .cumesh import CuMesh


def _lazy_import_nvdiffrast():
    """Import nvdiffrast.torch on demand. Raises a clear error if missing."""
    try:
        import nvdiffrast.torch as dr  # noqa: WPS433
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "unbake_normals: normal_maps was provided but nvdiffrast is "
            "not installed. Install via "
            "`pip install --no-build-isolation "
            "git+https://github.com/NVlabs/nvdiffrast.git`."
        ) from exc
    return dr


__all__ = ['unbake_normals']


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _face_target_normals(CN: torch.Tensor) -> torch.Tensor:
    """n_bar_f = normalise(n0 + n1 + n2) per face."""
    s = CN.sum(dim=1)
    return s / s.norm(dim=-1, keepdim=True).clamp_min(1e-12)


# ---------------------------------------------------------------------------
# Normal-map sampling (multi-material)
# ---------------------------------------------------------------------------

def _compute_face_tbn(V_ref: torch.Tensor,
                      F_long: torch.Tensor,
                      UV: torch.Tensor,
                      CN: torch.Tensor,
                      eps: float = 1e-12,
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-face TBN frame in world space (columns = T, B, N).

    Tangent / bitangent are derived from the UV jacobian on the reference
    geometry; the normal column is the area-weighted corner-normal mean
    (matches ``_face_target_normals``). Gram-Schmidt orthogonalises T
    against N; B is reconstructed via ``cross(N, T)`` and signed so that
    its dot with the raw UV bitangent stays non-negative (handles UV
    mirroring).

    Args:
        V_ref: (Nv, 3) reference vertex positions.
        F_long: (Nf, 3) int64 face indices.
        UV: (Nf, 3, 2) per-corner UVs.
        CN: (Nf, 3, 3) per-corner normals (need not be unit).
        eps: degeneracy threshold for ``|det(UV jacobian)|``.

    Returns:
        TBN: (Nf, 3, 3) per-face frame, columns ``(T, B, N)``.
        valid: (Nf,) bool mask; False where UV jacobian or N is
               degenerate (caller should fall back to ``CN`` mean).
    """
    P = V_ref[F_long]                                  # (Nf, 3, 3)
    e1 = P[:, 1] - P[:, 0]                             # (Nf, 3)
    e2 = P[:, 2] - P[:, 0]
    duv1 = UV[:, 1] - UV[:, 0]                         # (Nf, 2)
    duv2 = UV[:, 2] - UV[:, 0]
    det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]   # (Nf,)
    det_safe = torch.where(det.abs() < eps,
                           torch.ones_like(det), det)
    inv_det = 1.0 / det_safe
    T_raw = inv_det.unsqueeze(-1) * (
        duv2[:, 1:2] * e1 - duv1[:, 1:2] * e2)         # (Nf, 3)
    B_raw = inv_det.unsqueeze(-1) * (
        -duv2[:, 0:1] * e1 + duv1[:, 0:1] * e2)        # (Nf, 3)

    N = _face_target_normals(CN)                       # (Nf, 3), unit
    # Gram-Schmidt T against N.
    T = T_raw - (T_raw * N).sum(-1, keepdim=True) * N
    T_norm = T.norm(dim=-1, keepdim=True)
    T_valid = T_norm.squeeze(-1) > eps
    T = T / T_norm.clamp_min(eps)
    # B reconstructed from N x T (right-handed) then flipped to match
    # the UV-derived bitangent sign (for mirrored UVs).
    B = torch.cross(N, T, dim=-1)
    sign = (B * B_raw).sum(-1).sign()
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    B = B * sign.unsqueeze(-1)

    TBN = torch.stack([T, B, N], dim=-1)               # (Nf, 3, 3)
    valid = (det.abs() >= eps) & T_valid
    return TBN, valid
    
def _mirror_repeat_uv(uv: torch.Tensor) -> torch.Tensor:
    uv_period = torch.remainder(uv, 2.0)
    return 1.0 - torch.abs(1.0 - uv_period)

def _sequence_value(values, index: int, default):
    if values is None:
        return default
    if index >= len(values):
        return default
    value = values[index]
    if torch.is_tensor(value):
        return value.item() if value.numel() == 1 else value
    return value


def _sample_normal_maps_per_face(
    normal_maps: Sequence[Optional[torch.Tensor]],
    mat_ids: torch.Tensor,
    UV: torch.Tensor,
    encoding: str = 'snorm',
    y_flip: bool = False,
    boundary_mode: str = 'wrap',
    normal_scales: Optional[Sequence[float]] = None,
    filter_modes: Optional[Sequence[str]] = None,
    boundary_modes: Optional[Sequence[str]] = None,
    mirror_uvs: Optional[Sequence[bool]] = None,
    max_mip_level: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample one tangent-space normal per face from per-material normal
    maps with automatic trilinear mipmap LOD.

    LOD is driven by ``uv_da = [duv1.x, duv1.y, duv2.x, duv2.y]`` where
    ``duv1, duv2`` are the UV-edge vectors of each face, so the
    footprint of each sample matches the triangle's UV area and the
    selected mip level naturally tracks adaptive subdivision.

    Args:
        normal_maps: list of length ``M``. Each entry is either ``None``
            / empty tensor (material has no map; face will be marked
            invalid and the caller should fall back) or ``(H, W, 3)``
            float cuda. Heights / widths may differ between maps.
        mat_ids: (Nf,) integer cuda tensor; values in ``[0, M)`` (or
            negative for "no map").
        UV: (Nf, 3, 2) per-corner UVs.
        encoding: ``'snorm'`` (texels already in ``[-1, 1]``) or
            ``'unorm'`` (in ``[0, 1]``; mapped via ``x * 2 - 1``).
        y_flip: if True, multiplies the sampled G channel by ``-1``
            (DirectX <-> OpenGL convention).
        boundary_mode: nvdiffrast boundary mode (``'wrap'``, ``'clamp'``,
            ``'zero'``, ``'cube'``), used as fallback when
            ``boundary_modes`` does not provide an entry for a material.
        normal_scales: optional per-material normal-map strength. Applied
            to sampled XY after decode / y-flip and before normalisation.
        filter_modes: optional per-material nvdiffrast texture filter mode.
            Mipmap modes receive ``uv_da``; non-mipmap modes do not.
        boundary_modes: optional per-material nvdiffrast boundary mode.
        mirror_uvs: optional per-material mirror-repeat flag applied to
            centroid UVs before sampling.
        max_mip_level: optional cap forwarded to ``dr.texture``.

    Returns:
        n_tangent: (Nf, 3) sampled tangent-space normals, unit length on
            valid faces; zeros on invalid faces.
        valid: (Nf,) bool mask; False where the material has no map.
    """
    assert encoding in ('snorm', 'unorm'), \
        f"encoding must be 'snorm' or 'unorm', got {encoding!r}"
    dr = _lazy_import_nvdiffrast()
    Nf = UV.shape[0]
    device = UV.device
    dtype = UV.dtype
    n_tangent = torch.zeros(Nf, 3, device=device, dtype=dtype)
    valid = torch.zeros(Nf, dtype=torch.bool, device=device)
    if Nf == 0:
        return n_tangent, valid

    mat_ids_long = mat_ids.long().view(-1)
    assert mat_ids_long.numel() == Nf, \
        f"mat_ids has {mat_ids_long.numel()} entries, expected {Nf}"

    y_sign = None
    if y_flip:
        y_sign = torch.tensor([1.0, -1.0, 1.0],
                              device=device, dtype=dtype)

    for m, tex in enumerate(normal_maps):
        if tex is None:
            continue
        if not torch.is_tensor(tex) or tex.numel() == 0:
            continue
        assert tex.dim() == 3 and tex.shape[-1] == 3, (
            f"normal_maps[{m}] must be (H, W, 3); got {tuple(tex.shape)}")
        assert tex.is_cuda, f"normal_maps[{m}] must be on CUDA"
        idx = (mat_ids_long == m).nonzero(as_tuple=False).view(-1)
        if idx.numel() == 0:
            continue
        UV_m = UV.index_select(0, idx)                # (Fm, 3, 2)
        uv_c = UV_m.mean(dim=1)                       # (Fm, 2)
        if bool(_sequence_value(mirror_uvs, m, False)):
            uv_c = _mirror_repeat_uv(uv_c)
        duv1 = UV_m[:, 1] - UV_m[:, 0]
        duv2 = UV_m[:, 2] - UV_m[:, 0]
        uv_da = torch.stack(
            (duv1[:, 0], duv1[:, 1], duv2[:, 0], duv2[:, 1]),
            dim=-1)                                   # (Fm, 4)

        tex_b = tex.to(dtype=dtype).unsqueeze(0).contiguous()  # (1,H,W,3)
        # nvdiffrast's mipmap kernel uses a 2D thread block (~16x16) and
        # derives the launch grid from the query's (H, W). Reshaping
        # naively to (1, Fm, 1, 2) makes ``gridY = ceil(Fm/16)`` exceed
        # the CUDA gridY limit (65535) once ``Fm`` passes ~1M, raising
        # ``cudaErrorInvalidConfiguration``. Reshape to a near-square
        # (Hq, Wq) with zero padding so both grid dims stay small.
        Fm = uv_c.shape[0]
        Hq = int(math.ceil(math.sqrt(Fm)))
        Wq = int(math.ceil(Fm / Hq))
        pad = Hq * Wq - Fm
        if pad > 0:
            pad_uv = uv_c.new_zeros(pad, 2)
            pad_da = uv_da.new_zeros(pad, 4)
            uv_pad = torch.cat([uv_c, pad_uv], dim=0)
            da_pad = torch.cat([uv_da, pad_da], dim=0)
        else:
            uv_pad = uv_c
            da_pad = uv_da
        uv_q = uv_pad.view(1, Hq, Wq, 2).contiguous()
        da_q = da_pad.view(1, Hq, Wq, 4).contiguous()
        filter_mode = str(_sequence_value(
            filter_modes, m, 'linear-mipmap-linear'))
        tex_kwargs = {}
        if 'mipmap' in filter_mode:
            tex_kwargs['uv_da'] = da_q
            tex_kwargs['max_mip_level'] = max_mip_level
        sampled = dr.texture(
            tex_b, uv_q,
            filter_mode=filter_mode,
            boundary_mode=str(_sequence_value(boundary_modes, m, boundary_mode)),
            **tex_kwargs,
        ).view(-1, 3)[:Fm]                            # (Fm, 3)
        if encoding == 'unorm':
            sampled = sampled * 2.0 - 1.0
        if y_sign is not None:
            sampled = sampled * y_sign
        normal_scale = float(_sequence_value(normal_scales, m, 1.0))
        if abs(normal_scale - 1.0) >= 1e-8:
            sampled = torch.cat([
                sampled[..., :2] * normal_scale,
                sampled[..., 2:3],
            ], dim=-1)
        sampled = sampled / sampled.norm(
            dim=-1, keepdim=True).clamp_min(1e-12)

        n_tangent.index_copy_(0, idx, sampled)
        valid.index_fill_(0, idx, True)

    return n_tangent, valid


def _face_target_normals_from_maps(
    V_ref: torch.Tensor,
    F_long: torch.Tensor,
    UV: torch.Tensor,
    CN: torch.Tensor,
    mat_ids: torch.Tensor,
    normal_maps: Sequence[Optional[torch.Tensor]],
    *,
    space: str = 'tangent',
    encoding: str = 'snorm',
    y_flip: bool = False,
    boundary_mode: str = 'wrap',
    normal_scales: Optional[Sequence[float]] = None,
    filter_modes: Optional[Sequence[str]] = None,
    boundary_modes: Optional[Sequence[str]] = None,
    mirror_uvs: Optional[Sequence[bool]] = None,
    max_mip_level: Optional[int] = None,
) -> torch.Tensor:
    """World-space per-face target normals built from per-material
    normal maps. Faces whose material has no map -- or whose TBN is
    degenerate -- fall back to ``_face_target_normals(CN)``.

    Args:
        V_ref, F_long, UV, CN: reference geometry + per-corner UVs /
            normals (UV unused when ``space != 'tangent'``).
        mat_ids: (Nf,) per-face material id.
        normal_maps: list of ``(H, W, 3)`` cuda tensors or ``None``.
        space: ``'tangent'`` for TBN-rotated tangent-space maps,
            ``'object'`` to use the sampled vector directly (assumed to
            be in the same frame as ``V_ref``).
        encoding, y_flip, boundary_mode, max_mip_level: forwarded.

    Returns:
        n_bar: (Nf, 3) world-space target normals, unit length.
    """
    assert space in ('tangent', 'object'), \
        f"space must be 'tangent' or 'object', got {space!r}"
    fallback = _face_target_normals(CN)
    n_sample, sample_valid = _sample_normal_maps_per_face(
        normal_maps, mat_ids, UV,
        encoding=encoding, y_flip=y_flip,
        boundary_mode=boundary_mode,
        normal_scales=(normal_scales if space == 'tangent' else None),
        filter_modes=filter_modes,
        boundary_modes=boundary_modes,
        mirror_uvs=mirror_uvs,
        max_mip_level=max_mip_level)

    if space == 'object':
        # Sampled vector is already world-space (assuming the mesh is
        # authored in the same frame as the map).
        n_world = n_sample
        valid = sample_valid
    else:
        TBN, tbn_valid = _compute_face_tbn(V_ref, F_long, UV, CN)
        n_world = (TBN @ n_sample.unsqueeze(-1)).squeeze(-1)
        valid = sample_valid & tbn_valid

    n_world = n_world / n_world.norm(
        dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.where(valid.unsqueeze(-1), n_world, fallback)


def _face_areas(V: torch.Tensor, F_long: torch.Tensor) -> torch.Tensor:
    """0.5 * ||(P1-P0) x (P2-P0)|| per face."""
    P = V[F_long]
    g = torch.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], dim=-1)
    return 0.5 * g.norm(dim=-1)


def _face_edge_vectors(P: torch.Tensor) -> torch.Tensor:
    """Per-face edge vectors (P1-P0, P2-P1, P0-P2) -> (F, 3, 3)."""
    return torch.stack((
        P[:, 1] - P[:, 0],
        P[:, 2] - P[:, 1],
        P[:, 0] - P[:, 2],
    ), dim=1)


def _face_edge_lengths(P: torch.Tensor) -> torch.Tensor:
    """Per-face (P0-P1, P1-P2, P2-P0) lengths -> (F, 3)."""
    return _face_edge_vectors(P).norm(dim=-1)


def _face_reference_normal(P_ref: torch.Tensor) -> torch.Tensor:
    """Unit reference face normal from corner positions ``P_ref``.

    Args:
        P_ref: (F, 3, 3) reference corner positions.

    Returns:
        (F, 3) unit normal of each reference triangle.
    """
    g = torch.cross(P_ref[:, 1] - P_ref[:, 0],
                    P_ref[:, 2] - P_ref[:, 0], dim=-1)
    return g / g.norm(dim=-1, keepdim=True).clamp_min(1e-30)


def _face_cotangents(P_ref: torch.Tensor,
                     A_f: torch.Tensor,
                     clamp_min: float = 0.0,
                     clamp_max: float = 1.0e2) -> torch.Tensor:
    """Per-face cotangents ``(cot(theta_0), cot(theta_1), cot(theta_2))``
    at the three corners of each reference triangle.

    Uses the identity
        cot(theta_k) = ((X_a - X_k) . (X_b - X_k)) / (2 A_f)
    where (a, b) are the two corners other than k.

    By default the raw cotangents are clamped to ``[clamp_min, clamp_max]
    = [0, 1e2]``. The lower bound zeroes out the negative weights coming
    from obtuse corners, which would otherwise make the per-face
    cotangent-Laplacian stencil indefinite -- it is exactly PSD iff every
    cot weight is non-negative, so clamping to 0 guarantees a SPD
    Hessian for both ``E_n`` and ``E_r`` per face (the global sum stays
    SPD up to Tikhonov). The upper bound (``1e2`` corresponds to
    ``theta ~= 0.57 deg``) suppresses the divergent cot of needle-thin
    sliver triangles so that the block-Jacobi preconditioner stays well
    conditioned. Pass ``clamp_min=None`` (or any non-finite value) /
    ``clamp_max=None`` to disable a side.

    Args:
        P_ref: (F, 3, 3) reference corner positions.
        A_f:   (F,) reference face area.
        clamp_min: lower bound on per-corner cotangent; ``0.0`` by
                   default (drop obtuse-angle negative weights).
        clamp_max: upper bound on per-corner cotangent; ``1e2`` by
                   default (suppress sliver-triangle spikes; the
                   corresponding minimum corner angle is
                   ``atan(1/100) ~= 0.57 deg``).

    Returns:
        (F, 3) clamped cotangents at corners 0, 1, 2.
    """
    two_A = (2.0 * A_f).clamp_min(1e-30)
    e01 = P_ref[:, 1] - P_ref[:, 0]
    e02 = P_ref[:, 2] - P_ref[:, 0]
    e12 = P_ref[:, 2] - P_ref[:, 1]
    cot_0 = (e01 * e02).sum(-1) / two_A
    # cot(theta_1) = (X_0 - X_1) . (X_2 - X_1) / 2A = (-e01) . e12 / 2A
    cot_1 = (-e01 * e12).sum(-1) / two_A
    # cot(theta_2) = (X_0 - X_2) . (X_1 - X_2) / 2A = (-e02) . (-e12) / 2A
    cot_2 = (e02 * e12).sum(-1) / two_A
    cots = torch.stack((cot_0, cot_1, cot_2), dim=-1)
    lo = clamp_min if (clamp_min is not None
                       and math.isfinite(float(clamp_min))) else None
    hi = clamp_max if (clamp_max is not None
                       and math.isfinite(float(clamp_max))) else None
    if lo is not None or hi is not None:
        cots = cots.clamp(min=lo, max=hi)
    return cots


def _face_height_grad_energy(P: torch.Tensor,
                             n_bar: torch.Tensor,
                             cots: torch.Tensor) -> torch.Tensor:
    """Per-face cotangent-Dirichlet of the scalar height field
    ``h(x) = n_bar . P(x)`` on the reference triangle (docs ``E_n(f)``).

    For displacement-invariant linear interpolation of ``P`` over the
    reference triangle the gradient ``grad h`` is constant on ``f`` and

        integral_f ||grad h||^2 dA_ref
            = (1/2) * (cot_2 * (h_1 - h_0)^2
                     + cot_0 * (h_2 - h_1)^2
                     + cot_1 * (h_0 - h_2)^2)

    where ``cot_k`` is the cotangent at the corner OPPOSITE to the edge
    being summed (corner k = 3 - i - j for edge (i, j)). This is the
    classical FEM cotangent stencil for a scalar Dirichlet energy. The
    energy is independent of any constant shift along ``n_bar``
    (e.g. it is invariant under uniform rigid translation, exactly like
    the old centroid-height form), and reaches zero iff
    ``n_bar . P`` is affine across all faces sharing each corner.

    Args:
        P:     (F, 3, 3) current corner positions.
        n_bar: (F, 3) unit target normals (one per face).
        cots:  (F, 3) cotangents at corners 0, 1, 2 of each face.

    Returns:
        (F,) per-face height-field Dirichlet energy (no global weight).
    """
    # Scalar height at each corner; (F, 3).
    h = (P * n_bar.unsqueeze(1)).sum(dim=-1)
    # Edge differences (h_1 - h_0, h_2 - h_1, h_0 - h_2); (F, 3).
    dh = torch.stack((
        h[:, 1] - h[:, 0],   # edge (0, 1), opposite corner 2
        h[:, 2] - h[:, 1],   # edge (1, 2), opposite corner 0
        h[:, 0] - h[:, 2],   # edge (2, 0), opposite corner 1
    ), dim=-1)
    # Reorder cotangents to match the edge order above.
    w = torch.stack((cots[:, 2], cots[:, 0], cots[:, 1]), dim=-1)
    return 0.5 * (w * dh * dh).sum(dim=-1)


def _face_dirichlet_energy(P: torch.Tensor,
                           P_ref: torch.Tensor,
                           n_ref: torch.Tensor,
                           cots: torch.Tensor) -> torch.Tensor:
    """Per-face tangential-Dirichlet energy in cotangent form (docs
    ``E_r(f)``).

    For displacement ``d_i = P_i - X_i`` (X = reference), the
    tangent-plane projection ``q_i = pi_f(d_i)`` satisfies

        ||q_i - q_j||^2 = ||d_i - d_j||^2 - ((d_i - d_j) . n_ref)^2

    and the per-face energy is

        E_r(f) = (1/2) * (cot_2 * ||q_1-q_0||^2
                       +  cot_0 * ||q_2-q_1||^2
                       +  cot_1 * ||q_0-q_2||^2),

    matching ``A_f * ||D_f R_f^{-1}||_F^2``. The weight ``w_r`` is
    applied by the caller. The cotangents are at the corner OPPOSITE
    to each edge (edge (i,j) opposite corner k = 3-i-j).

    Args:
        P:     (F, 3, 3) current corner positions.
        P_ref: (F, 3, 3) reference corner positions.
        n_ref: (F, 3) unit reference normals.
        cots:  (F, 3) cotangents at corners 0, 1, 2 of each face.

    Returns:
        (F,) per-face Dirichlet energy (no global weight applied).
    """
    d = P - P_ref                                     # (F, 3, 3)
    # Edge displacements; edge_k is opposite corner k.
    de = torch.stack((
        d[:, 1] - d[:, 0],   # edge (0,1), opposite corner 2
        d[:, 2] - d[:, 1],   # edge (1,2), opposite corner 0
        d[:, 0] - d[:, 2],   # edge (2,0), opposite corner 1
    ), dim=1)                                         # (F, 3, 3)
    de_n = (de * n_ref.unsqueeze(1)).sum(dim=-1)      # (F, 3)
    de_sq = (de * de).sum(dim=-1)                     # (F, 3)
    proj_sq = (de_sq - de_n * de_n).clamp_min(0.0)    # (F, 3)
    # Reorder cotangents to match edges (k_opp).
    w = torch.stack((cots[:, 2], cots[:, 0], cots[:, 1]), dim=-1)
    return 0.5 * (w * proj_sq).sum(dim=-1)


# ---------------------------------------------------------------------------
# Final per-element energy densities (visualisation-friendly)
# ---------------------------------------------------------------------------

def _final_energy(
    V: torch.Tensor,
    F: torch.Tensor,
    V_ref: torch.Tensor,
    face_area: torch.Tensor,
    face_target_normals: torch.Tensor,
    cot_clamp_min: float = 0.0,
    cot_clamp_max: float = 1.0e2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-element final-energy densities of the three energy terms at
    solver termination. These are densities (no integration weight
    applied) and recover the closure energies via

        E_n = Sum_f face_area[f] * normal_energy_density[f]
        E_d = displacement_weight * Sum_v (A*_v / 3)
                                   * displacement_energy_density[v]
        E_r = tangential_weight * Sum_f face_area[f]
                                * rigid_energy_density[f]

    Returns (in this order):
        normal_energy_density: (F,) per-face dimensionless
            normal-gradient density
            ``E_n(f) / face_area[f] = ||grad_f (n_bar . P)||^2`` with
            ``E_n(f)`` the cotangent-Dirichlet of ``h = n_bar . P`` on
            the reference triangle (see ``_face_height_grad_energy``).
        displacement_energy_density: (V,) per-vertex
            ``||V_v - V_ref_v||^2`` (length^2). Note: this is the
            squared displacement, not an "energy" -- the closure
            ``E_d`` weights it by ``displacement_weight * A*_v / 3``.
        rigid_energy_density: (F,) dimensionless tangential Dirichlet
            density ``E_r(f) / (tangential_weight * face_area[f]) =
            ||D_f R_f^{-1}||_F^2``.

    Visualisation-oriented geometric quantities (target normals, edge
    lengths, face / vertex areas, etc.) are intentionally not returned
    here -- they are pure functions of ``V``, ``F`` and ``V_ref`` and
    can be recomputed by the caller when needed.
    """
    F_long = F.long()
    P = V[F_long]
    P_ref = V_ref[F_long]

    # Reference-frame quantities shared by E_n^grad and E_r. Use the
    # same cotangent clamp range as the solver pass so the reported
    # residual densities are consistent with the energy that was
    # actually minimised.
    n_ref = _face_reference_normal(P_ref)
    cots = _face_cotangents(P_ref, face_area,
                            clamp_min=cot_clamp_min,
                            clamp_max=cot_clamp_max)

    # E_n density: E_n(f) / A_f = ||grad_f (n_bar . P)||^2.
    e_n_face = _face_height_grad_energy(P, face_target_normals, cots)
    normal_energy_density = e_n_face / face_area.clamp_min(1e-30)

    # E_d density: raw ||V - V_ref||^2 per vertex.
    diff = V - V_ref
    displacement_energy_density = (diff * diff).sum(dim=-1)

    # E_r density: E_r(f) / (w_r * A_f), dimensionless.
    e_r_face = _face_dirichlet_energy(P, P_ref, n_ref, cots)
    rigid_energy_density = e_r_face / face_area.clamp_min(1e-30)

    return (normal_energy_density.detach(),
            displacement_energy_density.detach(),
            rigid_energy_density.detach())


# ---------------------------------------------------------------------------
# Per-level optimisation
# ---------------------------------------------------------------------------

def _energy_terms(t_var: torch.Tensor,
                  V: torch.Tensor,
                  V_ref_d: torch.Tensor,
                  F_long: torch.Tensor,
                  M: torch.Tensor,
                  n_bar: torch.Tensor,
                  disp_vw: torch.Tensor,
                  tan_weight: float,
                  P_ref: torch.Tensor,
                  n_ref: torch.Tensor,
                  cots: torch.Tensor,
                  m_is_identity: bool = False,
                  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate ``(E_n, E_d, E_r)`` at the latent displacement ``t``.

    ``P_v = V_v + M_v t_v``. Energy follows the docs definitions:

        E_n = Sum_f _face_height_grad_energy(P, n_bar, cots)
            = Sum_f (1/2) Sum_{(i,j)} cot_opp * (n_bar . (P_j - P_i))^2
        E_d = Sum_v disp_vw[v] * ||P_v - V_ref_v||^2
        E_r = tan_weight * Sum_f _face_dirichlet_energy(P, P_ref, n_ref, cots).

    When ``m_is_identity=True`` the ``M @ t`` batched matmul (one
    bmm-per-iteration, ``Nv`` little 3x3x3 multiplies) is skipped and
    ``delta = t`` is used directly. ``torch.compile`` specialises on
    this Python bool, producing two cached graphs at most.
    """
    if m_is_identity:
        delta = t_var
    else:
        delta = (M @ t_var.unsqueeze(-1)).squeeze(-1)      # (Nv, 3)
    Vd = V + delta
    P = Vd[F_long]
    E_n = _face_height_grad_energy(P, n_bar, cots).sum()
    diff_sq = ((Vd - V_ref_d) ** 2).sum(dim=-1)            # (Nv,)
    E_d = (disp_vw * diff_sq).sum()
    if tan_weight > 0:
        e_r_face = _face_dirichlet_energy(P, P_ref, n_ref, cots)
        E_r = tan_weight * e_r_face.sum()
    else:
        E_r = E_n.new_zeros(())
    return E_n, E_d, E_r


# Lazily-compiled cache of ``_energy_terms``. Compilation is opt-in via
# ``unbake_normals(enable_compile=True)`` (default) and uses
# ``dynamic=True`` so a single compiled graph handles every coarse-to-fine
# level (Nv / Nf change each level). All shape-dependent control flow in
# the body is on Python scalars (``tan_weight``), so dynamic shapes are
# safe; the closure-captured ``F_long`` etc. is just data. On any
# failure (old PyTorch, missing Inductor, unsupported GPU, etc.) we
# fall back to the eager function.
_energy_terms_compiled = None


def _get_energy_terms(enable_compile: bool):
    """Return the energy-terms function to use (compiled or eager).

    The compiled version is built on the first request and cached for
    later calls. If compilation fails the eager function is returned
    instead, so callers never need to handle the exception.
    """
    global _energy_terms_compiled
    if not enable_compile:
        return _energy_terms
    if _energy_terms_compiled is None:
        try:
            _energy_terms_compiled = torch.compile(
                _energy_terms, dynamic=True)
        except Exception:  # pragma: no cover - depends on torch backend
            _energy_terms_compiled = _energy_terms
    return _energy_terms_compiled


def _energy_grad(t_init: torch.Tensor,
                 energy_fn: Callable[[torch.Tensor], torch.Tensor],
                 ) -> Tuple[torch.Tensor, float]:
    """Compute ``grad_t E(t_init)`` and ``E(t_init)`` via autograd."""
    t_var = t_init.detach().clone().requires_grad_(True)
    E = energy_fn(t_var)
    grad = torch.autograd.grad(E, t_var)[0]
    return grad.detach(), float(E.detach())


def _safe_block_inverse_spd_3x3(D: torch.Tensor,
                                eps_abs: float,
                                cond_max: float = 1.0e6,
                                cond_max_global: float = 1.0e8,
                                ) -> torch.Tensor:
    """Numerically-safe inverse of a batched ``(N, 3, 3)`` (nominally
    SPD) tensor used as a block-Jacobi preconditioner.

    Strategy: trace-based Tikhonov damping + plain ``torch.linalg.inv``.
    No ``eigh`` or manual cofactor: ``inv`` for batched 3x3 goes
    through cuBLAS getrf/getri, which (unlike
    ``cusolverDnXsyevBatched``) has no per-call batchSize limit and
    does not fast-fail on NaN.

    Steps:
        1. Force exact symmetry (cancel ULP-level asymmetry coming
           from non-deterministic ``index_add_`` / matmul rounding).
        2. Replace any non-finite input block by ``I`` so a single bad
           vertex (e.g. ``Inf`` carried over from a previous level's
           PCG that drifted) cannot poison the whole solve.
        3. Promote to float64.
        4. Add ``tau * I`` with

               tau = max(eps_abs,
                         trace(D)  / cond_max,
                         trace_global / cond_max_global).

           For SPD ``D``, ``lambda_max(D) <= trace(D)``, so
           ``lambda_min(D + tau I) >= tau`` and
           ``cond(D + tau I) <= 1 + cond_max`` -- bounded without
           ever computing eigenvalues. The global term mirrors the
           original eigh-based floor and prevents any block from
           blowing up relative to the strongest one.
        5. ``torch.linalg.inv`` on the damped batch.
        6. Replace any output block that still has non-finite entries
           by ``I / max(|diag|)`` as a last-resort fallback.
    """
    in_dtype = D.dtype
    device = D.device
    D = 0.5 * (D + D.transpose(-1, -2))

    # Sanitise non-finite blocks before any arithmetic.
    nonfinite_block = (~torch.isfinite(D)).any(dim=(-1, -2))
    if bool(nonfinite_block.any()):
        I3_in = torch.eye(3, device=device, dtype=in_dtype)
        D = torch.where(nonfinite_block.view(-1, 1, 1),
                        I3_in.expand_as(D), D)

    D64 = D.to(torch.float64)
    # trace-based Tikhonov: lambda_max(D) <= trace(D) for SPD D, so
    # adding tau * I gives cond(D + tau I) <= 1 + cond_max.
    trace = D64.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(0.0)
    trace_global = float(trace.amax().clamp_min(0.0))
    floor_abs = max(float(eps_abs), 1e-30)
    tau_floor = max(floor_abs, trace_global / float(cond_max_global))
    tau = torch.clamp(trace / float(cond_max), min=tau_floor)        # (N,)
    I3_64 = torch.eye(3, device=device, dtype=D64.dtype)
    D_damped = D64 + tau.view(-1, 1, 1) * I3_64

    # With cond(D_damped) <= 1 + cond_max, plain batched inv is safe.
    # ``torch.linalg.inv`` goes through cuBLAS getrf/getri for the
    # batched 3x3 case, which (unlike cusolverDnXsyevBatched) has no
    # per-call batchSize limit.
    inv = torch.linalg.inv(D_damped).to(in_dtype)

    # Last-resort fallback: any block that still has non-finite
    # entries is replaced by a scaled identity using its own diagonal
    # magnitude (keeps PCG progressing instead of injecting NaN/Inf).
    bad = (~torch.isfinite(inv)).any(dim=(-1, -2))
    if bool(bad.any()):
        diag = D.diagonal(dim1=-2, dim2=-1).abs()
        scale = diag.amax(dim=-1).clamp_min(floor_abs)
        I3 = torch.eye(3, device=device, dtype=in_dtype)
        fallback = (1.0 / scale).view(-1, 1, 1) * I3
        inv = torch.where(bad.view(-1, 1, 1), fallback, inv)
    return inv


def _build_jacobi_block_inv(F_long: torch.Tensor,
                            M: torch.Tensor,
                            disp_vw: torch.Tensor,
                            n_bar: torch.Tensor,
                            tan_weight: float,
                            n_ref: torch.Tensor,
                            cots: torch.Tensor,
                            eps: float) -> torch.Tensor:
    """Build the per-vertex 3x3 inverse of ``H_t + eps I`` for use as a
    block-Jacobi preconditioner.

    The per-vertex Hessian block in P-space is the sum of three
    contributions (E_n contribution mirrors E_r's stencil, with the
    tangent-plane projector ``(I - n_ref n_ref^T)`` replaced by the
    rank-1 ``n_bar n_bar^T``):

        H_P[v] = Sum_{f in star(v), corner i_v}
                       (cot_a + cot_b) * n_bar_f n_bar_f^T
               + 2 disp_vw[v] * I_3
               + tan_weight * Sum_{f in star(v), corner i_v}
                       (cot_a + cot_b) (I_3 - n_ref_f n_ref_f^T),

    where (a, b) are the two corners of f other than i_v (so the two
    cotangents are at the corners OPPOSITE the two edges of ``f`` that
    are incident to ``v``). In t-space the block is
    ``H_t[v] = M_v H_P[v] M_v + eps I_3`` (M_v is symmetric). The
    inverse is computed with ``_safe_block_inverse_spd_3x3``: trace-
    based Tikhonov damping that bounds ``cond(D_t) <= 1 + cond_max``
    followed by ``torch.linalg.inv`` in float64. This goes through
    cuBLAS getrf/getri so it has no batchSize limit and no "may
    contain NaN" fast-fail like cuSOLVER's batched eigh, while still
    giving an SPD bounded preconditioner even when ``M_v`` is
    rank-deficient or the star stencil is degenerate.

    Args:
        F_long:     (Nf, 3) face indices.
        M:          (Nv, 3, 3) per-vertex SPD displacement basis.
        disp_vw:    (Nv,) per-vertex displacement weight
                    ``displacement_weight * vertex_dual_area``.
        n_bar:      (Nf, 3) per-face target normals.
        tan_weight: scalar weight for the tangential Dirichlet term.
        n_ref:      (Nf, 3) reference face normals.
        cots:       (Nf, 3) reference cotangents at the three corners.
        eps:        Tikhonov damping in t-space.

    Returns:
        (Nv, 3, 3) inverse Jacobi blocks.
    """
    Nv = M.shape[0]
    device = M.device
    dtype = M.dtype
    I3 = torch.eye(3, device=device, dtype=dtype)
    D_P = torch.zeros(Nv, 3, 3, device=device, dtype=dtype)

    # Per-corner sum of the two opposite cotangents; (Nf, 3).
    cot_w_corner = torch.stack((
        cots[:, 1] + cots[:, 2],
        cots[:, 0] + cots[:, 2],
        cots[:, 0] + cots[:, 1],
    ), dim=-1)

    # Height term: n_bar n_bar^T rank-1 stencil scaled by the same
    # per-corner cotangent sum as E_r.
    nn = n_bar.unsqueeze(-1) * n_bar.unsqueeze(-2)          # (Nf, 3, 3)
    src_h = (cot_w_corner.unsqueeze(-1).unsqueeze(-1)
             * nn.unsqueeze(1)).reshape(-1, 3, 3)           # (Nf*3, 3, 3)
    idx_h = F_long.reshape(-1).view(-1, 1, 1).expand(-1, 3, 3)
    D_P.scatter_add_(0, idx_h, src_h)

    # Tangential Dirichlet: (I - n_ref n_ref^T) projector shared across
    # the three corners of a face.
    if tan_weight > 0:
        proj = I3 - n_ref.unsqueeze(-1) * n_ref.unsqueeze(-2)   # (Nf, 3, 3)
        src_t = (tan_weight * cot_w_corner.unsqueeze(-1).unsqueeze(-1)
                 * proj.unsqueeze(1)).reshape(-1, 3, 3)
        idx_t = F_long.reshape(-1).view(-1, 1, 1).expand(-1, 3, 3)
        D_P.scatter_add_(0, idx_t, src_t)

    # Displacement: 2 * disp_vw[v] * I_3 per vertex.
    D_P = D_P + (2.0 * disp_vw).view(-1, 1, 1) * I3

    # Map P-space block to t-space block: M_v D_P M_v (M_v symmetric).
    D_t = M @ D_P @ M
    if eps != 0.0:
        D_t = D_t + eps * I3

    return _safe_block_inverse_spd_3x3(D_t, eps_abs=eps)


def _hessian_matvec_apply(t: torch.Tensor,
                          M: torch.Tensor,
                          n_bar: torch.Tensor,
                          n_ref: torch.Tensor,
                          w: torch.Tensor,
                          i_idx: torch.Tensor,
                          j_idx: torch.Tensor,
                          i_idx_flat: torch.Tensor,
                          j_idx_flat: torch.Tensor,
                          twvw: torch.Tensor,
                          tan_weight: float,
                          eps: float,
                          m_is_identity: bool,
                          use_tan: bool,
                          ) -> torch.Tensor:
    """Compute ``H_t @ t + eps t`` from explicit-Hessian SPMV stencils.

    Pure-functional counterpart of the closure returned by
    ``_make_hessian_matvec``: every per-level constant
    (``M, n_bar, n_ref, w, i_idx, j_idx, i_idx_flat, j_idx_flat,
    twvw``) is passed in as an argument, so a single
    ``torch.compile(dynamic=True)`` graph can be reused across all
    coarse-to-fine levels. ``tan_weight``, ``eps``, ``m_is_identity``
    and ``use_tan`` are Python scalars / bools that compile
    specialises on (at most a handful of cached graphs).
    """
    if m_is_identity:
        P = t
    else:
        P = (M @ t.unsqueeze(-1)).squeeze(-1)

    P_i = P[i_idx]                                              # (Nf, 3, 3)
    P_j = P[j_idx]
    diff = P_j - P_i

    nb = n_bar.unsqueeze(1)
    nb_dot = (diff * nb).sum(dim=-1, keepdim=True)
    S = nb_dot * nb
    if use_tan:
        nr = n_ref.unsqueeze(1)
        nr_dot = (diff * nr).sum(dim=-1, keepdim=True)
        S = S + tan_weight * (diff - nr_dot * nr)
    Sd = (w.unsqueeze(-1) * S).reshape(-1, 3)

    y_P = torch.zeros_like(P)
    y_P.index_add_(0, j_idx_flat, Sd)
    y_P.index_add_(0, i_idx_flat, -Sd)
    y_P = y_P + twvw * P

    if m_is_identity:
        y_t = y_P
    else:
        y_t = (M @ y_P.unsqueeze(-1)).squeeze(-1)
    if eps != 0.0:
        y_t = y_t + eps * t
    return y_t


# Lazily-compiled cache for ``_hessian_matvec_apply``. Mirrors the
# ``_get_energy_terms`` pattern: a single ``dynamic=True`` graph is
# shared across all levels (Nv / Nf change each level), with a silent
# fall-back to eager mode if Inductor is unavailable.
_hessian_matvec_compiled = None


def _get_hessian_matvec_apply(enable_compile: bool):
    """Return the SPMV apply function (compiled or eager)."""
    global _hessian_matvec_compiled
    if not enable_compile:
        return _hessian_matvec_apply
    if _hessian_matvec_compiled is None:
        try:
            _hessian_matvec_compiled = torch.compile(
                _hessian_matvec_apply, dynamic=True)
        except Exception:  # pragma: no cover - depends on torch backend
            _hessian_matvec_compiled = _hessian_matvec_apply
    return _hessian_matvec_compiled


def _make_hessian_matvec(F_long: torch.Tensor,
                         M: torch.Tensor,
                         disp_vw: torch.Tensor,
                         n_bar: torch.Tensor,
                         tan_weight: float,
                         n_ref: torch.Tensor,
                         cots: torch.Tensor,
                         eps: float,
                         m_is_identity: bool,
                         enable_compile: bool = True,
                         ) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build an explicit-Hessian SPMV matvec ``t -> H_t @ t + eps * t``
    for the quadratic energy ``E_n + E_d + E_r``.

    The Hessian is assembled face-by-face from the same per-corner
    cotangent stencil used by ``_face_height_grad_energy`` and
    ``_face_dirichlet_energy``. With edges enumerated as
    ``e=0:(0,1)``, ``e=1:(1,2)``, ``e=2:(2,0)`` (opposite corners
    ``2, 0, 1`` respectively) and per-edge weight
    ``w_e = cots[:, opp_e]``, the per-face per-edge stencil acting on
    ``diff_e = P[j_e] - P[i_e]`` (with ``P = M t``) is

        S(diff_e) = (n_bar . diff_e) n_bar
                  + tan_weight * (diff_e - (n_ref . diff_e) n_ref).

    The contribution to the global P-space residual is
    ``+w_e * S(diff_e)`` at vertex ``j_e`` and ``-w_e * S(diff_e)`` at
    vertex ``i_e`` (scattered via two ``index_add_`` calls on a
    ``(Nf*3, 3)`` flat buffer). The diagonal mass term
    ``E_d`` adds ``2 disp_vw[v] * P[v]`` per vertex. Finally the
    P-space residual is pulled back to t-space via ``y_t = M y_P``
    (skipped for ``m_is_identity=True``) and Tikhonov damping
    ``eps * t`` is added in t-space.

    All shape-dependent buffers (``i_idx``, ``j_idx``, edge weight
    ordering) are computed once at factory time so the per-call cost is
    pure SPMV: ~10 small CUDA kernels and zero autograd overhead. With
    ``enable_compile=True`` (default) the inner apply is dispatched
    through a single ``torch.compile(dynamic=True)`` graph shared by
    every level.

    Args:
        F_long, M, disp_vw, n_bar, n_ref, cots: same meaning as in
            ``_build_jacobi_block_inv``; ``cots`` already clamped.
        tan_weight: scalar weight on the tangential Dirichlet term.
        eps: Tikhonov damping applied in t-space.
        m_is_identity: when ``True``, ``M`` is treated as identity and
            the two ``M @ ...`` bmm calls are skipped.
        enable_compile: if True (default), wrap the per-iteration apply
            in ``torch.compile(dynamic=True)`` via the shared lazy
            cache. Falls back to eager on any compile error.

    Returns:
        ``matvec(t)`` closure suitable for ``_pcg``.
    """
    # Per-edge weight ordering matching _face_height_grad_energy:
    # edge 0 weight = cots[:, 2] (opposite corner 2), etc.
    w = torch.stack((cots[:, 2], cots[:, 0], cots[:, 1]), dim=-1)  # (Nf, 3)
    # Edge endpoints: i_idx[:, e] = F_long[:, e], j_idx[:, e] = F_long[:, (e+1)%3].
    i_idx = F_long
    j_idx = torch.stack(
        (F_long[:, 1], F_long[:, 2], F_long[:, 0]), dim=-1)         # (Nf, 3)
    i_idx_flat = i_idx.reshape(-1).contiguous()                     # (Nf*3,)
    j_idx_flat = j_idx.reshape(-1).contiguous()
    twvw = 2.0 * disp_vw.unsqueeze(-1)                              # (Nv, 1)
    use_tan = bool(tan_weight > 0.0)
    tw = float(tan_weight)
    eps_f = float(eps)
    m_is_id = bool(m_is_identity)
    apply_fn = _get_hessian_matvec_apply(bool(enable_compile))

    def matvec(t: torch.Tensor) -> torch.Tensor:
        return apply_fn(t, M, n_bar, n_ref, w,
                        i_idx, j_idx, i_idx_flat, j_idx_flat,
                        twvw, tw, eps_f, m_is_id, use_tan)

    return matvec


def _pcg(matvec: Callable[[torch.Tensor], torch.Tensor],
         rhs: torch.Tensor,
         M_inv_block: Optional[torch.Tensor] = None,
         tol: float = 1e-6,
         max_iter: int = 200,
         check_every: int = 8,
         ) -> Tuple[torch.Tensor, dict]:
    """Solve ``A x = rhs`` via (preconditioned) conjugate gradient.

    ``matvec(x)`` should return ``A @ x`` where ``A`` is SPD (after
    Tikhonov damping). ``M_inv_block``, when supplied, is an
    ``(N, 3, 3)`` batched inverse Jacobi block: applied as
    ``(M_inv_block @ r.unsqueeze(-1)).squeeze(-1)`` to each residual.

    Convergence test: ``||r|| <= tol * max(||rhs||, 1)``.

    ``check_every`` controls how often the host syncs to read
    ``||r||`` and check for convergence / NaN. The default of 8 means
    we may overshoot the stopping iteration by up to 7 cheap steps,
    but completely removes the per-iteration GPU->CPU sync (the
    dominant cost when each matvec is only a handful of milliseconds).
    The pAp / r breakdown checks are also batched at this cadence; the
    SPD + Tikhonov problem we solve cannot underflow pAp before that,
    and ``pAp.clamp_min(1e-30)`` keeps the division finite either way.
    """
    Nv = rhs.shape[0]
    x = torch.zeros_like(rhs)
    r = rhs.clone()
    rhs_norm = rhs.norm().clamp_min(1.0)
    target = tol * rhs_norm
    z = (M_inv_block @ r.unsqueeze(-1)).squeeze(-1) \
        if M_inv_block is not None else r
    p = z.clone()
    rz_old = (r * z).sum()

    r_init_norm = float(r.norm())
    target_f = float(target)
    info = dict(n_iter=0, r_init=r_init_norm, r_final=r_init_norm,
                converged=False, rhs_norm=float(rhs_norm))
    if r_init_norm <= target_f:
        info.update(converged=True)
        return x, info

    max_iter_i = int(max_iter)
    check_every = max(1, int(check_every))
    # Snapshot of the last sync-verified safe iterate (x = 0 is always
    # safe since CG starts there). If the next sync window catches a
    # NaN/Inf -- typically because the preconditioner produced a tiny
    # non-SPD residual that snowballed across the unchecked steps --
    # we return ``x_safe`` instead of the corrupted ``x``.
    x_safe = x.clone()
    r_safe_norm = r_init_norm
    for k in range(max_iter_i):
        Ap = matvec(p)
        pAp = (p * Ap).sum()
        # Safe division: pAp > 0 for SPD + Tikhonov; clamp_min handles
        # the pathological underflow case so we don't have to sync to
        # check on every iteration.
        alpha = rz_old / pAp.clamp_min(1e-30)
        x = x + alpha * p
        r = r - alpha * Ap
        z = (M_inv_block @ r.unsqueeze(-1)).squeeze(-1) \
            if M_inv_block is not None else r
        rz_new = (r * z).sum()
        beta = rz_new / rz_old.clamp_min(1e-30)
        p = z + beta * p
        rz_old = rz_new

        # Periodic sync for convergence / NaN check. Also always check
        # on the final iteration so ``r_final`` is accurate.
        if (k + 1) % check_every == 0 or k + 1 == max_iter_i:
            r_norm_f = float(r.norm())
            if not math.isfinite(r_norm_f):
                # Roll back to the last verified-finite iterate to
                # avoid handing a corrupted solution to the caller.
                info.update(n_iter=k + 1, r_final=r_safe_norm,
                            converged=False, status='nan')
                return x_safe, info
            if r_norm_f <= target_f:
                info.update(n_iter=k + 1, r_final=r_norm_f,
                            converged=True)
                return x, info
            x_safe.copy_(x)
            r_safe_norm = r_norm_f

    info.update(n_iter=max_iter_i, r_final=float(r.norm()),
                converged=False)
    return x, info


def _optimise_one_level(V: torch.Tensor,
                        F: torch.Tensor,
                        CN: torch.Tensor,
                        M: torch.Tensor,
                        face_area: torch.Tensor,
                        vertex_dual_area: torch.Tensor,
                        displacement_weight: float,
                        tangential_weight: float,
                        lbfgs_max_iter: int,
                        V_ref: torch.Tensor,
                        face_target_normals: Optional[torch.Tensor] = None,
                        solver: str = 'pcg',
                        cg_tol: float = 1e-6,
                        cg_max_iter: int = 200,
                        tikhonov_eps: Optional[float] = None,
                        use_jacobi: bool = True,
                        enable_compile: bool = True,
                        m_is_identity: bool = False,
                        cot_clamp_min: float = 0.0,
                        cot_clamp_max: float = 1.0e2,
                        ) -> Tuple[torch.Tensor, dict, torch.Tensor]:
    """Single optimisation pass on a fixed-topology mesh.

    Builds the quadratic energy ``E_n + E_d + E_r`` (see module
    docstring / docs/unbake.html) with all per-element coefficients
    detached and solves for ``t in R^{Nv x 3}`` via either matrix-free
    preconditioned CG (default) or PyTorch LBFGS.

    Args:
        V:                (Nv, 3) current vertex positions, float32 cuda.
        F:                (Nf, 3) int32/int64 face indices.
        CN:               (Nf, 3, 3) per-corner target normals.
        M:                (Nv, 3, 3) per-vertex SPD displacement basis
                          (``lambda_max == 1``).
        face_area:        (Nf,) reference face area used as integration
                          weight; detached.
        vertex_dual_area: (Nv,) reference barycentric vertex dual area
                          ``A*_v / 3``; detached.
        displacement_weight: Scalar weight on the displacement term.
        tangential_weight: Scalar weight on the cotangent-form
                          tangential-Dirichlet term.
        lbfgs_max_iter:   LBFGS inner-iteration cap. Ignored when
                          ``solver='pcg'``.
        V_ref:            (Nv, 3) reference positions for the
                          displacement term and the Dirichlet target
                          shape.
        face_target_normals: Optional precomputed ``(Nf, 3)`` per-face
                          target normals (e.g. sampled from normal
                          maps). Falls back to ``_face_target_normals(CN)``.
        solver:           ``'pcg'`` (default) or ``'lbfgs'``.
        cg_tol, cg_max_iter: PCG stopping criteria.
        tikhonov_eps:     Damping added to the t-space Hessian for SPD;
                          if None, a small default is chosen.
        use_jacobi:       If True (default), build a block-Jacobi
                          preconditioner for PCG. Ignored for LBFGS.
        enable_compile:   If True (default), wrap ``_energy_terms`` in
                          ``torch.compile(dynamic=True)`` so a single
                          compiled graph is reused across coarse-to-fine
                          levels. Falls back silently to the eager
                          function on any compile error.
        m_is_identity:    Fast-path flag: when True the ``M @ t`` bmm
                          inside the per-iteration energy kernel is
                          skipped (``delta = t``). Set automatically
                          by ``unbake_normals`` when
                          ``use_vertex_metric=False``.
        cot_clamp_min, cot_clamp_max:
                          Per-corner cotangent clamp range forwarded
                          to ``_face_cotangents``. Defaults
                          ``[0.0, 1.0e2]`` keep the per-face
                          cotangent-Laplacian stencil PSD (drops
                          obtuse-corner negatives) and suppress sliver
                          spikes. Set ``cot_clamp_min=-math.inf`` /
                          ``cot_clamp_max=math.inf`` to disable either
                          side.

    Returns:
        Vd:   (Nv, 3) displaced vertices.
        info: scalar diagnostics dict (see body for the keyset).
        t:    (Nv, 3) final latent displacement variables.
    """
    Nv = V.shape[0]
    F_long = F.long()
    if face_target_normals is not None:
        n_bar = face_target_normals.detach()
    else:
        n_bar = _face_target_normals(CN)

    tangential_weight = float(tangential_weight)
    displacement_weight = float(displacement_weight)
    face_area = face_area.detach()
    vertex_dual_area = vertex_dual_area.detach()
    V_ref_d = V_ref.detach()
    M_d = M.detach()
    P_ref = V_ref_d[F_long]

    # ``n_ref`` and ``cots`` are needed by both E_n (height-gradient
    # form) and E_r (tangential Dirichlet); always compute them.
    n_ref = _face_reference_normal(P_ref).detach()
    cots = _face_cotangents(P_ref, face_area,
                            clamp_min=cot_clamp_min,
                            clamp_max=cot_clamp_max).detach()

    # Displacement weight per vertex.
    disp_vw = displacement_weight * vertex_dual_area

    # Choose default Tikhonov scale. Floor at 1e-12 so that even when
    # both displacement_weight and tangential_weight are zero we still
    # have a SPD operator in the M_v null space.
    if tikhonov_eps is None:
        scale = float(face_area.mean()) if face_area.numel() else 1.0
        tikhonov_eps = max(1e-12, 1e-10 * scale)
    eps = float(tikhonov_eps)

    energy_terms = _get_energy_terms(bool(enable_compile))
    m_is_identity = bool(m_is_identity)

    def energy_total(t_var: torch.Tensor) -> torch.Tensor:
        E_n, E_d, E_r = energy_terms(
            t_var, V, V_ref_d, F_long, M_d, n_bar,
            disp_vw, tangential_weight, P_ref, n_ref, cots,
            m_is_identity)
        return E_n + E_d + E_r

    # Baseline energy at t=0 (warm-start). Single forward, no autograd,
    # so cost is ~one PCG matvec -- negligible. ``E_d_init`` and
    # ``E_r_init`` are zero at level 0 (V = V_ref ⇒ d = 0) but in
    # general non-zero, since the warm-start V drifts from V_ref after
    # the first level; report them honestly.
    with torch.no_grad():
        zero_t0 = torch.zeros(Nv, 3, device=V.device, dtype=V.dtype)
        E_n0, E_d0, E_r0 = energy_terms(
            zero_t0, V, V_ref_d, F_long, M_d, n_bar,
            disp_vw, tangential_weight, P_ref, n_ref, cots,
            m_is_identity)
        E_n_init = float(E_n0)
        E_d_init = float(E_d0)
        E_r_init = float(E_r0)
    max_iter_used = int(cg_max_iter if solver == 'pcg' else lbfgs_max_iter)
    info: dict = {
        'solver': solver,
        'Nv': int(Nv),
        'Nf': int(F_long.shape[0]),
        'max_iter': max_iter_used,
        'E_n_init': E_n_init,
        'E_d_init': E_d_init,
        'E_r_init': E_r_init,
    }

    if solver == 'pcg':
        # b = grad_t E(t=0) (no Tikhonov, since damping cancels at 0).
        zero_t = torch.zeros(Nv, 3, device=V.device, dtype=V.dtype)
        b0, _ = _energy_grad(zero_t, energy_total)
        grad_norm_init = float(b0.norm())

        # Explicit-Hessian SPMV: bypasses autograd inside PCG by
        # assembling H_t @ v from the same per-face cotangent stencil
        # as ``_build_jacobi_block_inv``. The energy is strictly
        # quadratic so this is exact, and removing autograd from the
        # inner loop is the dominant per-iteration win.
        matvec = _make_hessian_matvec(
            F_long, M_d, disp_vw, n_bar,
            tangential_weight, n_ref, cots, eps, m_is_identity,
            enable_compile=bool(enable_compile))

        M_inv_block = None
        if use_jacobi:
            M_inv_block = _build_jacobi_block_inv(
                F_long, M_d, disp_vw, n_bar,
                tangential_weight, n_ref, cots, eps)

        t, cg_info = _pcg(matvec, -b0,
                          M_inv_block=M_inv_block,
                          tol=float(cg_tol),
                          max_iter=int(cg_max_iter))

        # Evaluate energy + gradient at the solution for diagnostics.
        with torch.enable_grad():
            t_var = t.detach().clone().requires_grad_(True)
            E_n_t, E_d_t, E_r_t = energy_terms(
                t_var, V, V_ref_d, F_long, M_d, n_bar,
                disp_vw, tangential_weight, P_ref, n_ref, cots,
                m_is_identity)
            E_t = E_n_t + E_d_t + E_r_t
            grad_final = torch.autograd.grad(E_t, t_var)[0]
        info.update(
            E=float(E_t.detach()),
            E_n=float(E_n_t.detach()),
            E_d=float(E_d_t.detach()),
            E_r=float(E_r_t.detach()),
            grad_norm=float(grad_final.detach().norm()),
            grad_norm_init=grad_norm_init,
            n_iter=int(cg_info['n_iter']),
            n_closure=int(cg_info['n_iter']) + 1,  # +1 for the b eval
            # Unified solver-progress fields (mirrored for LBFGS below).
            converged=bool(cg_info.get('converged', False)),
            r_init=float(cg_info.get('r_init', grad_norm_init)),
            r_final=float(cg_info.get('r_final', float('nan'))),
            rhs_norm=float(cg_info.get('rhs_norm', float('nan'))),
            tikhonov_eps=eps,
        )
        # Propagate ``_pcg`` internal status (e.g. 'nan') so the
        # post-solve block can pick it up rather than silently
        # overriding it.
        if cg_info.get('status') is not None:
            info['status'] = cg_info['status']

    elif solver == 'lbfgs':
        t = torch.zeros(Nv, 3, device=V.device, dtype=V.dtype,
                        requires_grad=True)
        opt = torch.optim.LBFGS(
            [t], lr=1.0, max_iter=int(lbfgs_max_iter), history_size=20,
            line_search_fn='strong_wolfe',
            tolerance_grad=1e-8, tolerance_change=1e-10,
        )
        closure_calls = [0]
        # Keep the last-closure energy components as tensors; convert
        # to host floats exactly once after ``opt.step`` returns. This
        # removes 3 extra GPU->CPU syncs per closure (the LBFGS
        # line-search itself already reads the loss scalar, so E_n /
        # E_d / E_r need not be synced inside the inner loop).
        energy_state = {'E': None, 'E_n': None, 'E_d': None, 'E_r': None,
                        'init_grad_norm': None}

        def closure():
            opt.zero_grad()
            E_n, E_d, E_r = energy_terms(
                t, V, V_ref_d, F_long, M_d, n_bar,
                disp_vw, tangential_weight, P_ref, n_ref, cots,
                m_is_identity)
            E = E_n + E_d + E_r
            E.backward()
            energy_state['E'] = E.detach()
            energy_state['E_n'] = E_n.detach()
            energy_state['E_d'] = E_d.detach()
            energy_state['E_r'] = E_r.detach()
            if closure_calls[0] == 0:
                energy_state['init_grad_norm'] = t.grad.detach().norm()
            closure_calls[0] += 1
            return E

        opt.step(closure)
        # Single sync point: read back tensors accumulated inside the
        # closure as host floats.
        info.update(
            E=float(energy_state['E']) if energy_state['E'] is not None
                else float('nan'),
            E_n=float(energy_state['E_n']) if energy_state['E_n'] is not None
                else float('nan'),
            E_d=float(energy_state['E_d']) if energy_state['E_d'] is not None
                else float('nan'),
            E_r=float(energy_state['E_r']) if energy_state['E_r'] is not None
                else float('nan'),
        )
        init_grad_norm = [
            float(energy_state['init_grad_norm'])
            if energy_state['init_grad_norm'] is not None
            else float('inf')
        ]
        grad_norm = (float(t.grad.norm())
                     if t.grad is not None else 0.0)
        state = opt.state.get(t, {})
        n_iter_lbfgs = int(state.get('n_iter', 0))
        # For LBFGS the residual analog is ``||grad_t E||`` (the
        # quadratic energy makes ``grad = H t - b``, exactly the CG
        # residual). We mirror the PCG fieldset so downstream tools
        # can be solver-agnostic.
        info.update(
            grad_norm=grad_norm,
            grad_norm_init=(init_grad_norm[0]
                            if math.isfinite(init_grad_norm[0])
                            else grad_norm),
            n_iter=n_iter_lbfgs,
            n_closure=int(closure_calls[0]),
            tikhonov_eps=0.0,
            # Unified solver-progress fields (mirror PCG).
            converged=bool(n_iter_lbfgs < int(lbfgs_max_iter)),
            r_init=(init_grad_norm[0]
                    if math.isfinite(init_grad_norm[0]) else grad_norm),
            r_final=grad_norm,
            rhs_norm=(init_grad_norm[0]
                      if math.isfinite(init_grad_norm[0]) else grad_norm),
        )
        t = t.detach()
    else:
        raise ValueError(
            f"solver must be 'pcg' or 'lbfgs', got {solver!r}")

    # -------------------------------------------------------------
    # Post-solve diagnostics shared by both solvers.
    # -------------------------------------------------------------
    with torch.no_grad():
        delta = t if m_is_identity \
                else (M_d @ t.unsqueeze(-1)).squeeze(-1)
        Vd = V + delta
        P = Vd[F_long]
        g = torch.cross(P[:, 1] - P[:, 0],
                        P[:, 2] - P[:, 0], dim=-1)
        g_sq = (g * g).sum(dim=-1).clamp_min(1e-40)
        gn = (g * n_bar).sum(dim=-1)
        sin2 = ((g_sq - gn * gn) / g_sq).clamp_(0.0, 1.0)
        A_w = face_area.clamp_min(0.0)
        A_sum = A_w.sum().clamp_min(1e-40)
        sin2_rms = (A_w * sin2).sum() / A_sum
        theta_rms_deg = (torch.asin(sin2_rms.sqrt())
                         * (180.0 / math.pi))
        theta_max_deg = (torch.asin(sin2.max().sqrt())
                         * (180.0 / math.pi))
        A_cur = 0.5 * g_sq.sqrt()
        area_ratio = A_cur / face_area.clamp_min(1e-40)

        # Area-weighted RMS displacement magnitude. ``vertex_dual_area``
        # is the per-vertex barycentric mass already detached above.
        delta_sq = (delta * delta).sum(dim=-1)
        mass_sum = vertex_dual_area.sum().clamp_min(1e-40)
        delta_rms = ((vertex_dual_area * delta_sq).sum()
                     / mass_sum).clamp_min(0.0).sqrt()

        finite = (torch.isfinite(g_sq).all()
                  & torch.isfinite(delta).all()
                  & math.isfinite(info.get('E', float('nan'))))
        nan_inf = not bool(finite)

        init_g = info.get('grad_norm_init', float('inf'))
        if not math.isfinite(init_g):
            init_g = max(info.get('grad_norm', 1.0), 1.0)
        grad_norm_final = info.get('grad_norm', 0.0)
        grad_norm_rel = grad_norm_final / max(init_g, 1e-30)

        # Status priority: a NaN status returned by ``_pcg`` is
        # preserved; otherwise divergence (NaN/Inf or face collapse)
        # wins, then 'stuck' (max iter hit with non-trivial relative
        # gradient), then 'converged'.
        min_area_ratio = float(area_ratio.min())
        prior_status = info.get('status')
        if prior_status == 'nan':
            status = 'nan'
        elif nan_inf or min_area_ratio <= 0.0:
            status = 'diverged'
        elif (info.get('n_iter', 0) >= max_iter_used
              and grad_norm_rel > 1e-2):
            status = 'stuck'
        else:
            status = 'converged'

        # E_n reduction relative to t=0 baseline (NaN if baseline is
        # near zero -- nothing to compare against).
        E_n_final = info.get('E_n', float('nan'))
        if E_n_init > 1e-30 and math.isfinite(E_n_final):
            E_n_reduction = 1.0 - E_n_final / E_n_init
        else:
            E_n_reduction = float('nan')

        info['delta_max'] = float(delta.norm(dim=-1).max())
        info['delta_rms'] = float(delta_rms)
        info['grad_norm_init'] = float(init_g)
        info['grad_norm_rel'] = float(grad_norm_rel)
        info['min_area_ratio'] = min_area_ratio
        info['max_area_ratio'] = float(area_ratio.max())
        info['theta_rms_deg'] = float(theta_rms_deg)
        info['theta_max_deg'] = float(theta_max_deg)
        info['E_n_reduction'] = float(E_n_reduction)
        info['nan_inf'] = nan_inf
        info['status'] = status
    return Vd.detach(), info, t.detach()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def unbake_normals(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    corner_normals: torch.Tensor,
    edge_threshold: float,
    *,
    # ---- Subdivision -------------------------------------------------
    max_levels: int = 6,
    pn_subdivide: bool = False,
    # ---- Energy weights ----------------------------------------------
    displacement_weight: float = 10,
    tangential_weight: float = 1e-2,
    # ---- Cotangent stencil conditioning ------------------------------
    cot_clamp_min: float = 0.0,
    cot_clamp_max: float = 1.0e2,
    # ---- Per-vertex displacement basis -------------------------------
    use_vertex_metric: bool = False,
    weight_by_angle: bool = True,
    # ---- Solver selection --------------------------------------------
    solver: str = 'pcg',
    # ---- PCG parameters ----------------------------------------------
    cg_tol: float = 1e-6,
    cg_max_iter: int = 200,
    use_jacobi: bool = True,
    tikhonov_eps: Optional[float] = None,
    # ---- LBFGS parameters --------------------------------------------
    lbfgs_max_iter: int = 50,
    # ---- Performance -------------------------------------------------
    enable_compile: bool = True,
    # ---- Normal-map inputs -------------------------------------------
    normal_maps: Optional[Sequence[Optional[torch.Tensor]]] = None,
    mat_ids: Optional[torch.Tensor] = None,
    uvs: Optional[torch.Tensor] = None,
    normal_map_encoding: str = 'snorm',
    normal_map_y_flip: bool = False,
    normal_map_space: str = 'tangent',
    normal_map_boundary_mode: str = 'wrap',
    normal_map_scales: Optional[Sequence[float]] = None,
    normal_map_filter_modes: Optional[Sequence[str]] = None,
    normal_map_boundary_modes: Optional[Sequence[str]] = None,
    normal_map_mirror_uvs: Optional[Sequence[bool]] = None,
    normal_map_max_mip_level: Optional[int] = None,
    # ---- Output controls ---------------------------------------------
    verbose: bool = False,
    return_diagnostics: bool = False,
    return_final_energy: bool = False,
    return_parent_mapping: bool = False,
) -> Tuple[torch.Tensor, ...]:
    """Reverse normal baking: recover a high-poly mesh whose face normals
    match a prescribed per-corner-normal field, optionally augmented by
    per-material tangent-space normal maps.

    All three energy terms are area integrals over the reference surface
    at the current level (see the module docstring). The energy is
    strictly quadratic in the latent displacement ``t``; by default it
    is minimised with matrix-free preconditioned CG (block Jacobi).
    LBFGS is available as a fallback via ``solver='lbfgs'``.

    All arguments after ``edge_threshold`` are keyword-only.

    Args:
        vertices:        (Nv, 3) float32 cuda. Low-poly vertices.
        faces:           (Nf, 3) int32 cuda. Low-poly triangles.
        corner_normals:  (Nf, 3, 3) float32 cuda. Target normal at each
                         (face, corner). Need NOT be unit length.
        edge_threshold:  Constant edge-length threshold. Each level runs
                         exactly one ``adaptive_subdivide(edge_threshold)``
                         pass.

        max_levels:      Maximum number of subdivision / optimisation
                         levels. The loop stops earlier when a subdivision
                         pass produces no new faces.
        pn_subdivide:    If True, use PN-Triangle (curved) midpoints for
                         new vertices during ``adaptive_subdivide``
                         instead of the default linear (edge-midpoint)
                         scheme. This single flag synchronously controls
                         BOTH the subdivision strategy AND the choice of
                         reference vertices ``V_ref_s`` used downstream:
                         ``V_ref_s = ref_mesh.read()`` is read straight
                         from the vertex buffer after subdivision, so it
                         automatically reflects the PN-curved positions.
                         Reference face area, the SPD vertex basis, the
                         TBN frames for normal-map sampling and the
                         displacement target all consume ``V_ref_s``
                         and thus inherit the curved reference surface
                         for free. The per-level warm-start ``V_s``
                         (carried through ``set_vertex_attrs`` and read
                         back via ``read_vertex_attrs``) remains the
                         linear midpoint average of the previous level's
                         already-displaced positions -- it is the prior
                         solver output, not part of the reference
                         geometry, so it intentionally stays linear and
                         the solver's displacement term simply pulls it
                         onto the new (PN-curved) ``V_ref_s``.
                         Requires per-corner normals (always satisfied
                         here) with non-zero length.

        displacement_weight:
            Weight on the area-integrated displacement term
            ``Sum_v (A*_v / 3) * ||V_d_v - V_ref_v||^2``.
        tangential_weight:
            Weight on the area-integrated tangential-Dirichlet term
            ``w_r Sum_f A_f ||D_f R_f^{-1}||_F^2`` (cotangent form).
            Since ``E_n`` itself is now in cotangent form (same units
            as ``E_r``), the natural balanced value is ``1`` (the
            default).
        cot_clamp_min, cot_clamp_max:
            Per-corner cotangent clamp range. The raw cotangent
            ``cot(theta_k)`` is replaced by
            ``cot(theta_k).clamp(cot_clamp_min, cot_clamp_max)``
            before it is used as a weight in either ``E_n`` or
            ``E_r``. Defaults ``[0.0, 1.0e2]`` are chosen so that
            (i) negative weights from obtuse-angled corners are
            dropped, making the per-face cotangent-Laplacian stencil
            PSD and the global Hessian SPD without relying solely on
            Tikhonov damping, and (ii) the divergent
            ``cot(theta_k) -> infinity`` of sliver triangles is
            capped (``1e2`` ~= ``theta = 0.57 deg``) so the
            block-Jacobi preconditioner stays well conditioned.
            Pass ``cot_clamp_min=-math.inf`` / ``cot_clamp_max=math.inf``
            to disable a side (recovers the raw FEM cotangent
            stencil).

        use_vertex_metric:
            If True, move vertices by ``delta_v = M_v t_v`` where
            ``M_v`` is the pure-shape SPD basis built on the reference
            mesh (``lambda_max = 1``). If False, use ``M_v = I``.
        weight_by_angle: Pass-through to ``compute_vertex_metric``: use
                         the interior corner angle as the SPD shape
                         weight.

        solver:          ``'pcg'`` (default) or ``'lbfgs'``.

        cg_tol:          PCG relative residual tolerance.
        cg_max_iter:     PCG iteration cap (per level).
        use_jacobi:      If True (default), build a block-Jacobi
                         preconditioner for PCG. Ignored for LBFGS.
        tikhonov_eps:    Damping added to the t-space Hessian for SPD.
                         When ``None`` (default), the auto value is
                         ``0`` if ``use_vertex_metric=False`` (since
                         ``M_v=I`` is already full rank) and a small
                         value relative to the mean reference face
                         area otherwise. An explicit value is always
                         honoured in both modes.

        lbfgs_max_iter:     LBFGS inner-iteration cap per level. Only used
                         when ``solver='lbfgs'``.

        enable_compile:  If True (default), the per-iteration energy
                         kernel is wrapped in
                         ``torch.compile(dynamic=True)`` so a single
                         compiled graph is reused across coarse-to-fine
                         levels. Empirically gives a ~2.5-3x wall-time
                         speedup on small/medium meshes by collapsing
                         the ~50 small launches per closure into a
                         handful of fused kernels. Falls back silently
                         to the eager function on any compile error
                         (old PyTorch, missing Inductor, unsupported
                         GPU, etc.). First call pays a one-off
                         compilation cost (a few seconds).

        normal_maps:     Optional list of length ``M`` (number of
                         materials). Each entry is either ``None`` / an
                         empty tensor (material has no map; affected
                         faces fall back to ``_face_target_normals(CN)``)
                         or an ``(H_m, W_m, 3)`` float cuda texture.
                         Heights / widths may differ across maps. When
                         provided, ``uvs`` AND ``mat_ids`` are required.
        mat_ids:         (Nf,) int cuda tensor; values in ``[0, M)``.
                         Required iff ``normal_maps`` is provided.
        uvs:             (Nf, 3, 2) float cuda per-corner UVs. Required
                         iff ``normal_maps`` is provided. UVs are
                         carried through subdivision via the corner-attr
                         interpolation API (linear midpoint average).
        normal_map_encoding: ``'snorm'`` (texels already in ``[-1, 1]``)
                         or ``'unorm'`` (in ``[0, 1]``; mapped via
                         ``x * 2 - 1``).
        normal_map_y_flip: Flip the sampled G channel (DirectX vs OpenGL
                         normal-map convention).
        normal_map_space: ``'tangent'`` (sample x TBN -> world) or
                         ``'object'`` (sampled vector is already in
                         world / object space).
        normal_map_boundary_mode: nvdiffrast boundary mode (``'wrap'``,
                         ``'clamp'``, ``'zero'``, ``'cube'``), used as
                         fallback when ``normal_map_boundary_modes`` does
                         not provide a material entry.
        normal_map_scales: optional per-material normal-map strength.
                         Tangent-space XY is scaled after texture sampling
                         and decode, before normalisation.
        normal_map_filter_modes: optional per-material nvdiffrast filter
                         modes. Mipmap modes keep the existing face
                         footprint ``uv_da`` path.
        normal_map_boundary_modes: optional per-material nvdiffrast
                         boundary modes.
        normal_map_mirror_uvs: optional per-material mirror-repeat flags.
        normal_map_max_mip_level: optional cap forwarded to
                         ``dr.texture``.

        verbose:         Print per-level statistics.
        return_diagnostics:
            If True, append a list ``diagnostics`` of per-level
            dictionaries to the return value. Each entry contains
            ``level``, ``edge_threshold``, ``vertices``, ``faces``,
            ``corner_normals``, ``n_add_v``, ``n_add_f``, and an
            ``info`` dict with the full scalar diagnostic field set
            (energy decomposition + baselines, unified solver-progress
            fields ``converged / r_init / r_final / rhs_norm``,
            ``grad_norm / grad_norm_init / grad_norm_rel``, geometry
            quality ``theta_rms_deg / theta_max_deg /
            min_area_ratio / max_area_ratio / delta_max / delta_rms``,
            ``E_n_reduction``, ``Nv / Nf / max_iter``, ``status``).
            See the docstring of ``_optimise_one_level`` for the
            complete keyset.
        return_final_energy:
            If True, append three per-element final-energy density
            tensors ``(normal_energy_density,
            displacement_energy_density, rigid_energy_density)`` from
            ``_final_energy`` to the return value. These are
            densities -- the corresponding closure energies are
            ``E_n = Sum_f A_f normal_energy_density[f]``,
            ``E_d = w_d Sum_v (A*_v/3) displacement_energy_density[v]``,
            ``E_r = w_r Sum_f A_f rigid_energy_density[f]``. Pure
            visualisation-oriented geometry (target normals, edge
            lengths, areas, ...) is not returned; recompute it from
            ``V_out``/``F_out`` if needed.
        return_parent_mapping:
            If True, append ``(face_parent_id, corner_bary)`` to the
            return value. ``face_parent_id`` is an ``(Nf_out,)`` int64
            tensor mapping each output face to the index of the source
            face it descends from (``[0, Nf_in)``); ``corner_bary`` is
            an ``(Nf_out, 3, 2)`` float32 tensor of per-corner ``(u, v)``
            barycentric coordinates on the source face (implicit
            ``w = 1 - u - v``). The source-face vertices are ordered as
            in ``faces``: corner 0 -> ``(1, 0)`` (vertex 0), corner 1
            -> ``(0, 1)`` (vertex 1), corner 2 -> ``(0, 0)`` (vertex 2).
            Riding the existing corner-attr pipeline (midpoint average
            of equal face-ids preserves them; midpoint average of
            barycentric coords yields the child midpoint's bary on the
            same source face), so cost is one extra ``set_corner_attrs``
            slice per level and no algorithmic change.

    Returns:
        V_out: (Nv', 3) displaced high-poly vertices.
        F_out: (Nf', 3) int32 high-poly faces.
        CN_out: (Nf', 3, 3) per-corner normals on the final mesh.
        (optionally) ``diagnostics`` list, then the three
        final-energy density tensors, then
        ``(face_parent_id, corner_bary)``.
    """
    assert vertices.is_cuda and faces.is_cuda and corner_normals.is_cuda, \
        "all tensors must be cuda"
    assert vertices.dim() == 2 and vertices.shape[1] == 3
    assert faces.dim() == 2 and faces.shape[1] == 3
    assert corner_normals.dim() == 3 and corner_normals.shape[1:] == (3, 3)
    assert corner_normals.shape[0] == faces.shape[0]

    assert edge_threshold > 0, "edge_threshold must be > 0"
    assert max_levels >= 0, "max_levels must be >= 0"
    assert displacement_weight >= 0, "displacement_weight must be >= 0"
    assert tangential_weight >= 0, "tangential_weight must be >= 0"
    assert cot_clamp_min <= cot_clamp_max, \
        ("cot_clamp_min must be <= cot_clamp_max; got "
         f"min={cot_clamp_min!r}, max={cot_clamp_max!r}")
    assert lbfgs_max_iter > 0, "lbfgs_max_iter must be > 0"
    assert solver in ('pcg', 'lbfgs'), \
        f"solver must be 'pcg' or 'lbfgs', got {solver!r}"
    assert cg_tol > 0, "cg_tol must be > 0"
    assert cg_max_iter > 0, "cg_max_iter must be > 0"

    L = int(max_levels)
    displacement_weight = float(displacement_weight)
    tangential_weight = float(tangential_weight)
    n_iters = int(lbfgs_max_iter)

    # Tikhonov damping only regularises the null space of the
    # per-vertex SPD basis ``M_v``. With ``use_vertex_metric=False``,
    # ``M_v = I_3`` is full rank, so the auto default is 0. An
    # explicit caller value is honoured in either mode.
    resolved_tikhonov_eps = tikhonov_eps
    if resolved_tikhonov_eps is None and not use_vertex_metric:
        resolved_tikhonov_eps = 0.0

    # ---- Normal-map / UV / mat-id validation -----------------------------
    use_normal_maps = (
        normal_maps is not None
        and any(t is not None and torch.is_tensor(t) and t.numel() > 0
                for t in normal_maps)
    )
    if use_normal_maps:
        assert uvs is not None, \
            "normal_maps provided but uvs is None"
        assert mat_ids is not None, \
            "normal_maps provided but mat_ids is None"
        assert uvs.dim() == 3 and uvs.shape[1] == 3 and uvs.shape[2] == 2, \
            f"uvs must be (Nf, 3, 2); got {tuple(uvs.shape)}"
        assert uvs.shape[0] == faces.shape[0], \
            "uvs Nf mismatch with faces"
        assert uvs.is_cuda, "uvs must be on CUDA"
        assert mat_ids.is_cuda, "mat_ids must be on CUDA"
        assert mat_ids.dim() == 1 and mat_ids.shape[0] == faces.shape[0], \
            f"mat_ids must be (Nf,); got {tuple(mat_ids.shape)}"
        M_count = len(normal_maps)
        max_id = int(mat_ids.max().item()) if mat_ids.numel() > 0 else -1
        assert max_id < M_count, (
            f"mat_ids contains id {max_id} but only {M_count} "
            "normal_maps entries provided")
        for m, tex in enumerate(normal_maps):
            if tex is None:
                continue
            if not torch.is_tensor(tex) or tex.numel() == 0:
                continue
            assert tex.is_cuda, f"normal_maps[{m}] must be on CUDA"
            assert tex.dim() == 3 and tex.shape[-1] == 3, (
                f"normal_maps[{m}] must be (H, W, 3); "
                f"got {tuple(tex.shape)}")
    elif uvs is not None and verbose:
        print('[unbake_normals] uvs provided but normal_maps is None/empty; '
              'UVs IGNORED.')

    V = vertices.float().contiguous()
    F = faces.int().contiguous()
    CN = corner_normals.float().contiguous()
    V_ref = V.clone().contiguous()
    F_ref = F.clone().contiguous()
    CN_ref = CN.clone().contiguous()

    # Per-face material id is carried through subdivision as an extra
    # corner-attr channel; since subdivision only splits within a face,
    # the three corners share the same value before AND after and the
    # midpoint average preserves it exactly. UVs are channels 3..4 and
    # interpolate linearly to midpoints, matching the corner-normal path.
    if use_normal_maps:
        UV_ref = uvs.float().contiguous()
        MID_ref = (mat_ids.to(torch.float32)
                          .view(-1, 1, 1)
                          .expand(-1, 3, 1).contiguous())
    else:
        UV_ref = None
        MID_ref = None

    # Per-corner channels that ride through subdivision to recover the
    # mapping back to the source mesh:
    #   - FID_ref (Nf, 3, 1): face index on the source mesh; all three
    #     corners of a face share the same value, so midpoint average
    #     across an edge of that face preserves it exactly.
    #   - BARY_ref (Nf, 3, 2): per-corner (u, v) barycentric coordinate
    #     on the source face (implicit w = 1 - u - v). Initialised at
    #     the source corners as (1,0)/(0,1)/(0,0); midpoint average of
    #     two barycentric coords within the same triangle is exactly
    #     the midpoint's bary, so this stays in source-face coordinates
    #     across all levels.
    if return_parent_mapping:
        Nf_src = F.shape[0]
        FID_ref = (torch.arange(Nf_src, device=V.device,
                                dtype=torch.float32)
                        .view(-1, 1, 1)
                        .expand(-1, 3, 1).contiguous())
        BARY_ref = (torch.tensor(
                        [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
                        device=V.device, dtype=torch.float32)
                        .view(1, 3, 2)
                        .expand(Nf_src, 3, 2).contiguous())
    else:
        FID_ref = None
        BARY_ref = None

    diagnostics = []
    # Initialise diagnostic state with the input mesh so that callers
    # asking for ``return_final_energy`` still get well-defined
    # tensors when the loop terminates without running an optimisation
    # step (e.g. ``max_levels=0`` or no new sub-faces). Refined inside
    # the loop on each successful level.
    final_state = dict(
        V_ref=V_ref,
        face_area=_face_areas(V, F.long()).detach(),
        face_target_normals=_face_target_normals(CN).detach(),
    )

    for i in range(L):
        thr = float(edge_threshold)

        ref_mesh = CuMesh()
        ref_mesh.init(V_ref, F_ref)
        # Channel layout of the per-corner attribute tensor:
        #   [0:3]              corner_normals (always present)
        #   [3:5], [5:6]       UV + mat_id     (iff use_normal_maps)
        #   [next:+1], [+1:+3] face_parent_id + bary (iff return_parent_mapping)
        attr_parts = [CN_ref]
        if use_normal_maps:
            attr_parts.extend([UV_ref, MID_ref])
        if return_parent_mapping:
            attr_parts.extend([FID_ref, BARY_ref])
        if len(attr_parts) == 1:
            attrs_ref = attr_parts[0].contiguous()
        else:
            attrs_ref = torch.cat(attr_parts, dim=-1).contiguous()
        ref_mesh.set_corner_attrs(attrs_ref)
        # Carry the current displaced vertex positions through subdivision
        # via the per-vertex attribute API; midpoints are filled with the
        # average of the two endpoint rows.
        ref_mesh.set_vertex_attrs(V.contiguous())

        n_add_v, n_add_f = ref_mesh.adaptive_subdivide(
            thr, pn_triangle=pn_subdivide)
        if n_add_v == 0 and n_add_f == 0:
            if verbose:
                print(f'[unbake_normals] level {i}: thr={thr}  '
                      'no new sub-faces; stop.')
            break

        V_ref_s, F_s = ref_mesh.read()
        attrs_s = ref_mesh.read_corner_attrs()
        V_s = ref_mesh.read_vertex_attrs()

        # Slice channels back out in the same order they were packed.
        CN_s = attrs_s[..., 0:3].contiguous()
        off = 3
        if use_normal_maps:
            UV_s = attrs_s[..., off:off + 2].contiguous()
            # All three corners carry the same mat_id; pick corner 0 and
            # round to nearest int (linear interpolation of equal values
            # is exact, but defensively round).
            mat_id_s = (attrs_s[..., off + 2][:, 0]
                                .round().long().contiguous())
            off += 3
        else:
            UV_s = None
            mat_id_s = None
        if return_parent_mapping:
            FID_s = attrs_s[..., off:off + 1].contiguous()
            BARY_s = attrs_s[..., off + 1:off + 3].contiguous()
            off += 3
        else:
            FID_s = None
            BARY_s = None

        # Build SPD shape basis + reference areas / lengths.
        ref_metric_mesh = CuMesh()
        ref_metric_mesh.init(V_ref_s, F_s)
        ref_metric_mesh.set_corner_attrs(CN_s.contiguous())
        (shape, star_area, min_face_area, min_edge_length
         ) = ref_metric_mesh.compute_vertex_metric(
                 weight_by_angle=weight_by_angle)
        if use_vertex_metric:
            M = shape
        else:
            I = torch.eye(3, device=V_s.device, dtype=V_s.dtype)
            M = I.expand(V_s.shape[0], 3, 3).contiguous()
        if M.dim() == 2 and M.shape[1] == 9:
            M = M.view(-1, 3, 3)

        # Reference face area + barycentric vertex dual area.
        F_long = F_s.long()
        face_area = _face_areas(V_ref_s, F_long).detach()
        # Use star_area returned from the kernel (consistent with M).
        vertex_dual_area = (star_area / 3.0).detach()

        # Sample per-face target normals from normal maps (if any).
        if use_normal_maps:
            face_target_normals = _face_target_normals_from_maps(
                V_ref_s, F_long, UV_s, CN_s, mat_id_s, normal_maps,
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
            face_target_normals = None

        Vd, info, t_final = _optimise_one_level(
            V_s.float(), F_s, CN_s, M.float(),
            face_area=face_area,
            vertex_dual_area=vertex_dual_area,
            displacement_weight=displacement_weight,
            tangential_weight=tangential_weight,
            lbfgs_max_iter=n_iters,
            V_ref=V_ref_s.float(),
            face_target_normals=face_target_normals,
            solver=solver,
            cg_tol=cg_tol,
            cg_max_iter=cg_max_iter,
            tikhonov_eps=resolved_tikhonov_eps,
            use_jacobi=use_jacobi,
            enable_compile=enable_compile,
            m_is_identity=(not use_vertex_metric),
            cot_clamp_min=cot_clamp_min,
            cot_clamp_max=cot_clamp_max,
        )
        del t_final

        if verbose:
            metric_name = 'vertex_metric' if use_vertex_metric else 'identity'
            nm_tag = (' nm=on' if use_normal_maps else '')
            pn_tag = (' pn=on' if pn_subdivide else '')
            it_cap = (cg_max_iter if solver == 'pcg' else lbfgs_max_iter)
            E_n = info.get('E_n', float('nan'))
            E_n_init_v = info.get('E_n_init', float('nan'))
            red = info.get('E_n_reduction', float('nan'))
            print(
                f'[unbake_normals] L{i} thr={thr}  solver={solver}'
                f'  metric={metric_name}{nm_tag}{pn_tag}'
                f'  +V={n_add_v} +F={n_add_f}  ->  V={V_s.shape[0]}'
                f' F={F_s.shape[0]}\n'
                f'  energy : E={info.get("E", float("nan")):.3e}'
                f'  (E_n={E_n:.3e} E_d={info.get("E_d", float("nan")):.3e}'
                f' E_r={info.get("E_r", float("nan")):.3e})'
                f'  E_n_init={E_n_init_v:.3e} reduction={red:.3f}\n'
                f'  geom   : theta_rms={info.get("theta_rms_deg", float("nan")):.2f}°'
                f'  theta_max={info.get("theta_max_deg", float("nan")):.2f}°'
                f'  area_ratio=[{info.get("min_area_ratio", float("nan")):.2f},'
                f'{info.get("max_area_ratio", float("nan")):.2f}]'
                f'  |dx|max={info.get("delta_max", float("nan")):.3e}'
                f'  dx_rms={info.get("delta_rms", float("nan")):.3e}\n'
                f'  solver : iter={info.get("n_iter", -1)}/{it_cap}'
                f'  closure={info.get("n_closure", -1)}'
                f'  grad={info.get("grad_norm", float("nan")):.2e}'
                f'(init {info.get("grad_norm_init", float("nan")):.2e}'
                f' rel={info.get("grad_norm_rel", float("nan")):.2e})'
                f'  r_final/rhs={info.get("r_final", float("nan")):.2e}'
                f'/{info.get("rhs_norm", float("nan")):.2e}'
                f'  conv={info.get("converged", False)}'
                f'  [{info.get("status", "?")}]'
            )

        V = Vd.contiguous()
        F = F_s.int().contiguous()
        CN = CN_s.contiguous()
        V_ref = V_ref_s.contiguous()
        F_ref = F.contiguous()
        CN_ref = CN.contiguous()
        if use_normal_maps:
            UV_ref = UV_s.contiguous()
            MID_ref = (mat_id_s.to(torch.float32)
                               .view(-1, 1, 1)
                               .expand(-1, 3, 1).contiguous())
        if return_parent_mapping:
            FID_ref = FID_s.contiguous()
            BARY_ref = BARY_s.contiguous()

        final_state.update(
            V_ref=V_ref,
            face_area=face_area,
            face_target_normals=(face_target_normals
                                 if face_target_normals is not None
                                 else _face_target_normals(CN).detach()),
        )

        if return_diagnostics:
            info['level'] = int(i)
            info['edge_threshold'] = float(thr)
            diagnostics.append(dict(
                level=i,
                edge_threshold=float(thr),
                vertices=V,
                faces=F,
                corner_normals=CN,
                n_add_v=int(n_add_v),
                n_add_f=int(n_add_f),
                info=dict(info),
            ))

    out = [V, F, CN]
    if return_diagnostics:
        out.append(diagnostics)
    if return_final_energy:
        out.extend(_final_energy(
            V, F,
            V_ref=final_state['V_ref'],
            face_area=final_state['face_area'],
            face_target_normals=final_state['face_target_normals'],
            cot_clamp_min=cot_clamp_min,
            cot_clamp_max=cot_clamp_max,
        ))
    if return_parent_mapping:
        # ``FID_ref`` and ``BARY_ref`` were last refreshed at the end of
        # the most recent successful level (or initialised for the
        # source mesh when no level ran), so they always match the
        # output ``F``.
        face_parent_id = FID_ref[:, 0, 0].round().long().contiguous()
        corner_bary = BARY_ref.contiguous()
        out.extend([face_parent_id, corner_bary])
    return tuple(out)
