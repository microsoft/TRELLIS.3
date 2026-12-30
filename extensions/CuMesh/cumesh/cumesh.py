from typing import *
import math
import torch
from tqdm import tqdm
from .xatlas import Atlas
from . import _C


# Fields mirrored 1:1 between the C++ BvhOptions/BvhStats structs and the
# plain-dict form used in pickled state. Kept module-level so save/load,
# debugging, and tests can introspect the schema in one place.
_BVH_OPTIONS_FIELDS = (
    "builder", "branching_factor", "leaf_size", "max_depth", "split_axis",
    "sah_bins", "min_prims_for_sah", "spatial_eps", "refit", "verbose",
)
_BVH_STATS_FIELDS = (
    "num_nodes", "num_leaves", "num_faces", "branching_factor", "leaf_size",
    "max_depth_observed", "avg_leaf_depth", "max_leaf_prims",
    "empty_leaf_count", "node_bytes", "prim_bytes", "build_ms",
    "recommended_stack_size",
)
_SCALAR_FIELDS = (
    "attr_channels", "vertex_attr_channels",
    "num_conn_comps", "num_bound_conn_comps", "num_bound_loops",
    "bvh_is_built", "atlas_num_charts",
)
_FDG_CHILD_OFFSETS = torch.tensor([
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
], dtype=torch.int32)


def _options_to_dict(opt) -> Dict[str, Any]:
    return {k: getattr(opt, k) for k in _BVH_OPTIONS_FIELDS}


def _dict_to_options(d: Dict[str, Any]):
    opt = _C.BvhOptions()
    for k in _BVH_OPTIONS_FIELDS:
        if k in d:
            setattr(opt, k, d[k])
    return opt


def _stats_to_dict(s) -> Dict[str, Any]:
    return {k: getattr(s, k) for k in _BVH_STATS_FIELDS}


def _dict_to_stats(d: Dict[str, Any]):
    s = _C.BvhStats()
    for k in _BVH_STATS_FIELDS:
        if k in d:
            setattr(s, k, d[k])
    return s


class CuMesh:
    def __init__(self):
        self.cu_mesh = _C.CuMesh()

    def init(self, vertices: torch.Tensor, faces: torch.Tensor):
        """
        Initialize the CuMesh with vertices and faces.

        Args:
            vertices: a tensor of shape [V, 3] containing the vertex positions.
            faces: a tensor of shape [F, 3] containing the face indices.
        """
        assert vertices.ndim == 2 and vertices.shape[1] == 3, "Input vertices must be of shape [V, 3]"
        assert faces.ndim == 2 and faces.shape[1] == 3, "Input faces must be of shape [F, 3]"
        assert vertices.is_contiguous() and faces.is_contiguous(), "Input tensors must be contiguous"
        assert vertices.device == faces.device, (
            f"Input tensors must live on the same device "
            f"(got {vertices.device} vs {faces.device})"
        )
        self.cu_mesh.init(vertices, faces)
        
    @property
    def num_vertices(self) -> int:
        return self.cu_mesh.num_vertices()
    
    @property
    def num_faces(self) -> int:
        return self.cu_mesh.num_faces()
    
    @property
    def num_edges(self) -> int:
        return self.cu_mesh.num_edges()
    
    @property
    def num_boundaries(self) -> int:
        return self.cu_mesh.num_boundaries()
    
    @property
    def num_conneted_components(self) -> int:
        return self.cu_mesh.num_conneted_components()
    
    @property
    def num_boundary_conneted_components(self) -> int:
        return self.cu_mesh.num_boundary_conneted_components()
    
    @property
    def num_boundary_loops(self) -> int:
        return self.cu_mesh.num_boundary_loops()

    @property
    def device(self) -> torch.device:
        """The device on which the mesh's primary storage lives."""
        return self.cu_mesh.device()

    def to(self, device, non_blocking: bool = False) -> "CuMesh":
        """
        Move every buffer to ``device`` in place and return self so chained
        calls (``mesh.to('cpu').read()``) work like ``torch.Tensor.to``.

        Note: GPU-only ops (``signed_distance`` and most ``compute_*`` /
        ``get_*`` / ``remove_*`` methods) assert that
        the mesh is on CUDA at the C++ entry point. Move the mesh back
        with ``.to('cuda')`` before calling them.
        """
        if isinstance(device, str):
            device = torch.device(device)
        elif isinstance(device, int):
            device = torch.device("cuda", device)
        self.cu_mesh.to(device, non_blocking)
        return self

    def clear_cache(self):
        """
        Clear the cached data.
        """
        self.cu_mesh.clear_cache()

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    # State payload schema (version 1):
    #   {
    #     "version":     int from _C.CUMESH_STATE_SCHEMA_VERSION,
    #     "buffers":     Dict[str, torch.Tensor]   (uint8 byte clones),
    #     "scalars":     Dict[str, int|bool]       (see _SCALAR_FIELDS),
    #     "bvh_options": Dict[str, Any],
    #     "bvh_stats":   Dict[str, Any],
    #   }
    # Tensors are stored on whichever device the mesh lives on at save
    # time; loading honours that device (call `.to()` after if you want
    # to move). `torch.save` handles pickling the tensors natively.

    def __getstate__(self) -> Dict[str, Any]:
        return {
            "version": _C.CUMESH_STATE_SCHEMA_VERSION,
            "buffers": self.cu_mesh.state_dict(),
            "scalars": {k: getattr(self.cu_mesh, k) for k in _SCALAR_FIELDS},
            "bvh_options": _options_to_dict(self.cu_mesh.bvh_options),
            "bvh_stats": _stats_to_dict(self.cu_mesh.bvh_stats_data),
        }

    def __setstate__(self, state: Dict[str, Any], zero_copy: bool = False) -> None:
        # Reconstruct the underlying _C.CuMesh; __init__ is not called by
        # default during unpickle, so we must do this ourselves.
        if not hasattr(self, "cu_mesh"):
            self.cu_mesh = _C.CuMesh()

        version = state.get("version", None)
        expected = _C.CUMESH_STATE_SCHEMA_VERSION
        if version != expected:
            raise ValueError(
                f"CuMesh state schema version mismatch: payload={version} "
                f"expected={expected}. Re-save the mesh with the current "
                "extension build, or write a migration shim."
            )

        self.cu_mesh.load_state_dict(state["buffers"], zero_copy=zero_copy)
        for k, v in state.get("scalars", {}).items():
            if k in _SCALAR_FIELDS:
                setattr(self.cu_mesh, k, v)
        if "bvh_options" in state:
            self.cu_mesh.bvh_options = _dict_to_options(state["bvh_options"])
        if "bvh_stats" in state:
            self.cu_mesh.bvh_stats_data = _dict_to_stats(state["bvh_stats"])

    def __reduce__(self):
        # Route through __init__() so the cu_mesh handle is created before
        # __setstate__ runs. This makes copy.copy / pickle / torch.save
        # all behave identically.
        return (self.__class__, (), self.__getstate__())

    def save(self, path) -> None:
        """
        Serialize the mesh (buffers + scalar state + BVH metadata) to
        ``path`` via ``torch.save``. Tensors are written on whatever
        device they currently live on; move the mesh first with
        ``.to('cpu')`` if you want a device-portable file.
        """
        torch.save(self.__getstate__(), path)

    @classmethod
    def load(cls, path, map_location=None) -> "CuMesh":
        """
        Inverse of :meth:`save`. ``map_location`` is forwarded to
        ``torch.load`` (useful when loading a CPU snapshot directly to a
        CUDA mesh: pass ``map_location='cuda'``).
        """
        state = torch.load(path, map_location=map_location, weights_only=False)
        m = cls()
        m.__setstate__(state)
        return m

    def read(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Read the current vertices and faces from the CuMesh.

        Returns:
            A tuple of two tensors: the vertex positions and the face indices.
        """
        device = self.device
        if device.type == "cuda":
            with torch.cuda.device(device):
                current = torch.cuda.current_stream(device)
                default = torch.cuda.default_stream(device)
                if current != default:
                    # Native read uses default-stream copies. Keep its temporary
                    # tensors alive until those copies finish before switching back.
                    current.synchronize()
                    with torch.cuda.stream(default):
                        result = self.cu_mesh.read()
                    default.synchronize()
                    for tensor in result:
                        tensor.record_stream(current)
                    return result
        return self.cu_mesh.read()
    
    def read_face_normals(self) -> torch.Tensor:
        """
        Read the normals of the faces from the CuMesh.

        Returns:
            The face normals as an [F, 3] tensor.
        """
        return self.cu_mesh.read_face_normals()
    
    def read_vertex_normals(self) -> torch.Tensor:
        """
        Read the normals of the vertices from the CuMesh.

        Returns:
            The vertex normals as an [V, 3] tensor.
        """
        return self.cu_mesh.read_vertex_normals()

    def read_edge_normals(self) -> torch.Tensor:
        """
        Read the normals of the edges from the CuMesh.

        Returns:
            The edge normals as an [E, 3] tensor.
        """
        return self.cu_mesh.read_edge_normals()
    
    def read_edges(self) -> torch.Tensor:
        """
        Read the edges of the mesh from the CuMesh.

        Returns:
            A tensor of shape [E, 2] containing the edge indices.
        """
        return self.cu_mesh.read_edges()
    
    def read_boundaries(self) -> torch.Tensor:
        """
        Read the boundary edges of the mesh from the CuMesh.

        Returns:
            A tensor of shape [B] containing the boundary edge indices.
        """
        return self.cu_mesh.read_boundaries()
    
    
    def read_manifold_face_adjacency(self) -> torch.Tensor:
        """
        Read the manifold face adjacency from the CuMesh.

        Returns:
            A tensor of shape [M, 2] containing the manifold face adjacency.
        """
        return self.cu_mesh.read_manifold_face_adjacency()
    
    def read_manifold_boundary_adjacency(self) -> torch.Tensor:
        """
        Read the manifold boundary adjacency from the CuMesh.

        Returns:
            A tensor of shape [M, 2] containing the manifold boundary adjacency.
        """
        return self.cu_mesh.read_manifold_boundary_adjacency()
    
    def read_connected_components(self) -> Tuple[int, torch.Tensor]:
        """
        Read the connected component IDs for each face.

        Returns:
            A tuple of two values:
                - the number of connected components
                - a tensor of shape [F] containing the connected component ID for each face.
        """
        return self.cu_mesh.read_connected_components()
    
    def read_boundary_connected_components(self) -> Tuple[int, torch.Tensor]:
        """
        Read the connected component IDs for each boundary edge.

        Returns:
            A tuple of two values:
                - the number of connected components
                - a tensor of shape [E] containing the connected component ID for each boundary edge.
        """
        return self.cu_mesh.read_boundary_connected_components()
    
    def read_boundary_loops(self) -> Tuple[int, torch.Tensor, torch.Tensor]:
        """
        Read the boundary loops of the mesh.

        Returns:
            A tuple of three values:
                - the number of boundary loops
                - a tensor of shape [L] containing the indices of the boundary edges in each loop.
                - a tensor of shape [N_loops + 1] containing the offsets of the boundary edges in each loop.
        """
        return self.cu_mesh.read_boundary_loops()
    
    def read_all_cache(self) -> Dict[str, torch.Tensor]:
        """
        Read all cached data.

        Returns:
            A dictionary of cached data.
        """
        return self.cu_mesh.read_all_cache()
    
    def compute_face_normals(self):
        """
        Compute the normals of the faces.
        """
        self.cu_mesh.compute_face_normals()
    
    def compute_vertex_normals(self):
        """
        Compute the normals of the vertices.
        """
        self.cu_mesh.compute_vertex_normals()

    def compute_edge_normals(self):
        """
        Compute the Bærentzen-Aanæs edge pseudonormal: sum of
        incident face unit normals, normalised. Requires face_normals
        and edge2face adjacency (computed lazily if missing).
        """
        self.cu_mesh.compute_edge_normals()

    def cotangent_laplacian(
        self,
        normalization: str = "row",
        preserve_boundary: bool = False,
        cotangent_limit: float = 100.0,
    ) -> torch.Tensor:
        """Evaluate the cotangent Laplacian of the vertex positions.

        Negative cotangents from obtuse corners are clamped to zero and
        positive cotangents are capped by ``cotangent_limit``. This makes
        the explicit filters stable on non-Delaunay and sliver triangles.

        Args:
            normalization: ``"row"`` returns the dimensionless weighted
                neighbor displacement used by the smoothing methods.
                ``"area"`` applies the barycentric mass matrix and returns
                the FEM Laplace-Beltrami operator, with units of inverse
                length.
            preserve_boundary: Return zero at open-boundary vertices.
            cotangent_limit: Maximum per-corner cotangent weight.

        Returns:
            A CUDA float32 tensor of shape ``[V, 3]``.
        """
        if normalization not in ("row", "area"):
            raise ValueError("normalization must be 'row' or 'area'")
        return self.cu_mesh.cotangent_laplacian(
            normalization,
            bool(preserve_boundary),
            float(cotangent_limit),
        )

    def cotangent_smooth(
        self,
        iterations: int = 1,
        step_size: float = 0.5,
        preserve_boundary: bool = True,
        cotangent_limit: float = 100.0,
    ) -> None:
        """Apply row-normalized cotangent smoothing on CPU or CUDA in place.

        ``step_size`` is dimensionless because each cotangent stencil is
        normalized by its weight sum. All geometry-derived caches are
        invalidated after the final iteration; topology and attributes are
        unchanged.
        """
        self.cu_mesh.cotangent_smooth(
            int(iterations),
            float(step_size),
            bool(preserve_boundary),
            float(cotangent_limit),
        )

    def taubin_smooth(
        self,
        iterations: int = 10,
        lambda_: float = 0.5,
        mu: float = -0.53,
        preserve_boundary: bool = True,
        cotangent_limit: float = 100.0,
    ) -> None:
        """Apply Taubin cotangent smoothing on CPU or CUDA in place.

        One iteration performs a positive ``lambda_`` pass followed by a
        negative ``mu`` pass. The defaults are the standard low-pass pair
        ``(0.5, -0.53)`` for a row-normalized Laplacian.
        """
        self.cu_mesh.taubin_smooth(
            int(iterations),
            float(lambda_),
            float(mu),
            bool(preserve_boundary),
            float(cotangent_limit),
        )

    def implicit_cotangent_smooth(
        self,
        time_step: float,
        iterations: int = 1,
        cg_max_iterations: int = 200,
        cg_tolerance: float = 1e-5,
        preserve_boundary: bool = True,
        cotangent_limit: float = 100.0,
    ) -> None:
        """Apply backward-Euler cotangent flow on CPU or CUDA in place.

        Each outer iteration freezes the current cotangent stiffness ``K``
        and barycentric mass ``M``, then solves
        ``(M + time_step * K) X_new = M X_old`` with a matrix-free,
        Jacobi-preconditioned conjugate-gradient iteration. Unlike the
        row-normalized explicit filters, ``time_step`` has units of length
        squared and therefore controls an approximate physical smoothing
        radius ``sqrt(time_step)`` across nonuniform mesh densities.

        Args:
            time_step: Positive backward-Euler time step in mesh-units
                squared.
            iterations: Number of nonlinear outer steps. Cotangents and
                vertex masses are recomputed after each step.
            cg_max_iterations: Maximum PCG iterations per outer step.
            cg_tolerance: Relative preconditioned-residual tolerance.
            preserve_boundary: Hold open-boundary vertices fixed.
            cotangent_limit: Maximum non-negative per-corner cotangent.
        """
        self.cu_mesh.implicit_cotangent_smooth(
            float(time_step),
            int(iterations),
            int(cg_max_iterations),
            float(cg_tolerance),
            bool(preserve_boundary),
            float(cotangent_limit),
        )

    def build_bvh(
        self,
        builder: str = "median",
        branching_factor: int = 4,
        leaf_size: int = 8,
        max_depth: int = 0,
        split_axis: str = "variance",
        sah_bins: int = 16,
        min_prims_for_sah: int = 32,
        spatial_eps: float = 0.0,
        refit: bool = False,
        verbose: bool = False,
    ):
        """Build the embedded face BVH used by :meth:`closest_points`.

        The first implementation supports ``builder='median'`` and
        ``branching_factor`` 2 or 4. ``max_depth=0`` means unlimited.
        """
        self.cu_mesh.build_bvh(
            builder,
            int(branching_factor),
            int(leaf_size),
            int(max_depth),
            split_axis,
            int(sah_bins),
            int(min_prims_for_sah),
            float(spatial_eps),
            bool(refit),
            bool(verbose),
        )

    def bvh_stats(self) -> Dict[str, float]:
        """Return scalar statistics for the embedded BVH."""
        return dict(self.cu_mesh.bvh_stats())

    def closest_points(
        self,
        points: torch.Tensor,
        return_distance: bool = True,
        return_point: bool = True,
        return_barycentric: bool = True,
        return_hit: bool = True,
        stack_policy: str = "auto",
        stack_size: int = 0,
        max_static_stack: int = 128,
        hit_eps: float = 1e-6,
        initial_max_distance: float = 0.0,
        tie_break: str = "vertex_edge_face_then_min_id",
        norm: str = "l2",
    ) -> Dict[str, torch.Tensor]:
        """Query closest points against the embedded BVH.

        Returns a dict containing any requested fields among ``distance``,
        ``point``, ``barycentric``, ``hit_type``, ``hit_index`` and
        ``face_id``. Hit type encoding is 0=face, 1=edge, 2=vertex; the
        ``hit_index`` is the corresponding CuMesh face/edge/vertex index.

        ``norm`` selects the metric used to choose the closest point:
        ``'l2'`` (default, Euclidean), ``'l1'`` (Manhattan), or ``'linf'``
        (Chebyshev / max-axis). In the non-L2 modes the returned ``point``
        is the closest point under that metric (which differs from the
        L2-closest point on triangle interiors and edges) and ``distance``
        is the corresponding linear norm ``|p - q|_1`` or
        ``max_i |p_i - q_i|``.
        """
        assert points.ndim == 2 and points.shape[1] == 3, \
            "points must have shape [N, 3]"
        assert points.dtype == torch.float32, "points must be float32"
        mesh_device = self.device
        assert points.device == mesh_device, (
            f"points must live on the same device as the mesh "
            f"(got {points.device} vs {mesh_device})"
        )
        assert norm in ("l2", "l1", "linf"), \
            f"norm must be 'l2', 'l1' or 'linf', got {norm!r}"
        outputs = self.cu_mesh.closest_points(
            points.contiguous(),
            bool(return_distance),
            bool(return_point),
            bool(return_barycentric),
            bool(return_hit),
            stack_policy,
            int(stack_size),
            int(max_static_stack),
            float(hit_eps),
            float(initial_max_distance),
            tie_break,
            norm,
        )
        distance, point, barycentric, hit_type, hit_index, face_id = outputs
        result: Dict[str, torch.Tensor] = {}
        if return_distance:
            result["distance"] = distance
        if return_point:
            result["point"] = point
        if return_barycentric:
            result["barycentric"] = barycentric
        if return_hit:
            result["hit_type"] = hit_type
            result["hit_index"] = hit_index
            result["face_id"] = face_id
        return result

    def closest_vertices_and_edges(
        self,
        points: torch.Tensor,
        stack_policy: str = "auto",
        stack_size: int = 0,
        max_static_stack: int = 128,
        tie_eps: float = 1e-6,
    ) -> Dict[str, torch.Tensor]:
        """Query independently closest referenced vertices and mesh edges.

        The existing face BVH is traversed once for both primitive classes.
        Vertices not referenced by a face are intentionally excluded.
        """
        assert points.ndim == 2 and points.shape[1] == 3, \
            "points must have shape [N, 3]"
        assert points.dtype == torch.float32, "points must be float32"
        assert points.device == self.device, (
            f"points must live on the same device as the mesh "
            f"(got {points.device} vs {self.device})"
        )
        outputs = self.cu_mesh.closest_vertices_and_edges(
            points.contiguous(),
            stack_policy,
            int(stack_size),
            int(max_static_stack),
            float(tie_eps),
        )
        keys = (
            "vertex_distance", "vertex_point", "vertex_id",
            "edge_distance", "edge_point", "edge_id",
        )
        return dict(zip(keys, outputs))

    def _prepare_flexible_dual_grid_args(self, voxel_size, grid_size, aabb, device):
        assert voxel_size is not None or grid_size is not None, "Either voxel_size or grid_size must be provided"

        if voxel_size is not None:
            if isinstance(voxel_size, (float, int)):
                voxel_size = [voxel_size, voxel_size, voxel_size]
            voxel_size = torch.as_tensor(voxel_size, dtype=torch.float32, device=device).contiguous()
            assert voxel_size.ndim == 1 and voxel_size.shape[0] == 3, "voxel_size must have shape [3]"
        if grid_size is not None:
            if isinstance(grid_size, int):
                grid_size = [grid_size, grid_size, grid_size]
            grid_size = torch.as_tensor(grid_size, dtype=torch.int32, device=device).contiguous()
            assert grid_size.ndim == 1 and grid_size.shape[0] == 3, "grid_size must have shape [3]"
        if aabb is not None:
            aabb = torch.as_tensor(aabb, dtype=torch.float32, device=device).contiguous()
            assert aabb.shape == (2, 3), "aabb must have shape [2, 3]"

        if aabb is None:
            vertices, _ = self.read()
            min_xyz = vertices.min(dim=0).values
            max_xyz = vertices.max(dim=0).values
            if voxel_size is not None:
                padding = torch.ceil((max_xyz - min_xyz) / voxel_size) * voxel_size - (max_xyz - min_xyz)
                min_xyz = min_xyz - padding * 0.5
                max_xyz = max_xyz + padding * 0.5
            if grid_size is not None:
                padding = (max_xyz - min_xyz) / (grid_size.float() - 1.0)
                min_xyz = min_xyz - padding * 0.5
                max_xyz = max_xyz + padding * 0.5
            aabb = torch.stack([min_xyz, max_xyz], dim=0).contiguous()

        if voxel_size is None:
            voxel_size = ((aabb[1] - aabb[0]) / grid_size.float()).contiguous()
        if grid_size is None:
            grid_size = ((aabb[1] - aabb[0]) / voxel_size).round().int().contiguous()
        assert (grid_size > 0).all(), "grid_size must be positive"

        grid_range = torch.stack([torch.zeros_like(grid_size), grid_size], dim=0).contiguous()
        return voxel_size, grid_size, aabb, grid_range

    def _mesh_to_flexible_dual_grid_cpu(
        self,
        voxel_size=None,
        grid_size=None,
        aabb=None,
        face_weight: float = 1.0,
        boundary_weight: float = 1.0,
        regularization_weight: float = 0.1,
        timing: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.device.type == "cpu", "mesh_to_flexible_dual_grid requires a CPU mesh"
        voxel_size, _, aabb, grid_range = self._prepare_flexible_dual_grid_args(
            voxel_size, grid_size, aabb, torch.device("cpu"))
        vertices, faces = self.read()
        local_mesh = CuMesh()
        local_mesh.init((vertices - aabb[0].reshape(1, 3)).contiguous(), faces.int().contiguous())
        return local_mesh.cu_mesh.flexible_dual_grid_cpu(
            voxel_size,
            grid_range,
            float(face_weight),
            float(boundary_weight),
            float(regularization_weight),
            bool(timing),
        )

    def mesh_to_flexible_dual_grid(
        self,
        voxel_size=None,
        grid_size=None,
        aabb=None,
        face_weight: float = 1.0,
        boundary_weight: float = 1.0,
        regularization_weight: float = 0.1,
        timing: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build a flexible dual grid, dispatching to CPU or CUDA by mesh device.

        Provide either ``voxel_size`` or ``grid_size`` and optionally ``aabb``.
        Returns ``(coords, dual_vertices, intersected_flag)``.
        """
        if self.device.type == "cuda":
            return self._mesh_to_flexible_dual_grid_cuda(
                voxel_size=voxel_size,
                grid_size=grid_size,
                aabb=aabb,
                face_weight=face_weight,
                boundary_weight=boundary_weight,
                regularization_weight=regularization_weight,
                timing=timing,
            )
        return self._mesh_to_flexible_dual_grid_cpu(
            voxel_size=voxel_size,
            grid_size=grid_size,
            aabb=aabb,
            face_weight=face_weight,
            boundary_weight=boundary_weight,
            regularization_weight=regularization_weight,
            timing=timing,
        )

    def flexible_dual_grid_cuda_raw(
        self,
        target_coords: torch.Tensor,
        voxel_size,
        grid_range,
        grid_origin=None,
        face_weight: float = 1.0,
        boundary_weight: float = 1.0,
        regularization_weight: float = 0.1,
        timing: bool = False,
        stack_size: int = 0,
        max_static_stack: int = 128,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Raw CUDA flexible-dual-grid extraction for explicit target voxels.

        The mesh must be CUDA-resident. A face BVH is built lazily if needed.
        The implementation builds a compact voxel-to-triangle candidate list,
        accumulates QEM contributions with one CUDA thread per candidate pair,
        and solves one dual vertex per target voxel. ``target_coords`` must be
        an int32 CUDA tensor of shape ``[N, 3]`` in the same voxel coordinate
        frame as ``grid_range``. ``grid_origin`` is the world-space position of
        voxel coordinate ``(0, 0, 0)``; it defaults to zero for local-grid callers.
        """
        assert target_coords.ndim == 2 and target_coords.shape[1] == 3, \
            "target_coords must have shape [N, 3]"
        assert target_coords.dtype == torch.int32, "target_coords must be int32"
        assert target_coords.device == self.device, (
            f"target_coords must live on the same device as the mesh "
            f"(got {target_coords.device} vs {self.device})"
        )
        if not isinstance(voxel_size, torch.Tensor):
            voxel_size = torch.tensor(voxel_size, dtype=torch.float32)
        voxel_size = voxel_size.to(dtype=torch.float32).contiguous()
        if not isinstance(grid_range, torch.Tensor):
            grid_range = torch.tensor(grid_range, dtype=torch.int32)
        grid_range = grid_range.to(dtype=torch.int32).contiguous()
        if grid_origin is None:
            grid_origin = torch.zeros(3, dtype=torch.float32, device=self.device)
        elif not isinstance(grid_origin, torch.Tensor):
            grid_origin = torch.tensor(grid_origin, dtype=torch.float32)
        grid_origin = grid_origin.to(dtype=torch.float32).contiguous()
        assert grid_origin.ndim == 1 and grid_origin.shape[0] == 3, "grid_origin must have shape [3]"
        return self.cu_mesh.flexible_dual_grid_cuda_raw(
            target_coords.contiguous(),
            voxel_size,
            grid_range,
            grid_origin,
            float(face_weight),
            float(boundary_weight),
            float(regularization_weight),
            bool(timing),
            int(stack_size),
            int(max_static_stack),
        )

    def _mesh_to_flexible_dual_grid_cuda(
        self,
        voxel_size=None,
        grid_size=None,
        aabb=None,
        face_weight: float = 1.0,
        boundary_weight: float = 1.0,
        regularization_weight: float = 0.1,
        timing: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.device.type == "cuda", "mesh_to_flexible_dual_grid requires a CUDA mesh"
        device = self.device
        voxel_size, grid_size, aabb, grid_range = self._prepare_flexible_dual_grid_args(
            voxel_size, grid_size, aabb, device)

        if timing:
            print("Building BVH for FDG target selection...")
        if not self.cu_mesh.bvh_is_built:
            self.build_bvh()

        offsets = _FDG_CHILD_OFFSETS.to(device)

        base_grid_size = grid_size.clone()
        while int(base_grid_size.max().item()) > 32:
            assert bool((base_grid_size % 2 == 0).all()), "grid_size must reduce to <=32 by powers of two"
            base_grid_size //= 2

        coords = torch.stack(torch.meshgrid(
            torch.arange(int(base_grid_size[0].item()), device=device, dtype=torch.int32),
            torch.arange(int(base_grid_size[1].item()), device=device, dtype=torch.int32),
            torch.arange(int(base_grid_size[2].item()), device=device, dtype=torch.int32),
            indexing="ij",
        ), dim=-1).reshape(-1, 3).contiguous()

        pbar = tqdm(
            total=int(torch.log2((grid_size // base_grid_size).max().float()).item()) + 1,
            desc="Building FDG target voxels",
            disable=not timing,
        )

        current_grid_size = base_grid_size
        while True:
            current_voxel_size = ((aabb[1] - aabb[0]) / current_grid_size.float()).contiguous()
            pts = (aabb[0].reshape(1, 3) + (coords.float() + 0.5) * current_voxel_size).float().contiguous()
            distances = self.closest_points(
                pts,
                return_distance=True,
                return_point=False,
                return_barycentric=False,
                return_hit=False,
                norm="linf",
            )["distance"]

            keep = distances <= (0.50001 * float(current_voxel_size.max().item()))
            coords = coords[keep]

            if bool((current_grid_size >= grid_size).all()):
                break

            current_grid_size *= 2
            coords = (coords * 2).unsqueeze(1) + offsets.unsqueeze(0)
            coords = coords.reshape(-1, 3).contiguous()
            pbar.update(1)

        pbar.update(1)
        pbar.close()

        if timing:
            print(f"FDG target voxels: {coords.shape[0]}")
        coords, dual_vertices, intersected = self.flexible_dual_grid_cuda_raw(
            coords.contiguous(),
            voxel_size,
            grid_range,
            grid_origin=aabb[0],
            face_weight=face_weight,
            boundary_weight=boundary_weight,
            regularization_weight=regularization_weight,
            timing=timing,
        )
        return coords, dual_vertices, intersected

    def signed_distance(
        self,
        points: torch.Tensor,
        return_point: bool = False,
        return_hit: bool = False,
        stack_policy: str = "auto",
        stack_size: int = 0,
        max_static_stack: int = 128,
        hit_eps: float = 1e-6,
        initial_max_distance: float = 0.0,
        tie_break: str = "vertex_edge_face_then_min_id",
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Watertight signed distance via Baerentzen-Aanaes pseudonormals.

        For each query point ``p`` finds the closest surface point ``q`` and
        the feature it lies on (face / edge / vertex) using the embedded BVH,
        then signs the unsigned distance by ``sign(dot(p - q, n))`` where
        ``n`` is the corresponding feature pseudonormal:

        * face   -> face unit normal
        * edge   -> normalised sum of the two incident face normals
        * vertex -> angle-weighted sum of incident face unit normals

        On a closed manifold this is exact (positive outside, negative inside).
        Face / vertex / edge normals are computed lazily if not already cached.

        Args:
            points: ``[N, 3]`` float32 CUDA tensor of query positions.
            return_point: if True, also return the closest surface point.
            return_hit: if True, also return ``hit_type`` and ``hit_index``.
            Other args forwarded to :meth:`closest_points`.

        Returns:
            If neither ``return_point`` nor ``return_hit`` is set, a single
            ``[N]`` float32 tensor of signed distances. Otherwise a dict with
            keys ``signed_distance`` (and optionally ``point``, ``hit_type``,
            ``hit_index``, ``face_id``).
        """
        assert points.ndim == 2 and points.shape[1] == 3, \
            "points must have shape [N, 3]"
        assert points.dtype == torch.float32, "points must be float32"
        assert points.is_cuda, "points must be a CUDA tensor"

        # Lazily compute the three pseudonormal buffers.
        if self.read_face_normals().numel() == 0:
            self.compute_face_normals()
        if self.read_vertex_normals().numel() == 0:
            self.compute_vertex_normals()
        if self.read_edge_normals().numel() == 0:
            self.compute_edge_normals()
        fn = self.read_face_normals()      # [F, 3]
        vn = self.read_vertex_normals()    # [V, 3]
        en = self.read_edge_normals()      # [E, 3]

        cp = self.closest_points(
            points,
            return_distance=False,
            return_point=True,
            return_barycentric=False,
            return_hit=True,
            stack_policy=stack_policy,
            stack_size=stack_size,
            max_static_stack=max_static_stack,
            hit_eps=hit_eps,
            initial_max_distance=initial_max_distance,
            tie_break=tie_break,
        )
        q = cp["point"]                    # [N, 3]
        hit_type = cp["hit_type"]          # [N] int
        hit_index = cp["hit_index"].long() # [N]
        face_id = cp["face_id"].long()     # [N]

        N = points.shape[0]
        n = torch.empty((N, 3), dtype=torch.float32, device=points.device)
        mask_face = hit_type == 0          # BVH_HIT_FACE
        mask_edge = hit_type == 1          # BVH_HIT_EDGE
        mask_vert = hit_type == 2          # BVH_HIT_VERTEX
        if mask_face.any():
            n[mask_face] = fn[face_id[mask_face]]
        if mask_edge.any():
            n[mask_edge] = en[hit_index[mask_edge]]
        if mask_vert.any():
            n[mask_vert] = vn[hit_index[mask_vert]]

        diff = points - q
        dist = diff.norm(dim=1)            # unsigned distance
        sign = torch.sign((diff * n).sum(dim=1))
        # Points exactly on the surface get sign 0; treat as outside (+0).
        signed = sign * dist

        if not return_point and not return_hit:
            return signed
        out: Dict[str, torch.Tensor] = {"signed_distance": signed}
        if return_point:
            out["point"] = q
        if return_hit:
            out["hit_type"] = cp["hit_type"]
            out["hit_index"] = cp["hit_index"]
            out["face_id"] = cp["face_id"]
        return out

    def get_vertex_face_adjacency(self):
        """
        Compute the vertex to face adjacency.
        """
        self.cu_mesh.get_vertex_face_adjacency()
        
    def get_edges(self):
        """
        Compute the edges of the mesh.
        """
        self.cu_mesh.get_edges()
        
    def get_edge_face_adjacency(self):
        """
        Compute the edge to face adjacency.
        """
        self.cu_mesh.get_edge_face_adjacency()
        
    def get_vertex_edge_adjacency(self):
        """
        Compute the vertex to edge adjacency.
        """
        self.cu_mesh.get_vertex_edge_adjacency()
        
    def get_boundary_info(self):
        """
        Compute the boundary information of the mesh.
        """
        self.cu_mesh.get_boundary_info()
        
    def get_vertex_boundary_adjacency(self):
        """
        Compute the vertex to boundary adjacency.
        """
        self.cu_mesh.get_vertex_boundary_adjacency()
        
    def get_manifold_face_adjacency(self):
        """
        Compute the manifold face adjacency.
        """
        self.cu_mesh.get_manifold_face_adjacency()
        
    def get_manifold_boundary_adjacency(self):
        """
        Compute the manifold boundary adjacency.
        """
        self.cu_mesh.get_manifold_boundary_adjacency()
        
    def get_connected_components(self):
        """
        Compute the connected components of the mesh.
        """
        self.cu_mesh.get_connected_components()
        
    def get_boundary_connected_components(self):
        """
        Compute the connected components of the boundary of the mesh.
        """
        self.cu_mesh.get_boundary_connected_components()
        
    def get_boundary_loops(self):
        """
        Compute the boundary loops of the mesh.
        """
        self.cu_mesh.get_boundary_loops()
        
    def remove_faces(self, face_mask: torch.Tensor):
        """
        Remove faces from the mesh.

        Args:
            face_mask: a boolean tensor of shape [F] indicating which faces to remove.
        """
        assert face_mask.ndim == 1 and face_mask.shape[0] == self.num_faces, "face_mask must be a boolean tensor of shape [F]"
        assert face_mask.is_contiguous() and face_mask.is_cuda, "face_mask must be a CUDA tensor"
        assert face_mask.dtype == torch.bool, "face_mask must be a boolean tensor"
        self.cu_mesh.remove_faces(face_mask)
    
    def remove_unreferenced_vertices(self):
        """
        Remove unreferenced vertices from the mesh.
        """
        self.cu_mesh.remove_unreferenced_vertices()
        
    def remove_duplicate_faces(self):
        """
        Remove duplicate faces from the mesh.
        """
        self.cu_mesh.remove_duplicate_faces()
        
    def remove_degenerate_faces(self, abs_thresh: float=1e-24, rel_thresh: float=1e-12):
        """
        Remove degenerate faces from the mesh.

        Args:
            abs_thresh: absolute area threshold below which a face is considered degenerate.
            rel_thresh: relative area to square of the longest edge threshold below which a face is considered degenerate.
                Note that a face is considered degenerate if both the absolute and relative conditions are met.
        """
        self.cu_mesh.remove_degenerate_faces(abs_thresh, rel_thresh)
        
    def fill_holes(self, max_hole_perimeter: float=3e-2):
        """
        Fill holes in the mesh.

        Args:
            max_hole_perimeter: the maximum perimeter of a hole to fill.
        """
        self.cu_mesh.fill_holes(max_hole_perimeter)

    def fill_holes_fast(self, max_hole_perimeter: float=3e-2):
        """Fill holes exactly, without constructing the full mesh edge table.

        Opt-in GPU boundary discovery preserves the existing strict perimeter
        threshold, loop centers, winding, and original faces/vertices. High
        outgoing vertex degree (>128) falls back to the existing native path.
        No assumptions about face order or manifoldness are required.
        """
        with torch.cuda.device(self.device):
            self.cu_mesh.fill_holes_fast(max_hole_perimeter)
        
    def repair_non_manifold_edges(self):
        """
        Repair Non-manifold edges by splitting vertices.
        This creates duplicate vertices with the same coordinates.
        """
        self.cu_mesh.repair_non_manifold_edges()

    def remove_non_manifold_faces(self):
        """
        Remove faces on non-manifold edges.
        For each non-manifold edge (shared by >2 faces), only keep the first 2 faces.
        This repairs non-manifold edges by deleting faces instead of splitting vertices.
        """
        self.cu_mesh.remove_non_manifold_faces()
        
    def remove_small_connected_components(self, min_area: float):
        """
        Repair Non-manifold edges by splitting edges
        
        Args:
            min_area: the minimum area of a connected component to keep.
        """
        self.cu_mesh.remove_small_connected_components(min_area)
        
    def unify_face_orientations(self):
        """
        Unify the orientations of the faces.
        """
        self.cu_mesh.unify_face_orientations()
    
    def simplify(self, target_num_faces: int, verbose: bool=False, options: dict={}):
        """
        Simplifies the mesh using a fast approximation algorithm with gpu acceleration.

        Args:
            target_num_faces: the target number of faces to simplify to.
            verbose: whether to print the progress of the simplification.
            options: a dictionary of options for the simplification algorithm.

                - ``thresh`` (float): initial collapse-cost threshold. Default
                  ``1e-8`` for the absolute path, ``1e-3`` when
                  ``normalize_by_area=True``. Multiplied per round by
                  ``thresh_growth`` whenever the per-round face removal
                  rate falls below ``stuck_ratio``.
                - ``thresh_growth`` (float, default ``2.0``): factor by
                  which ``thresh`` is multiplied when the simplification
                  appears to stall. Larger values give faster but coarser
                  ramps; smaller values give finer control.
                - ``stuck_ratio`` (float, default ``1e-2``): if the
                  fraction of faces removed in a round falls below this
                  value, ``thresh`` is grown by ``thresh_growth``.
                - ``lambda_edge_length`` (float, default ``1e-2``): weight for
                  the squared edge-length penalty.
                - ``lambda_skinny`` (float, default ``1e-3``): weight for the
                  skinny-triangle penalty (post-collapse mean ratio).
                - ``normalize_by_area`` (bool, default ``False``): when ``True``,
                  divide the QEM term of each edge's collapse cost by the
                  edge's 1-ring area (deduplicated sum of incident face
                  areas around both endpoints). The QEM term becomes a
                  dimensionless local curvature² measure and is therefore
                  scale-invariant and density-adaptive (sparse regions
                  collapse earlier than dense ones). The
                  ``lambda_edge_length`` and ``lambda_skinny`` terms are
                  not normalised and retain their absolute length² units,
                  so they continue to act as scale-aware regularisers.
        """
        assert isinstance(target_num_faces, int) and target_num_faces > 0, "target_num_faces must be a positive integer"

        num_face = self.cu_mesh.num_faces()
        if num_face <= target_num_faces:
            return
        
        if verbose:
            pbar = tqdm(total=num_face-target_num_faces, desc="Simplifying", disable=not verbose)

        normalize_by_area = options.get('normalize_by_area', False)
        thresh = options.get('thresh', 1e-3 if normalize_by_area else 1e-8)
        thresh_growth = options.get('thresh_growth', 2.0)
        stuck_ratio = options.get('stuck_ratio', 1e-2)
        lambda_edge_length = options.get('lambda_edge_length', 1e-2)
        lambda_skinny = options.get('lambda_skinny', 1e-3)
        while True:
            if verbose:
                pbar.set_description(f"Simplifying [thres={thresh:.2e}]")
            
            new_num_vert, new_num_face = self.cu_mesh.simplify_step(
                lambda_edge_length, lambda_skinny, thresh, normalize_by_area, False)
            
            if verbose:
                pbar.update(num_face - max(target_num_faces, new_num_face))

            if new_num_face <= target_num_faces:
                break
            
            del_num_face = num_face - new_num_face
            if del_num_face / num_face < stuck_ratio:
                thresh *= thresh_growth
            num_face = new_num_face
            
        if verbose:
            pbar.close()
            
    def compute_charts(
        self,
        threshold_cone_half_angle_rad: float=math.radians(90),
        refine_iterations: int=100,
        global_iterations: int=3,
        smooth_strength: float=1,
        area_penalty_weight: float=0.1,
        perimeter_area_ratio_weight: float=0.0001,
    ):
        """
        Compute the atlas charts.

        Args:
            threshold_cone_half_angle_rad: The threshold for the cone half angle in radians.
            refine_iterations: The number of refinement iterations.
            smooth_strength: The strength of chart boundary smoothing.
            area_penalty_weight: Coefficient for chart size penalty. Cost += Area * weight.
                                 Prevents charts from becoming too large if > 0, 
                                 or encourages larger charts if < 0 (though usually used to penalize size variance).
            perimeter_area_ratio_weight: Coefficient for shape irregularity (long-strip) penalty. 
                                         Cost += (Perimeter / Area) * weight.
                                         Higher values penalize long strips and encourage circular/compact shapes.
        """
        self.cu_mesh.compute_charts(
            threshold_cone_half_angle_rad,
            refine_iterations,
            global_iterations,
            smooth_strength,
            area_penalty_weight,
            perimeter_area_ratio_weight
        )
        
    def read_atlas_charts(self) -> Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Read the atlas chart IDs for each face.
        
        Returns:
            A tuple of two values:
                - the number of charts
                - a tensor of shape [F] containing the chart ID for each face.
                - a tensor of shape [V] containing the vertex map
                - a tensor of shape [F, 3] containing the chart faces
                - a tensor of shape [C+1] containing the offsets of the chart vertices in the vertices tensor.
                - a tensor of shape [C+1] containing the offsets of the chart faces in the faces tensor.
        """
        return self.cu_mesh.read_atlas_charts()
    
    def set_corner_attrs(self, attrs: torch.Tensor):
        """
        Set per-face per-corner attributes (e.g. corner normals concatenated
        with UVs along the channel dim).

        Args:
            attrs: a contiguous tensor of shape [F, 3, C], float32, on the
                mesh device. The leading 3 channels are interpreted as the
                corner normal by methods such as ``compute_vertex_metric``.
        """
        assert attrs.ndim == 3 and attrs.shape[0] == self.num_faces and attrs.shape[1] == 3, \
            f"corner attrs must be [F, 3, C], got {tuple(attrs.shape)}"
        assert attrs.dtype == torch.float32, "corner attrs must be float32"
        assert attrs.device == self.device and attrs.is_contiguous(), \
            "corner attrs must be contiguous and on the mesh device"
        self.cu_mesh.set_corner_attrs(attrs)

    def read_corner_attrs(self) -> torch.Tensor:
        """
        Read the per-face per-corner attributes.

        Returns:
            A tensor of shape [F, 3, C], float32, on the mesh device.
        """
        return self.cu_mesh.read_corner_attrs()

    @property
    def num_attr_channels(self) -> int:
        return self.cu_mesh.num_attr_channels()

    def set_vertex_attrs(self, attrs: torch.Tensor):
        """
        Set per-vertex attributes (e.g. per-vertex colors, scalar fields,
        latents). Midpoint rows created by ``adaptive_subdivide`` are filled
        with the simple average of the two endpoint rows.

        Args:
            attrs: a tensor of shape [V, Cv], float32, CUDA.
        """
        assert attrs.ndim == 2 and attrs.shape[0] == self.num_vertices, \
            f"vertex attrs must be [V, Cv], got {tuple(attrs.shape)}"
        assert attrs.dtype == torch.float32, "vertex attrs must be float32"
        assert attrs.is_cuda and attrs.is_contiguous(), \
            "vertex attrs must be a contiguous CUDA tensor"
        self.cu_mesh.set_vertex_attrs(attrs)

    def read_vertex_attrs(self) -> torch.Tensor:
        """
        Read the per-vertex attributes.

        Returns:
            A tensor of shape [V, Cv], float32, CUDA.
        """
        return self.cu_mesh.read_vertex_attrs()

    @property
    def num_vertex_attr_channels(self) -> int:
        return self.cu_mesh.num_vertex_attr_channels()

    def compute_vertex_metric(self,
                              weight_by_angle: bool = True
                              ) -> Tuple[torch.Tensor, torch.Tensor,
                                         torch.Tensor, torch.Tensor]:
        """Compute per-vertex local geometry channels for the unbake /
        displacement pipeline.

        Returns a 4-tuple (all CUDA float32):

        1. ``shape`` -- (V, 3, 3) SPD ``M_v`` with ``lambda_max == 1``.
           Built as ``Sum_c w_shape * n n^T`` from the incident corner
           normals (leading 3 channels of the previously-set
           ``corner_attrs``), then divided by its largest eigenvalue.
           ``w_shape`` is the interior corner angle (radians) when
           ``weight_by_angle=True``, otherwise 1. Its image equals the
           subspace spanned by the incident corner normals (rank 1 / 2 / 3
           for smooth / hard-edge / corner vertices), making it a natural
           displacement basis ``delta_v = M_v t_v`` with ``|delta_v| =
           O(|t_v|)``.
        2. ``star_area`` -- (V,) Sum of incident face areas.
        3. ``min_face_area`` -- (V,) Min of incident face areas.
        4. ``min_edge_length`` -- (V,) Min over edges incident to ``v``
           (the two fan-edges of each incident face; the edge opposite to
           ``v`` is not counted).

        Areas and edge lengths are evaluated on the currently-stored vertex
        positions, so calling this on a "reference" mesh yields reference
        areas / lengths suitable for use as integration weights or
        trust-region bounds.

        Args:
            weight_by_angle: Use the interior corner angle as the shape
                weight (default True).

        Returns:
            (shape, star_area, min_face_area, min_edge_length).
        """
        return self.cu_mesh.compute_vertex_metric(weight_by_angle)

    def adaptive_subdivide(
        self,
        edge_thresh: float,
        pn_triangle: bool = False,
    ) -> Tuple[int, int]:
        """
        Adaptive edge-split subdivision.

        Every edge whose length exceeds ``edge_thresh`` is split at its
        midpoint. Depending on how many of the 3 edges of a triangle are
        split, the triangle is replaced by 1 / 2 / 3 / 4 sub-triangles
        (2-split case uses the shorter diagonal for the inner quad).

        Midpoint vertex positions are simple averages of the two
        endpoints. Per-corner attributes for midpoints are averaged from
        the two adjacent face-corner attributes WITHIN THE SAME FACE
        only -- this preserves hard-edge / UV-seam discontinuities.

        The mesh is updated in-place; all cached connectivity is cleared
        and ``corner_attrs`` / ``vertex_attrs`` are automatically re-emitted
        at the new topology if they were set previously. New midpoint
        vertex attribute rows are the simple average of the two endpoint
        rows.

        When ``pn_triangle = True``, midpoint positions are placed on the
        PN-Triangle (Vlachos 2001) cubic-Bezier edge curve at ``t = 0.5``
        instead of the straight-line midpoint, using the per-face corner
        normals stored in the leading 3 channels of ``corner_attrs``.
        Each shared edge gets one midpoint vertex, resolved per edge:
        boundary edges use the lone face's PN midpoint; interior edges
        (including hard seams) take the closed-form least-squares
        intersection of the two tangent planes at the per-side PN
        midpoints (mirrors ``_seam_fix`` from ``pn_subdivide.py``);
        non-manifold edges average all per-face contributions. Soft
        edges reduce to the midpoint, recovering the analytic PN curve.

        Args:
            edge_thresh: edge-length threshold above which edges are split.
            pn_triangle: if True, use PN-Triangle midpoint placement.
                Requires ``corner_attrs`` to be set with at least 3
                channels; the leading 3 channels are read as corner
                normals (renormalised internally).

        Returns:
            A tuple ``(n_added_vertices, n_added_faces)``. Both are 0
            when no edge exceeds the threshold (i.e. the mesh is
            converged at the requested resolution).
        """
        assert edge_thresh > 0, "edge_thresh must be > 0"
        return self.cu_mesh.adaptive_subdivide(edge_thresh, pn_triangle)

    def evaluate_pn(
        self,
        face_ids: torch.Tensor,
        uvw: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate PN position and normal patches at barycentric coordinates.

        The leading three channels of ``corner_attrs`` are interpreted as
        per-face per-corner normals. Evaluation is face-local; unlike PN
        subdivision, it does not reconcile the two sides of a shared seam.
        Barycentric coordinates are evaluated as provided, so extrapolation
        outside the triangle is supported.

        Args:
            face_ids: ``[Q]`` int32/int64 CUDA face indices.
            uvw: ``[Q, 3]`` float32 CUDA barycentric weights corresponding to
                the three corners of each selected face.

        Returns:
            ``(positions, normals)``, each a float32 CUDA tensor of shape
            ``[Q, 3]``. Normals are unit length when the PN normal patch is
            nondegenerate.
        """
        assert face_ids.ndim == 1, \
            f"face_ids must be [Q], got {tuple(face_ids.shape)}"
        assert face_ids.dtype in (torch.int32, torch.int64), \
            "face_ids must be int32 or int64"
        assert uvw.ndim == 2 and uvw.shape == (face_ids.shape[0], 3), \
            f"uvw must be [Q, 3], got {tuple(uvw.shape)}"
        assert uvw.dtype == torch.float32, "uvw must be float32"
        assert face_ids.is_cuda and uvw.is_cuda, \
            "face_ids and uvw must be CUDA tensors"
        return self.cu_mesh.evaluate_pn(
            face_ids.contiguous(), uvw.contiguous()
        )

    def uv_unwrap(
        self,
        compute_charts_kwargs: dict={},
        xatlas_compute_charts_kwargs: dict={},
        xatlas_pack_charts_kwargs: dict={},
        return_vmaps: bool=False,
        verbose: bool=False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Parameterize the mesh using the accelerated mesh clustering and Xatlas
        
        Args:
            compute_charts_kwargs: a dictionary of options for the compute_charts function.
            xatlas_compute_charts_kwargs: a dictionary of options for the xatlas compute_charts function.
            xatlas_pack_charts_kwargs: a dictionary of options for the xatlas pack_charts function.
            return_vmaps: whether to return the vertex maps.
            verbose: whether to print the progress.
            
        Returns:
            A tuple of:
                - the vertex positions
                - the face indices
                - the uv coordinates
                - (optional) the map from the new vertex indices to the old vertex indices
        """
        xatlas_compute_charts_kwargs['verbose'] = verbose
        xatlas_pack_charts_kwargs['verbose'] = verbose
        
        self.remove_degenerate_faces()
        
        # 1. Fast mesh clustering
        self.compute_charts(**compute_charts_kwargs)
        new_vertices, new_faces = self.read()
        num_charts, charts_id, chart_vmap, chart_faces, chart_vertex_offset, chart_face_offset = self.read_atlas_charts()
        chart_vertices = new_vertices[chart_vmap].cpu()
        chart_faces = chart_faces.cpu()
        chart_vertex_offset = chart_vertex_offset.cpu()
        chart_face_offset = chart_face_offset.cpu()
        chart_vmap = chart_vmap.cpu()
        if verbose:
            print(f"Get {num_charts} clusters after fast clustering")
        
        # 2. Xatlas packing
        xatlas = Atlas()
        chart_vmaps = []
        for i in tqdm(range(num_charts), desc="Adding clusters to xatlas", disable=not verbose):
            chart_faces_i = chart_faces[chart_face_offset[i]:chart_face_offset[i+1]] - chart_vertex_offset[i]
            chart_vertices_i = chart_vertices[chart_vertex_offset[i]:chart_vertex_offset[i+1]]
            chart_vmap_i = chart_vmap[chart_vertex_offset[i]:chart_vertex_offset[i+1]]
            chart_vmaps.append(chart_vmap_i)
            xatlas.add_mesh(chart_vertices_i, chart_faces_i)
        xatlas.compute_charts(**xatlas_compute_charts_kwargs)
        xatlas.pack_charts(**xatlas_pack_charts_kwargs)
        vmaps = []
        faces = []
        uvs = []
        cnt = 0
        for i in tqdm(range(num_charts), desc="Gathering results from xatlas", disable=not verbose):
            vmap, x_faces, x_uvs = xatlas.get_mesh(i)
            vmaps.append(chart_vmaps[i][vmap])
            faces.append(x_faces + cnt)
            uvs.append(x_uvs)
            cnt += vmap.shape[0]
        vmaps = torch.cat(vmaps, dim=0)
        vertices = new_vertices.cpu()[vmaps]
        faces = torch.cat(faces, dim=0)
        uvs = torch.cat(uvs, dim=0)
        
        out = [vertices, faces, uvs]
        if return_vmaps:
            out.append(vmaps)
        
        return tuple(out)
            