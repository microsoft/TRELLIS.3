import base64
import math
import zlib
from typing import *
import torch
from tqdm import tqdm
from . import _C
from .cumesh import CuMesh


_MC_CLASSIC_TABLE_B85 = (
    "c-noJS&l6!3`9L(FtGpiRv#`oknf{QD(M<9c#5#|@9+C3>0ep<N7nS7ddN2Z)&DGY8)C;5mTn_Q&r9}c"
    "U;Sx0<+#6#`8?!l+Go#u$%oEym@GpjN6y;>@8Yx1ahuR{j6CiuEkExUm*(Z;f0lOaYcEZk>+An#-%E2T"
    "ZwT-o58fk))|)kN{r3txpAgK_rWKRhgf7aFHw0|=f<x9#FaLdxmgR}h&@xpxS1$j$tN={$OCR<A#HUC3"
    "_>cT40g0k<<Rhb`hikn4f39#zmP)_(!$uS<Vvqmf79Pb*UhjSKOa3M2tIzwQ@g6aRNNS|y@5sP=_16S6"
    "u^@+DC4hR!jK_b>kFx}N%V<Y^c9)KM?GAyo6m1%J{xsa<$T#{u+R)oSeqlklTvsH?$6$_xUH;p7MMFFL"
    "TLOrbM>nzdGZD|J0Bw1hK>1H??TLSnT$ihl9inLX+Z#$U=8!-B@q7>zY3w0KoAKH|YW$1e81?Xv=$|t9"
    "2NCa**06f=K@GJ^72NtYx>T|Ie4tD~IAVGE_c39TeUo<y{Bh)ck6)~;`rj$6J}ddsCtt9~Bmo+;Zhooa"
    "RVqurEMrdXb3XjTeIE({{~)r)c=?ATFMhF1`yzk~zZGvo-z(H&IVaS2yYS5o>-`;q<{eF^NP4x}7ykj?"
    "*WaH#ivX_t%i^1SL(muf8597H*V2zaRsb%4Ln-#Evi7A+@YC1hUT5{?#r7Yg;E|s{rPp%sHKvq4UJ4kZ"
    "gYcD`0!V*q&04Ddw6t`^+*(fjcPsr`5-Y`y`houQT;hFRoc89=7P$K;<I10jE(5OjYEga_9?_Xosjt$#"
    "c1W;pyiM#ABG9#PcIBV+%VS?HIqQ+{Hfp0^^zq=`Wi-L4Hg>+7j<)cZa><DL@B`^59GX4rFW=<Ux>l0j"
    "om~GxA5Cg~_^-LucJTeL{+9u_zR(;d2<DwW8hDfS_*n8{!Hs`FfL%X-JIQFgh@a~9PrA-}@Y8-D5&;K4"
    "dDai!Tb&=7{LNNB{qG|u=y!dW;JZ58XCB~+cgg5}qrWo0I5E<%5rEcK?X*|2k#4)|%~~~Y?-ZidG|6t}"
    "Hi5tl_}L$Pwn}(3n{Emcl-m$Y7;XDI+Q@w70iZqe@DHFkd{yoxT**>l!JE$zs&_)*_0s2r4L$vzQs;F="
    "S?ZG!$o7+?!_?r{(Jz!N&`$bey-Pw);huliTJhX+(PH-6r%pI{qiz!zf5xh}ryo{FvtpEY-sb&M$I-9p"
    "m!A><`7FKp4fwyvdxRZMtp2@Q5S^D2c=yRKA=tNE^~H(8NU$N`YkYwJf<CxjA^&7JN<Zh1RRA^H&c`~y"
    "2ojruswF$r0DW8|_xq&0UL~Nb9N@o}fS9SE2uuS14f5_ldgp(cl$%d_RK}z1Z~lRcM3rs7%#@&;Mr;=;"
    "kLnTU{71OBU`E~NeI=i^2PrWH&J1?A1AoQh(q9mWJ&!OxSO#9EZU3n+_{yGnV=)gmu#fM^0O0J$4iyYC"
    "j2>KY<$sMJ8}H&=e(?K<FaGH(E#^m_Ez)oNQ3|Y3g%7^g0X_k8hhQpc)E0Wq|7)Sy-1AX%gAL6#1+*}B"
    "SfdYgT&56=d9vO8FB$&`2(MT?^T#^iW5*}g<Vyvx&t3R`DF5CE@9^_8A5r%!U+tOyG3el%NZM$Q`OE`S"
    "NH;#t9fIHdzYdJD=gmp!#H757x)$tL(r2JNHs2Je);VEQ>BaQFHF@AM`_uyb!Qo@Rw&fiN58osF@_Y41"
    "dA@H55BXjCiv{=o8i9)K`GVn+dGd*W36&!rdw-1}zT;WG^B#jl;d^S#6aNj)zm}BbPbf!P`N{YUgz3P@"
    "#A4|)PT*kQBXD2W(T|q@Yl`6dx%f&R{#f#&5G%Vs49WwHw@m@`Jg#7kJkksQz$_tPMTdZ8?4dY5{H0~h"
    "!~T)iC&2EHg$7WLc$aM7@0~OGzy8;K&4<rCz`LtoJl~rH#K+n1h!5XW`O#k^(4Mb^(vSmRZr^^paKFAs"
    "9{w99-TvKQp8#X?|M-3{L;qb5`|1DRdEWEy|Nj01v^0{H"
)
_MC_CLASSIC_TABLE_CACHE: Dict[torch.device, torch.Tensor] = {}


def _marching_cubes_table(device: torch.device) -> torch.Tensor:
    device = torch.device(device)
    table = _MC_CLASSIC_TABLE_CACHE.get(device)
    if table is None:
        raw = zlib.decompress(base64.b85decode(_MC_CLASSIC_TABLE_B85))
        if len(raw) != 256 * 16:
            raise RuntimeError("invalid embedded marching-cubes lookup table")
        table = torch.frombuffer(bytearray(raw), dtype=torch.int8).reshape(256, 16)
        table = table.to(device=device).contiguous()
        _MC_CLASSIC_TABLE_CACHE[device] = table
    return table


def _init_hashmap(resolution, capacity, device):
    VOL = resolution * resolution * resolution
        
    # If the number of elements in the tensor is less than 2^32, use uint32 as the hashmap type, otherwise use uint64.
    if VOL < 2**32:
        hashmap_keys = torch.full((capacity,), torch.iinfo(torch.uint32).max, dtype=torch.uint32, device=device)
    elif VOL < 2**64:
        hashmap_keys = torch.full((capacity,), torch.iinfo(torch.uint64).max, dtype=torch.uint64, device=device)
    else:
        raise ValueError(f"The spatial size is too large to fit in a hashmap. Get volumn {VOL} > 2^64.")

    hashmap_vals = torch.empty((capacity,), dtype=torch.uint32, device=device)
    
    return hashmap_keys, hashmap_vals


@torch.inference_mode()
def sparse_marching_cubes(
    vertex_coords: torch.Tensor,
    scalar_values: torch.Tensor,
    resolution: int,
    *,
    cell_coords: Optional[torch.Tensor] = None,
    iso_level: float = 0.0,
    weld: bool = True,
    indexed: bool = False,
    timings: Optional[Dict[str, float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract a classic marching-cubes surface from sparse scalar samples.

    Args:
        vertex_coords: Unique ``[N, 3]`` int32 CUDA sample coordinates.
        scalar_values: ``[N]`` float32 CUDA values indexed by ``vertex_coords``.
        resolution: Size of each sample-grid axis.
        cell_coords: Optional ``[M, 3]`` candidate minimum corners. By default,
            every sample coordinate is tested; cells with missing corners are
            skipped by the CUDA kernel.
        iso_level: Extracted scalar value.
        weld: Deduplicate exactly shared cell-local vertices on CUDA.
        indexed: Opt into native global edge/endpoint hashing, without triangle
            soup or floating-point unique. Requires ``weld=True``. Geometry,
            triangle order, winding and degenerate faces match the default;
            vertex numbering is not sorted and may vary between calls.
        timings: Optional output dictionary of CUDA-event milliseconds (indexed
            only): ``scalar_hash_ms``, ``count_scan_ms``, ``insert_keys_ms``,
            ``compact_keys_ms``, ``emit_mesh_ms``. Profiling synchronizes the
            current stream. Native stages include allocation/host-dispatch gaps;
            use an outer wall timer for total end-to-end latency.

    Returns:
        Grid-space float32 vertices and int32 triangle faces.
    """
    resolution = int(resolution)
    if resolution <= 1:
        raise ValueError("resolution must exceed one")
    if indexed and not weld:
        raise ValueError("indexed marching cubes requires weld=True")
    if timings is not None and not indexed:
        raise ValueError("stage timings require indexed=True")
    if indexed and (resolution > 2**24 or resolution**3 > (2**64 - 1) // 4):
        raise ValueError("resolution exceeds exact uint64 edge-key capacity")
    timing_names = ("scalar_hash_ms", "count_scan_ms", "insert_keys_ms",
                    "compact_keys_ms", "emit_mesh_ms")
    if timings is not None:
        timings.update(dict.fromkeys(timing_names, 0.0))
    if not vertex_coords.is_cuda or not scalar_values.is_cuda:
        raise ValueError("sparse marching cubes requires CUDA tensors")
    if vertex_coords.ndim != 2 or vertex_coords.shape[1] != 3:
        raise ValueError("vertex_coords must have shape [N, 3]")
    if vertex_coords.dtype != torch.int32:
        raise ValueError("vertex_coords must be int32")
    if scalar_values.ndim != 1 or scalar_values.shape[0] != vertex_coords.shape[0]:
        raise ValueError("scalar_values must have shape [N]")
    if scalar_values.dtype != torch.float32:
        raise ValueError("scalar_values must be float32")
    if scalar_values.device != vertex_coords.device:
        raise ValueError("vertex_coords and scalar_values must share a device")
    if indexed and vertex_coords.shape[0] >= 2**32 - 1:
        raise ValueError("scalar sample count exceeds uint32")
    if vertex_coords.shape[0] == 0:
        return (
            torch.empty((0, 3), dtype=torch.float32, device=vertex_coords.device),
            torch.empty((0, 3), dtype=torch.int32, device=vertex_coords.device),
        )
    if cell_coords is None:
        cell_coords = vertex_coords
    if cell_coords.ndim != 2 or cell_coords.shape[1] != 3:
        raise ValueError("cell_coords must have shape [M, 3]")
    if cell_coords.dtype != torch.int32 or cell_coords.device != vertex_coords.device:
        raise ValueError("cell_coords must be int32 on the sample device")

    hash_start = hash_end = None
    if timings is not None:
        hash_start = torch.cuda.Event(enable_timing=True)
        hash_end = torch.cuda.Event(enable_timing=True)
        hash_start.record(torch.cuda.current_stream(vertex_coords.device))
    vertex_coords = vertex_coords.contiguous()
    scalar_values = scalar_values.contiguous()
    cell_coords = cell_coords.contiguous()
    hashmap_keys, hashmap_vals = _init_hashmap(
        resolution,
        max(2 * int(vertex_coords.shape[0]), 1),
        vertex_coords.device,
    )
    hashmap_coords = torch.cat((
        torch.zeros_like(vertex_coords[:, :1]),
        vertex_coords,
    ), dim=1).contiguous()
    with torch.cuda.device(vertex_coords.device):
        _C.hashmap_insert_3d_idx_as_val_cuda(
            hashmap_keys,
            hashmap_vals,
            hashmap_coords,
            resolution,
            resolution,
            resolution,
        )
    if hash_end is not None:
        hash_end.record(torch.cuda.current_stream(vertex_coords.device))
    if indexed:
        del hashmap_coords
        vertices, faces, native_times = _C.sparse_marching_cubes_indexed(
            hashmap_keys, hashmap_vals, cell_coords, scalar_values,
            _marching_cubes_table(vertex_coords.device),
            resolution, resolution, resolution, float(iso_level),
            timings is not None,
        )
        if timings is not None:
            hash_end.synchronize()
            timings["scalar_hash_ms"] = hash_start.elapsed_time(hash_end)
            timings.update(zip(timing_names[1:], native_times))
        return vertices, faces
    vertices, faces = _C.sparse_marching_cubes(
        hashmap_keys,
        hashmap_vals,
        cell_coords,
        scalar_values,
        _marching_cubes_table(vertex_coords.device),
        resolution,
        resolution,
        resolution,
        float(iso_level),
    )
    if weld and vertices.shape[0] > 0:
        vertices, inverse = torch.unique(
            vertices,
            dim=0,
            sorted=True,
            return_inverse=True,
        )
        if vertices.shape[0] >= torch.iinfo(torch.int32).max:
            raise RuntimeError("welded marching-cubes vertex count exceeds int32")
        faces = inverse.reshape_as(faces).to(torch.int32)
    return vertices, faces


def sparse_marching_cubes_indexed(
    vertex_coords: torch.Tensor,
    scalar_values: torch.Tensor,
    resolution: int,
    *,
    cell_coords: Optional[torch.Tensor] = None,
    iso_level: float = 0.0,
    timings: Optional[Dict[str, float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Native globally indexed variant of :func:`sparse_marching_cubes`.

    Samples must have unique, in-bounds int32 CUDA coordinates and float32
    values. Returns grid-space float32 vertices and int32 faces, without
    triangle soup or floating-point sorting. See ``sparse_marching_cubes`` for
    endpoint semantics, ordering and optional CUDA-event stage timings.
    """
    return sparse_marching_cubes(
        vertex_coords, scalar_values, resolution, cell_coords=cell_coords,
        iso_level=iso_level, indexed=True, timings=timings,
    )


@torch.inference_mode()
def sparse_competitive_flood(
    positive_neighbors: torch.Tensor,
    source_seeds: torch.Tensor,
    sink_seeds: torch.Tensor,
    barrier: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Compute exact source/sink distances on a sparse undirected grid graph.

    ``positive_neighbors`` stores one half of the undirected edges as ``[N, K]``
    node indices, with self indices for missing edges. The CUDA implementation
    constructs reverse neighbors once, then runs queue-based source and sink BFS
    while blocking barrier nodes.
    """
    if not positive_neighbors.is_cuda:
        raise ValueError("sparse competitive flood requires CUDA tensors")
    if positive_neighbors.ndim != 2 or positive_neighbors.shape[1] == 0:
        raise ValueError("positive_neighbors must have shape [N, K] with K > 0")
    if positive_neighbors.dtype != torch.int32:
        raise ValueError("positive_neighbors must be int32")
    node_count = positive_neighbors.shape[0]
    for name, value in (
        ("source_seeds", source_seeds),
        ("sink_seeds", sink_seeds),
        ("barrier", barrier),
    ):
        if value.shape != (node_count,) or value.dtype != torch.bool:
            raise ValueError(f"{name} must be bool with shape [N]")
        if value.device != positive_neighbors.device:
            raise ValueError(f"{name} must share the neighbor device")
    return _C.sparse_competitive_flood(
        positive_neighbors.contiguous(),
        source_seeds.contiguous(),
        sink_seeds.contiguous(),
        barrier.contiguous(),
    )


@torch.inference_mode()
def sparse_pdhg(
    udf: torch.Tensor,
    positive_neighbors: torch.Tensor,
    source_seeds: torch.Tensor,
    sink_seeds: torch.Tensor,
    *,
    iterations: int,
    edge_weights: Optional[torch.Tensor] = None,
    minimum_edge_cost: float = 0.01,
    step_size: float = 0.99 / math.sqrt(12.0),
    initial_primal: Optional[torch.Tensor] = None,
    check_every: int = 50,
    minimum_iterations: int = 300,
    stable_checks: int = 3,
    max_changed_labels: int = 0,
    label_threshold: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Run fused weighted-TV PDHG with discrete-label early stopping."""
    if not udf.is_cuda:
        raise ValueError("sparse PDHG requires CUDA tensors")
    if udf.ndim != 1 or udf.dtype != torch.float32:
        raise ValueError("udf must be float32 with shape [N]")
    if positive_neighbors.shape != (udf.shape[0], 3):
        raise ValueError("positive_neighbors must have shape [N, 3]")
    if positive_neighbors.dtype != torch.int32:
        raise ValueError("positive_neighbors must be int32")
    for name, value in (("source_seeds", source_seeds), ("sink_seeds", sink_seeds)):
        if value.shape != udf.shape or value.dtype != torch.bool:
            raise ValueError(f"{name} must be bool with shape [N]")
        if value.device != udf.device:
            raise ValueError(f"{name} must share the UDF device")
    if positive_neighbors.device != udf.device:
        raise ValueError("positive_neighbors must share the UDF device")
    if initial_primal is None:
        initial_primal = torch.empty((0,), dtype=torch.float32, device=udf.device)
    elif initial_primal.shape != udf.shape or initial_primal.dtype != torch.float32:
        raise ValueError("initial_primal must be float32 with shape [N]")
    if initial_primal.device != udf.device:
        raise ValueError("initial_primal must share the UDF device")
    if edge_weights is None:
        edge_weights = torch.empty(
            (0,), dtype=torch.float32, device=udf.device
        )
    elif edge_weights.shape != positive_neighbors.shape:
        raise ValueError("edge_weights must have shape [N, 3]")
    elif edge_weights.dtype != torch.float32:
        raise ValueError("edge_weights must be float32")
    if edge_weights.device != udf.device:
        raise ValueError("edge_weights must share the UDF device")
    if min(iterations, check_every, stable_checks) <= 0:
        raise ValueError("iteration and stability counts must be positive")
    if minimum_iterations < 0 or max_changed_labels < 0:
        raise ValueError("early-stop limits must be nonnegative")
    primal, iterations_run, converged, change_history = _C.sparse_pdhg(
        udf.contiguous(),
        edge_weights.contiguous(),
        positive_neighbors.contiguous(),
        source_seeds.contiguous(),
        sink_seeds.contiguous(),
        initial_primal.contiguous(),
        float(minimum_edge_cost),
        int(iterations),
        float(step_size),
        int(check_every),
        int(minimum_iterations),
        int(stable_checks),
        int(max_changed_labels),
        float(label_threshold),
    )
    return primal, {
        "iterations": int(iterations_run),
        "converged": bool(converged),
        "label_threshold": float(label_threshold),
        "label_change_history": [
            {"iteration": int(iteration), "changed_labels": int(changed)}
            for iteration, changed in change_history.tolist()
        ],
    }


def remesh_narrow_band_dc(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    center: torch.Tensor,
    scale: float,
    resolution: int,
    band: float = 1,
    project_back: float = 0,
    verbose: bool = False,
    mesh: Optional[CuMesh] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Remesh the mesh using the narrow band UDF and dual contouring.
    
    This function implements a narrow-band Isosurface extraction.
    It first builds a sparse voxel grid around the surface using an octree-like approach,
    then computes Dual Contouring vertices using the C++ extension,
    and finally constructs the topology (quads/triangles) in Python.

    Args:
        vertices: (N, 3) float32 tensor.
        faces: (M, 3) int32 tensor.
        center: (3,) center of the domain.
        scale: float size of the domain.
        resolution: int grid resolution (must be power of 2 usually, or multiple of 32).
        band: width of the narrow band in voxel units.
        project_back: float ratio to project the vertices back to the original mesh
        verbose: print progress.

    Returns:
        (V_new, F_new): Tuple of vertices and faces of the new mesh.
    """
    
    # -------------------------------------------------------------------------
    # 1. Imports and Checks
    # -------------------------------------------------------------------------
    assert vertices.ndim == 2 and vertices.shape[1] == 3 and vertices.dtype == torch.float32
    assert faces.ndim == 2 and faces.shape[1] == 3 and faces.dtype == torch.int32
    assert center.ndim == 1 and center.shape[0] == 3
    
    device = vertices.device
    
    # -------------------------------------------------------------------------
    # 2. Lazy Initialization of Constants (Topology Tables)
    # -------------------------------------------------------------------------
    # Offsets to find 4 neighbors of an edge for Quad generation
    # Edge 0 (X-axis): Neighbors at (0,0,0), (0,0,1), (0,1,1), (0,1,0) relative to origin
    if not hasattr(remesh_narrow_band_dc, "edge_neighbor_voxel_offset"):
        remesh_narrow_band_dc.edge_neighbor_voxel_offset = torch.tensor([
            [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],     # x-axis edge neighbors
            [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],     # y-axis edge neighbors
            [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],     # z-axis edge neighbors
        ], dtype=torch.int32).unsqueeze(0).to(device) # (1, 3, 4, 3)

    # Quad splitting indices (splitting a quad into 2 triangles)
    if not hasattr(remesh_narrow_band_dc, "quad_split_1_p"):
        remesh_narrow_band_dc.quad_split_1_n = torch.tensor([0, 1, 2, 0, 2, 3], dtype=torch.long).to(device)
        remesh_narrow_band_dc.quad_split_1_p = torch.tensor([0, 2, 1, 0, 3, 2], dtype=torch.long).to(device)
        remesh_narrow_band_dc.quad_split_2_n = torch.tensor([0, 1, 3, 3, 1, 2], dtype=torch.long).to(device)
        remesh_narrow_band_dc.quad_split_2_p = torch.tensor([0, 3, 1, 3, 2, 1], dtype=torch.long).to(device)

    OFFSETS = torch.tensor([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]
    ], dtype=torch.int32, device=device)

    # -------------------------------------------------------------------------
    # 3. Sparse Voxel Grid Construction (Octree-like expansion)
    # -------------------------------------------------------------------------
    if mesh is None:
        if verbose:
            print("Building BVH...")
        mesh = CuMesh()
        mesh.init(vertices.contiguous(), faces.contiguous())
        mesh.build_bvh()
    
    # Epsilon for band thickening: surfaces are at distance 'eps'
    # Effectively we compute the isosurface of (UDF - eps) = 0
    eps = band * scale / resolution
    
    # Start with a coarse grid
    base_resolution = resolution
    while base_resolution > 32:
        assert base_resolution % 2 == 0, "Failed to find a base resolution that is a multiple of 2"
        base_resolution //= 2
    
    coords = torch.stack(torch.meshgrid(
        torch.arange(base_resolution, device=device),
        torch.arange(base_resolution, device=device),
        torch.arange(base_resolution, device=device),
        indexing='ij'
    ), dim=-1).int().reshape(-1, 3)

    pbar = tqdm(total=int(torch.log2(torch.tensor(resolution // base_resolution)).item()) + 1, 
                desc="Building Sparse Grid", disable=not verbose)

    while True:
        # Calculate UDF for current voxels
        cell_size = scale / base_resolution
        pts = (((coords.float() + 0.5) / base_resolution - 0.5) * scale + center).float().contiguous()

        distances = mesh.closest_points(
            pts,
            return_distance=True,
            return_point=False,
            return_barycentric=False,
            return_hit=False,
        )["distance"]
        distances -= eps
        distances = torch.abs(distances) # Keep positive for refinement check
        
        # Determine which voxels are near the surface (Narrow Band)
        # 0.87 is approx sqrt(3)/2, covering the diagonal radius of a voxel
        subdiv_mask = distances < 0.87 * cell_size
        coords = coords[subdiv_mask]

        if base_resolution >= resolution:
            break
            
        # Subdivide
        base_resolution *= 2
        coords *= 2
        # Expand 1 voxel to 8 children
        coords = coords.unsqueeze(1) + OFFSETS.unsqueeze(0) # (N, 8, 3)
        coords = coords.reshape(-1, 3)
        pbar.update(1)

    # -------------------------------------------------------------------------
    # 4. Prepare Data for Dual Contouring
    # -------------------------------------------------------------------------
    Nvox = coords.shape[0]
    
    # 4.1 Insert Active Voxels into Hashmap
    hashmap_vox = _init_hashmap(resolution, 2 * Nvox, device)
    # coords are (x,y,z), we need to insert them. 
    # The kernel expects 3D coords and stores `thread_id` as value.
    _C.hashmap_insert_3d_idx_as_val_cuda(*hashmap_vox, torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=1), resolution, resolution, resolution)
    
    # 4.2 Get All Active Vertices (Corners of Active Voxels)
    # This C++ function dedups vertices shared by voxels
    coords = coords.contiguous()
    grid_verts = _C.get_sparse_voxel_grid_active_vertices(*hashmap_vox, coords, resolution, resolution, resolution)
    Nvert = grid_verts.shape[0]

    # 4.3 Compute Values (SDF/UDF) at Grid Vertices
    # Note: We shift the surface by `eps` so the isosurface is at 0.
    pts_vert = ((grid_verts.float() / resolution - 0.5) * scale + center).float().contiguous()
    distances_vert = mesh.closest_points(
        pts_vert,
        return_distance=True,
        return_point=False,
        return_barycentric=False,
        return_hit=False,
    )["distance"]
    distances_vert -= eps 
    # distances_vert is now "Signed" Distance where < 0 is inside the band, > 0 is outside.
    
    pbar.update(1)
    pbar.close()
    
    # -------------------------------------------------------------------------
    # 5. Simple Dual Contouring
    # -------------------------------------------------------------------------
    if verbose:
        print("Running Dual Contouring...")
        
    # Insert Grid Vertices into a new hashmap so DC kernel can look up values by coord
    hashmap_vert = _init_hashmap(resolution + 1, 2 * Nvert, device)
    # The hashmap maps (x,y,z) -> index in grid_verts/distances_vert
    _C.hashmap_insert_3d_idx_as_val_cuda(*hashmap_vert, torch.cat([torch.zeros_like(grid_verts[:, :1]), grid_verts], dim=1), resolution + 1, resolution + 1, resolution + 1)
    
    # Compute dual vertices positions (Relaxation / Mean of intersections) and intersections
    # Returns (Nvox, 3) float tensor and (Nvox, 3) int tensor
    dual_verts, intersected = _C.simple_dual_contour(
        *hashmap_vert, coords, distances_vert, resolution + 1, resolution + 1, resolution + 1
    )
    
    # -------------------------------------------------------------------------
    # 6. Topology Generation (Connectivity)
    # -------------------------------------------------------------------------
    # Find connected voxels
    edge_neighbor_voxel = coords.reshape(Nvox, 1, 1, 3) + remesh_narrow_band_dc.edge_neighbor_voxel_offset      # (N, 3, 4, 3)
    connected_voxel = edge_neighbor_voxel[intersected != 0]                           # (M, 4, 3)
    intersected = intersected[intersected != 0]                                       # (M,)
    M = connected_voxel.shape[0]
    connected_voxel_hash_key = torch.cat([
        torch.zeros((M * 4, 1), dtype=torch.int, device=coords.device),
        connected_voxel.reshape(-1, 3)
    ], dim=1)
    connected_voxel_indices = _C.hashmap_lookup_3d_cuda(*hashmap_vox, connected_voxel_hash_key, resolution, resolution, resolution).reshape(M, 4).int()
    connected_voxel_valid = (connected_voxel_indices != 0xffffffff).all(dim=1)
    quad_indices = connected_voxel_indices[connected_voxel_valid].int()                             # (L, 4)
    intersected_dir = intersected[connected_voxel_valid].int()
    L = quad_indices.shape[0]
    
    # Remove unreferenced vertices
    unique_verts = torch.unique(quad_indices.reshape(-1))
    dual_verts = dual_verts[unique_verts]
    vert_map = torch.zeros((Nvox,), dtype=torch.int32, device=device)
    vert_map[unique_verts] = torch.arange(unique_verts.shape[0], dtype=torch.int32, device=device)
    quad_indices = vert_map[quad_indices]
    
    # Construct triangles
    mesh_vertices = (dual_verts / resolution - 0.5) * scale + center
    # if split 1
    atempt_triangles_0 = torch.where(
        (intersected_dir == 1).unsqueeze(1),
        quad_indices[:, remesh_narrow_band_dc.quad_split_1_p],
        quad_indices[:, remesh_narrow_band_dc.quad_split_1_n]
    )
    normals0 = torch.cross(mesh_vertices[atempt_triangles_0[:, 1]] - mesh_vertices[atempt_triangles_0[:, 0]], mesh_vertices[atempt_triangles_0[:, 2]] - mesh_vertices[atempt_triangles_0[:, 0]])
    normals1 = torch.cross(mesh_vertices[atempt_triangles_0[:, 2]] - mesh_vertices[atempt_triangles_0[:, 1]], mesh_vertices[atempt_triangles_0[:, 3]] - mesh_vertices[atempt_triangles_0[:, 1]])
    align0 = (normals0 * normals1).sum(dim=1).abs()
    # if split 2
    atempt_triangles_1 = torch.where(
        (intersected_dir == 1).unsqueeze(1),
        quad_indices[:, remesh_narrow_band_dc.quad_split_2_p],
        quad_indices[:, remesh_narrow_band_dc.quad_split_2_n]
    )
    normals0 = torch.cross(mesh_vertices[atempt_triangles_1[:, 1]] - mesh_vertices[atempt_triangles_1[:, 0]], mesh_vertices[atempt_triangles_1[:, 2]] - mesh_vertices[atempt_triangles_1[:, 0]])
    normals1 = torch.cross(mesh_vertices[atempt_triangles_1[:, 2]] - mesh_vertices[atempt_triangles_1[:, 1]], mesh_vertices[atempt_triangles_1[:, 3]] - mesh_vertices[atempt_triangles_1[:, 1]])
    align1 = (normals0 * normals1).sum(dim=1).abs()
    # select split
    mesh_triangles = torch.where((align0 > align1).unsqueeze(1), atempt_triangles_0, atempt_triangles_1).reshape(-1, 3)
        
    # --------------------------------------------------------------------------
    # 8. Optional: Project back to exact surface
    # -------------------------------------------------------------------------
    if project_back > 0:
        if verbose:
            print("Projecting back to original mesh...")
        # Find closest point on original mesh
        cp = mesh.closest_points(
            mesh_vertices.float().contiguous(),
            return_distance=False,
            return_point=False,
            return_barycentric=True,
            return_hit=True,
        )
        face_id = cp["face_id"].long()
        uvw = cp["barycentric"]
        # Interpolate position from barycentric coords
        # faces: (M, 3), vertices: (N_orig, 3)
        orig_tri_verts = vertices[faces[face_id]] # (N_new, 3, 3)
        projected_verts = (orig_tri_verts * uvw.unsqueeze(-1)).sum(dim=1)
        mesh_vertices -= project_back * (mesh_vertices - projected_verts)

    return mesh_vertices, mesh_triangles.int()