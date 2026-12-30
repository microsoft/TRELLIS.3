"""CuMesh shared-edge sparse marching cubes and the native Mesa renderer."""

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch

from ._shape_sampling import _orbit_camera, _positive, _sphere_distance, _unnormalize


@dataclass
class ShapeMesh:
    vertices: torch.Tensor
    faces: torch.Tensor
    metadata: dict


@torch.no_grad()
def extract_mesh(result, *, device, level=1.0, prepare_chunk_blocks=64, cleanup=True,
                 target_num_faces=1_000_000, max_hole_perimeter=0.2,
                 keep_largest_component=True, output_dir=None):
    import cumesh

    chunk = _positive(prepare_chunk_blocks, "prepare_chunk_blocks")
    target_num_faces = _positive(target_num_faces, "target_num_faces")
    if not math.isfinite(level) or level < 0:
        raise ValueError("Mesh level must be finite and nonnegative")
    if not math.isfinite(max_hole_perimeter) or max_hole_perimeter < 0:
        raise ValueError("Hole perimeter must be finite and nonnegative")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("CuMesh extraction requires CUDA")
    samples, resolution, metadata = result["samples"], result["resolution"], result["metadata"]
    coords = samples.coords
    if len(coords) == 0 or (coords[:, 0] != 0).any():
        raise ValueError("Meshing requires one nonempty sampled field")
    axis = torch.arange(16, device=device, dtype=torch.int32)
    offsets = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    points = torch.empty((len(coords) * 4096, 3), device=device, dtype=torch.int32)
    scalar = torch.empty(len(points), device=device, dtype=torch.float32)
    for start in range(0, len(coords), chunk):
        stop = min(start + chunk, len(coords))
        points[start * 4096:stop * 4096] = (
            coords[start:stop, 1:].to(device=device, dtype=torch.int32)[:, None] * 16 + offsets
        ).reshape(-1, 3)
        features = samples.feats[start:stop].to(device=device, dtype=torch.float32).reshape(-1, 4)
        decoded = _unnormalize(features, metadata["normalization"])
        scalar[start * 4096:stop * 4096] = _sphere_distance(decoded, metadata["trunc_voxels"])
        del features, decoded
    vertices, faces = cumesh.remeshing.sparse_marching_cubes_indexed(
        points, scalar, resolution, iso_level=level
    )
    del points, scalar
    if not len(faces):
        raise ValueError("Sampled field contains no surface at the selected mesh level")
    vertices = (vertices + 0.5) / resolution - 0.5
    if cleanup:
        working = cumesh.CuMesh()
        working.init(vertices, faces)
        if keep_largest_component:
            working.get_connected_components()
            count, component_ids = working.read_connected_components()
            if count > 1:
                areas = torch.zeros(count, device=device)
                for start in range(0, len(faces), 262144):
                    triangles = vertices[faces[start:start + 262144].long()]
                    weights = torch.cross(
                        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0], dim=-1
                    ).norm(dim=-1)
                    areas.scatter_add_(0, component_ids[start:start + 262144].long(), weights)
                working.remove_faces((component_ids == areas.argmax()).contiguous())
                working.remove_unreferenced_vertices()
        if max_hole_perimeter:
            working.fill_holes_fast(max_hole_perimeter=max_hole_perimeter)
        working.simplify(target_num_faces, verbose=False)
        vertices, faces = working.read()
    if not len(faces):
        raise ValueError("Mesh cleanup removed all faces; disable cleanup or raise the face budget")
    info = {"vertices": len(vertices), "faces": len(faces), "level": level, "backend": "cumesh_indexed"}
    mesh = ShapeMesh(vertices.cpu(), faces.cpu(), info)
    if output_dir is not None:
        import trimesh

        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / "mesh.ply"
        trimesh.Trimesh(mesh.vertices.numpy(), mesh.faces.numpy(), process=False).export(output)
        mesh.metadata["mesh_path"] = str(output.resolve())
    return mesh


def render_mesh_videos(mesh, *, output_dir, resolution=512, num_views=16, fps=15):
    import imageio.v2 as imageio
    from PIL import Image
    from ..renderers.cpu_renderer import CpuGeometryRenderer

    resolution = _positive(resolution, "render resolution")
    num_views = _positive(num_views, "num_views")
    fps = _positive(fps, "fps")
    if resolution % 2:
        raise ValueError("Video render resolution must be even")
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {name: folder / f"{name}.mp4" for name in ("normal", "white_ao")}
    renderer = CpuGeometryRenderer()
    try:
        with imageio.get_writer(paths["normal"], fps=fps, codec="libx264", macro_block_size=2) as normals, \
                imageio.get_writer(paths["white_ao"], fps=fps, codec="libx264", macro_block_size=2) as whites:
            for index in range(num_views):
                camera = _orbit_camera(
                    2 * math.pi * index / num_views, math.radians(20),
                    image_size=(resolution, resolution),
                )
                c2w = np.linalg.inv(camera["extrinsics"])
                c2w[:3, 1:3] *= -1
                outputs = renderer.render(
                    mesh.vertices, mesh.faces, torch.from_numpy(c2w), math.radians(30),
                    resolution, resolution, ("normal", "mask", "whitemodel"),
                    render_options={"ao_strength": 0.6},
                )
                mask = outputs["mask"].numpy() > 0.5
                normal = outputs["normal"].numpy() * 0.5 + 0.5
                normal[~mask] = 1
                white = outputs["whitemodel"].permute(1, 2, 0).numpy()
                white[~mask] = 1
                for name, pixels, writer in (("normal", normal, normals), ("white_ao", white, whites)):
                    frame = (pixels.clip(0, 1) * 255).round().astype(np.uint8)
                    writer.append_data(frame)
                    if index == 0:
                        Image.fromarray(frame).save(folder / f"{name}.png")
    finally:
        renderer.close()
    return {name: str(path.resolve()) for name, path in paths.items()}
